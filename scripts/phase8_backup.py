"""Verify model-only ZIPs and connector-fetched external readbacks.

The authenticated Drive connector owns uploads and raw-file fetches. This helper
never authenticates, uploads, changes sharing, or treats a same-disk copy as an
external backup. Signed download URLs belong only in a private, temporary
transfer manifest consumed by ``materialize`` and unlinked on every exit.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import tempfile
from urllib.parse import urlparse
from urllib.request import urlopen
import zipfile

MANIFEST = 'MODEL_ARTIFACT_MANIFEST.json'
RAW_SUFFIXES = {'.jpg','.jpeg','.png','.webp','.heic','.heif','.avif','.mpo','.mp4','.mov','.avi'}


def sha_file(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def write_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write('\n')


def inspect_archive(path, *, expected_sha=None):
    path=Path(path)
    digest=sha_file(path)
    if expected_sha is not None and digest!=expected_sha:
        raise ValueError('Archive SHA differs from independent expected digest')
    with zipfile.ZipFile(path) as archive:
        names=archive.namelist()
        if len(names)!=len(set(names)):
            raise ValueError('Duplicate archive member')
        for name in names:
            p=PurePosixPath(name)
            if (not name or p.is_absolute() or '..' in p.parts or '\\' in name or
                    p.as_posix()!=name or p.suffix.lower() in RAW_SUFFIXES or
                    any(part in {'credentials','secrets','.aws','.ssh'} for part in p.parts) or
                    p.name=='.env' or p.name.startswith('.env.')):
                raise ValueError('Unsafe or out-of-scope archive member')
        manifest=json.loads(archive.read(MANIFEST))
        if not isinstance(manifest,dict) or not manifest or set(names)!=set(manifest)|{MANIFEST}:
            raise ValueError('Archive membership differs from manifest')
        if archive.testzip() is not None:
            raise ValueError('Archive CRC differs')
        for name,entry in manifest.items():
            if (not isinstance(entry,dict) or not re.fullmatch('[0-9a-f]{64}',str(entry.get('sha256',''))) or
                    not isinstance(entry.get('bytes'),int) or isinstance(entry.get('bytes'),bool)):
                raise ValueError('Malformed archive manifest entry')
            if archive.getinfo(name).file_size!=entry['bytes']:
                raise ValueError('Archive member size differs')
            with archive.open(name) as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest()!=entry['sha256']:
                    raise ValueError('Archive member SHA differs')
    return {'schema':'mycarrier-model-backup-package-v1','archive':str(path.resolve()),
            'archive_sha256':digest,'bytes':path.stat().st_size,'manifest_name':MANIFEST,
            'manifest_sha256':hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
            'verified_file_count':len(manifest),'archive_crc_verified':True,
            'all_entries_sha256_verified':True,'raw_images_included':False,
            'external_backup_verified':False}


def materialize(transfer_manifest):
    """Download a connector-issued file without retaining a bearer URL."""
    transfer_manifest=Path(transfer_manifest)
    temporary=None
    try:
        transfer=json.loads(transfer_manifest.read_text())
        parsed=urlparse(transfer['download_url'])
        if (parsed.scheme!='https' or not parsed.hostname or
                not parsed.hostname.endswith('.oaiusercontent.com') or parsed.username or parsed.password):
            raise ValueError('Expected authenticated connector download host')
        expected_sha=transfer['sha256'];expected_size=transfer['bytes']
        if not re.fullmatch('[0-9a-f]{64}',expected_sha) or not isinstance(expected_size,int) or expected_size<1:
            raise ValueError('Invalid transfer digest or byte count')
        destination=Path(transfer['destination']).resolve()
        if destination.exists():
            raise FileExistsError('Readback path already exists')
        destination.parent.mkdir(parents=True,exist_ok=True)
        digest=hashlib.sha256();size=0
        with tempfile.NamedTemporaryFile(dir=destination.parent,prefix='.readback-',delete=False) as output:
            temporary=Path(output.name)
            with urlopen(transfer['download_url'],timeout=180) as response:
                while True:
                    block=response.read(1024*1024)
                    if not block:break
                    size+=len(block)
                    if size>expected_size:raise ValueError('Readback exceeds expected size')
                    digest.update(block);output.write(block)
            output.flush();os.fsync(output.fileno())
        if size!=expected_size or digest.hexdigest()!=expected_sha:
            raise ValueError('Readback byte count or SHA differs')
        os.link(temporary,destination)
        return {'destination':str(destination),'bytes':size,'sha256':digest.hexdigest(),
                'authenticated_connector_file_materialized':True,'transfer_manifest_deleted':True}
    finally:
        if temporary is not None:temporary.unlink(missing_ok=True)
        transfer_manifest.unlink(missing_ok=True)


def split_archive(package_path, directory, *, part_bytes=64*1024*1024):
    """Respect the connector's per-file transfer cap with reversible parts."""
    if not isinstance(part_bytes,int) or isinstance(part_bytes,bool) or not 1<=part_bytes<=100*1024*1024:
        raise ValueError('Part size exceeds the documented transfer cap')
    package=json.loads(Path(package_path).read_text())
    source=Path(package['archive'])
    if source.stat().st_size!=package['bytes'] or sha_file(source)!=package['archive_sha256']:
        raise ValueError('Source archive changed before split')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    parts=[]
    with source.open('rb') as stream:
        while True:
            data=stream.read(part_bytes)
            if not data:break
            name=source.name+f'.part{len(parts)+1:03d}'
            target=directory/name
            with target.open('xb') as output:output.write(data)
            digest=hashlib.sha256(data).hexdigest()
            if sha_file(target)!=digest:raise ValueError('Local part readback differs')
            parts.append({'index':len(parts)+1,'name':name,'bytes':len(data),'sha256':digest})
    index={'schema':'mycarrier-chunked-model-backup-v1','archive_name':source.name,
           'archive_sha256':package['archive_sha256'],'archive_bytes':package['bytes'],
           'part_bytes':part_bytes,'parts':parts,'raw_images_included':False}
    write_json(directory/'parts-index.json',index)
    return {'parts_directory':str(directory.resolve()),'index_sha256':sha_file(directory/'parts-index.json'),
            'parts':len(parts),'archive_sha256':package['archive_sha256'],'archive_bytes':package['bytes']}


def assemble(index_path, parts_directory, destination):
    """Join strictly ordered, SHA-verified remote parts into a fresh ZIP."""
    index=json.loads(Path(index_path).read_text())
    if index.get('schema')!='mycarrier-chunked-model-backup-v1':raise ValueError('Unknown part index')
    directory=Path(parts_directory);destination=Path(destination)
    names=[]
    for ordinal,part in enumerate(index['parts'],1):
        if (part.get('index')!=ordinal or Path(part['name']).name!=part['name'] or
                part['name'] in names or not re.fullmatch('[0-9a-f]{64}',part['sha256'])):
            raise ValueError('Invalid part ordering or name')
        names.append(part['name'])
        path=directory/part['name']
        if path.stat().st_size!=part['bytes'] or sha_file(path)!=part['sha256']:
            raise ValueError('Readback part size or SHA differs')
    destination.parent.mkdir(parents=True,exist_ok=True)
    temporary=None
    try:
        digest=hashlib.sha256();size=0
        with tempfile.NamedTemporaryFile(dir=destination.parent,prefix='.assembled-',delete=False) as output:
            temporary=Path(output.name)
            for name in names:
                with (directory/name).open('rb') as source:
                    for block in iter(lambda:source.read(1024*1024),b''):
                        output.write(block);digest.update(block);size+=len(block)
            output.flush();os.fsync(output.fileno())
        if size!=index['archive_bytes'] or digest.hexdigest()!=index['archive_sha256']:
            raise ValueError('Reassembled archive differs')
        os.link(temporary,destination)
    finally:
        if temporary is not None:temporary.unlink(missing_ok=True)
    return {'readback_local_path':str(destination.resolve()),'archive_sha256':index['archive_sha256'],
            'bytes':index['archive_bytes'],'parts_verified':len(names),'reassembled_sha256_verified':True}


def verify_external(package_path, readback, *, file_id, location, folder_id):
    package=json.loads(Path(package_path).read_text())
    if not re.fullmatch('[A-Za-z0-9_-]+',file_id) or not re.fullmatch('[A-Za-z0-9_-]+',folder_id):
        raise ValueError('Invalid grounded Drive identifier')
    if not location.startswith('https://drive.google.com/file/d/'+file_id+'/'):
        raise ValueError('External location differs from grounded Drive file ID')
    checked=inspect_archive(readback,expected_sha=package['archive_sha256'])
    for key in ['bytes','manifest_name','manifest_sha256','verified_file_count']:
        if checked[key]!=package[key]:raise ValueError('External package identity differs')
    return dict(checked, schema='mycarrier-external-model-readback-v1',
                external_backup_verified=True,provider='Google Drive',
                external_file_id=file_id,external_folder_id=folder_id,location=location,
                readback_local_path=str(Path(readback).resolve()),
                archive_sha256=package['archive_sha256'],readback_sha256=checked['archive_sha256'],
                provider_checksum_returned=False,
                sha_source='Local archive and independently connector-fetched raw bytes; not a provider SHA',
                sharing_changed=False)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('inspect');p.add_argument('--archive',type=Path,required=True);p.add_argument('--expected-sha');p.add_argument('--output',type=Path,required=True)
    p=sub.add_parser('materialize');p.add_argument('--transfer-manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p=sub.add_parser('split');p.add_argument('--package',type=Path,required=True);p.add_argument('--directory',type=Path,required=True)
    p=sub.add_parser('assemble');p.add_argument('--index',type=Path,required=True);p.add_argument('--parts-directory',type=Path,required=True);p.add_argument('--destination',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p=sub.add_parser('verify');
    for key in ['package','readback','output']:p.add_argument('--'+key,type=Path,required=True)
    for key in ['file-id','location','folder-id']:p.add_argument('--'+key,required=True)
    args=parser.parse_args(argv)
    if args.command=='inspect':value=inspect_archive(args.archive,expected_sha=args.expected_sha)
    elif args.command=='materialize':value=materialize(args.transfer_manifest)
    elif args.command=='split':
        print(json.dumps(split_archive(args.package,args.directory)));return
    elif args.command=='assemble':value=assemble(args.index,args.parts_directory,args.destination)
    else:value=verify_external(args.package,args.readback,file_id=args.file_id,location=args.location,folder_id=args.folder_id)
    write_json(args.output,value)
    print(json.dumps(value,ensure_ascii=False))


if __name__=='__main__':
    try:main()
    except Exception as exc:
        # Network exceptions may contain signed URLs. Do not echo their text.
        print(json.dumps({'status':'failed','error_type':type(exc).__name__}))
        raise SystemExit(1)
