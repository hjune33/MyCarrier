"""Verify every delivered file, then run one synthetic embedding offline."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def verify_files(directory: Path) -> dict:
    manifest = directory / 'MANIFEST.sha256'
    if not manifest.is_file():
        raise ValueError('MANIFEST.sha256 is missing; extract the complete ZIP')
    names = set()
    total = 0
    for line in manifest.read_text(encoding='utf-8').splitlines():
        digest, name = line.split('  ', 1)
        path = directory / name
        if (len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest)
                or name in names or Path(name).is_absolute() or '..' in Path(name).parts
                or path.is_symlink() or not path.is_file()):
            raise ValueError('Invalid or missing package member: ' + name)
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                h.update(chunk)
        if h.hexdigest() != digest:
            raise ValueError('SHA-256 mismatch: ' + name)
        names.add(name)
        total += path.stat().st_size
    required = {'embedder.py', 'config.json', 'requirements.txt', 'README.md',
                'verify_package.py', 'weights/epoch-003.pt',
                'weights/dinov2-base/model.safetensors', 'weights/dinov2-base/config.json',
                'MODEL_SOURCE.md', 'third_party/DINOV2_LICENSE.txt',
                'third_party/UPSTREAM_MODEL_LICENSE_METADATA.json', 'VERIFICATION.json'}
    if not required.issubset(names):
        raise ValueError('Required files missing from manifest: ' + str(sorted(required - names)))
    return {'files_verified': len(names), 'bytes_verified': total}


def synthetic_image():
    import numpy as np
    from PIL import Image
    y, x = np.indices((271, 383), dtype=np.int32)
    pixels = np.stack(((x * 3 + y) % 256, (x + y * 2) % 256,
                       (x * 7 + y * 5) % 256), axis=-1).astype(np.uint8)
    return Image.fromarray(pixels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='auto', help='cpu, mps, cuda[:index], auto')
    parser.add_argument('--image', type=Path, help='Optional permitted still photo; default is a generated test pattern')
    parser.add_argument('--files-only', action='store_true')
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent
    result = verify_files(directory)
    if not args.files_only:
        import numpy as np
        from embedder import CarrierEmbedder
        embedder = CarrierEmbedder(device=args.device)
        if args.image is not None:
            vector = embedder.embed(args.image)
        else:
            with synthetic_image() as image:
                vector = embedder.embed(image)
        norm = float(np.linalg.norm(vector.astype(np.float64)))
        if vector.shape != (128,) or vector.dtype != np.float32 or not np.isfinite(vector).all() or abs(norm - 1) > 2e-5:
            raise ValueError('Invalid model output')
        result.update(device=str(embedder.device), shape=list(vector.shape), dtype=str(vector.dtype),
                      l2_norm=norm, synthetic_input=args.image is None)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
