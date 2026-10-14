// Adapted from the preserved Phase 1 Evidence/remote_zip.mjs.
// No archive is downloaded in full; metadata is also extracted by member.
import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import zlib from 'node:zlib';
import {pathToFileURL} from 'node:url';

export const sha256 = b => crypto.createHash('sha256').update(b).digest('hex');
const table = Array.from({length: 256}, (_, n) => {
  for (let i = 0; i < 8; i++) n = n & 1 ? 0xedb88320 ^ (n >>> 1) : n >>> 1;
  return n >>> 0;
});
export function crc32(b) {
  let crc = 0xffffffff;
  for (const v of b) crc = table[(crc ^ v) & 255] ^ (crc >>> 8);
  return (crc ^ 0xffffffff) >>> 0;
}
function fail(message, retryable = false) {
  const error = new Error(message); error.retryable = retryable; throw error;
}
export function safeName(name) {
  if (!name || name.includes('\\') || name.includes('\0') || name.startsWith('/') ||
      /^[a-z]:/i.test(name) || name.split('/').some(p => p === '..' || p === '.')) fail('unsafe ZIP path');
  return name;
}
function safeInt(n) {
  const v = Number(n);
  if (!Number.isSafeInteger(v) || v < 0) fail('unsafe ZIP integer');
  return v;
}
function bounds(b, offset, size) {
  if (offset < 0 || size < 0 || offset + size > b.length) fail('truncated ZIP structure');
}
export async function atomicJSON(file, value) {
  await fs.mkdir(path.dirname(file), {recursive: true});
  await fs.writeFile(file + '.part', JSON.stringify(value, null, 2) + '\n');
  await fs.rename(file + '.part', file);
}

export class Client {
  constructor({attempts = 5, timeout_ms = 30000, transfer_limit_bytes = 1024 ** 3,
               onBytes = async () => {}, sleep = ms => new Promise(r => setTimeout(r, ms))} = {}) {
    Object.assign(this, {attempts, timeout_ms, transfer_limit_bytes, onBytes, sleep});
    this.transferred = 0; this.requests = 0; this.retries = 0;
  }
  async request(url, options, expected, limit) {
    for (let attempt = 0; attempt < this.attempts; attempt++) {
      let retryAfter = 0, response;
      try {
        response = await fetch(url, {...options, redirect: 'error',
          signal: AbortSignal.timeout(this.timeout_ms)});
        this.requests++;
        if (response.status !== expected) {
          const value = response.headers.get('retry-after');
          retryAfter = value ? Math.min(60000, Math.max(0, isNaN(Number(value)) ?
            Date.parse(value) - Date.now() : Number(value) * 1000)) : 0;
          await response.body?.cancel();
          fail(`HTTP ${response.status}; expected ${expected}`, response.status === 429 || response.status >= 500);
        }
        if (!limit) return {response, bytes: Buffer.alloc(0)};
        const length = response.headers.get('content-length');
        if (length && Number(length) > limit) { await response.body?.cancel(); fail('response too large'); }
        const encoding = response.headers.get('content-encoding');
        if (encoding && encoding !== 'identity') { await response.body?.cancel(); fail('encoded Range body'); }
        const chunks = []; let count = 0;
        for await (const chunk of response.body) {
          count += chunk.length; this.transferred += chunk.length;
          await this.onBytes(this.transferred);
          if (count > limit || this.transferred > this.transfer_limit_bytes) fail('transfer budget exceeded');
          chunks.push(chunk);
        }
        if (count !== limit) fail('truncated Range body', true);
        return {response, bytes: Buffer.concat(chunks)};
      } catch (error) {
        await response?.body?.cancel().catch(() => {});
        const retryable = error.retryable === true || error.name === 'TimeoutError' ||
          error.name === 'AbortError' || (error instanceof TypeError && error.message === 'fetch failed');
        if (!retryable || attempt + 1 === this.attempts) throw error;
        this.retries++; await this.sleep(Math.max(retryAfter, Math.min(8000, 500 * 2 ** attempt)));
      }
    }
  }
  async head(url) {
    const {response: r} = await this.request(url, {method: 'HEAD'}, 200, 0);
    const size = Number(r.headers.get('content-length'));
    if (!Number.isSafeInteger(size) || size <= 0) fail('HEAD missing archive size');
    return {url, size, etag: r.headers.get('etag'), lastModified: r.headers.get('last-modified')};
  }
  async range(archive, start, end) {
    if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || end < start || end >= archive.size)
      fail('invalid Range bounds');
    const headers = {Range: `bytes=${start}-${end}`, 'Accept-Encoding': 'identity'};
    if (archive.etag) headers['If-Match'] = archive.etag;
    const {response: r, bytes} = await this.request(archive.url, {headers}, 206, end - start + 1);
    if (r.headers.get('content-range') !== `bytes ${start}-${end}/${archive.size}`) fail('Content-Range mismatch');
    if (archive.etag && r.headers.get('etag') !== archive.etag) fail('archive ETag changed');
    if (!archive.etag && archive.lastModified && r.headers.get('last-modified') !== archive.lastModified)
      fail('archive modification time changed');
    if (bytes.length !== end - start + 1) fail('Range length mismatch');
    return bytes;
  }
}

export function parseCentral(cd, archiveSize) {
  const entries = [], seen = new Set();
  for (let i = 0; i < cd.length;) {
    bounds(cd, i, 46);
    if (cd.readUInt32LE(i) !== 0x02014b50) fail('central signature');
    const flags = cd.readUInt16LE(i + 8), method = cd.readUInt16LE(i + 10);
    if (flags & 1) fail('encrypted ZIP unsupported');
    if (![0, 8].includes(method)) fail('ZIP compression unsupported');
    const nl = cd.readUInt16LE(i + 28), el = cd.readUInt16LE(i + 30), cl = cd.readUInt16LE(i + 32);
    bounds(cd, i + 46, nl + el + cl);
    let compressed = cd.readUInt32LE(i + 20), uncompressed = cd.readUInt32LE(i + 24), offset = cd.readUInt32LE(i + 42);
    if (cd.readUInt16LE(i + 34) !== 0) fail('multi-disk ZIP unsupported');
    const extra = cd.subarray(i + 46 + nl, i + 46 + nl + el);
    let zip64 = false;
    for (let j = 0; j < extra.length;) {
      bounds(extra, j, 4); const id = extra.readUInt16LE(j), len = extra.readUInt16LE(j + 2);
      bounds(extra, j + 4, len);
      if (id === 1) {
        zip64 = true; let k = j + 4;
        const read = () => { if (k + 8 > j + 4 + len) fail('truncated ZIP64 extra');
          const n = safeInt(extra.readBigUInt64LE(k)); k += 8; return n; };
        if (uncompressed === 0xffffffff) uncompressed = read();
        if (compressed === 0xffffffff) compressed = read();
        if (offset === 0xffffffff) offset = read();
      }
      j += 4 + len;
    }
    if (!zip64 && [compressed, uncompressed, offset].includes(0xffffffff)) fail('missing ZIP64 extra');
    const name = safeName(cd.subarray(i + 46, i + 46 + nl).toString('utf8'));
    if (seen.has(name)) fail('duplicate archive path'); seen.add(name);
    if (offset + 30 + compressed > archiveSize) fail('member outside archive');
    entries.push({name, compressed, uncompressed, offset, method, flags, crc: cd.readUInt32LE(i + 16)});
    i += 46 + nl + el + cl;
  }
  return entries;
}
export async function directory(client, archive) {
  const tailStart = Math.max(0, archive.size - 131072);
  const tail = await client.range(archive, tailStart, archive.size - 1);
  let e = tail.length - 22;
  for (; e >= 0; e--) if (tail.readUInt32LE(e) === 0x06054b50 && e + 22 + tail.readUInt16LE(e + 20) === tail.length) break;
  if (e < 0) fail('EOCD not found');
  if (tail.readUInt16LE(e + 4) || tail.readUInt16LE(e + 6)) fail('multi-disk ZIP unsupported');
  let cdSize = tail.readUInt32LE(e + 12), cdOffset = tail.readUInt32LE(e + 16);
  let entryCount = tail.readUInt16LE(e + 10);
  if (cdSize === 0xffffffff || cdOffset === 0xffffffff || entryCount === 0xffff) {
    const loc = e - 20; bounds(tail, loc, 20);
    if (tail.readUInt32LE(loc) !== 0x07064b50 || tail.readUInt32LE(loc + 4) || tail.readUInt32LE(loc + 16) !== 1)
      fail('invalid ZIP64 locator');
    const off = safeInt(tail.readBigUInt64LE(loc + 8));
    const rec = await client.range(archive, off, off + 55);
    if (rec.readUInt32LE(0) !== 0x06064b50 || rec.readUInt32LE(16) || rec.readUInt32LE(20)) fail('invalid ZIP64 record');
    entryCount = safeInt(rec.readBigUInt64LE(32));
    cdSize = safeInt(rec.readBigUInt64LE(40)); cdOffset = safeInt(rec.readBigUInt64LE(48));
  }
  if (cdSize > 128 * 1024 ** 2 || cdOffset + cdSize > tailStart + e) fail('invalid central directory bounds');
  const cd = await client.range(archive, cdOffset, cdOffset + cdSize - 1);
  const entries = parseCentral(cd, archive.size);
  if (entries.length !== entryCount) fail('central entry count mismatch');
  return {...archive, cdSize, cdOffset, directorySha256: sha256(cd), entries};
}
async function memberOnce(client, archive, entry) {
  safeName(entry.name);
  if (entry.uncompressed > 128 * 1024 ** 2) fail('member output too large');
  const h = await client.range(archive, entry.offset, entry.offset + 29);
  if (h.readUInt32LE(0) !== 0x04034b50 || h.readUInt16LE(6) !== entry.flags || h.readUInt16LE(8) !== entry.method)
    fail('local header mismatch');
  const nl = h.readUInt16LE(26), el = h.readUInt16LE(28);
  const headerEnd = entry.offset + 30 + nl + el;
  const rest = await client.range(archive, entry.offset + 30, headerEnd - 1);
  if (rest.subarray(0, nl).toString('utf8') !== entry.name) fail('local name mismatch');
  const b = entry.compressed ? await client.range(archive, headerEnd, headerEnd + entry.compressed - 1) : Buffer.alloc(0);
  const out = entry.method === 0 ? b : zlib.inflateRawSync(b, {maxOutputLength: Math.max(1, entry.uncompressed)});
  if (out.length !== entry.uncompressed) fail('member size mismatch');
  if (crc32(out) !== entry.crc) fail('CRC32 mismatch');
  return out;
}
export async function member(client, archive, entry) {
  for (let attempt = 0; attempt < client.attempts; attempt++) {
    try {return await memberOnce(client, archive, entry);}
    catch (error) {
      const retryable = /CRC32 mismatch|member size mismatch/.test(error.message) ||
        ['Z_DATA_ERROR', 'Z_BUF_ERROR'].includes(error.code);
      if (!retryable || attempt + 1 === client.attempts) throw error;
      client.retries++; await client.sleep(Math.min(8000, 500 * 2 ** attempt));
    }
  }
}

async function run(job) {
  const {root, config} = job;
  await fs.mkdir(root, {recursive: true});
  const budgetPath = path.join(root, 'transfer.json');
  let previous = 0;
  try {previous = JSON.parse(await fs.readFile(budgetPath)).bytes;} catch (e) {if (e.code !== 'ENOENT') throw e;}
  const client = new Client({...config, transfer_limit_bytes: config.transfer_limit_bytes - previous,
    onBytes: n => atomicJSON(budgetPath, {bytes: previous + n})});
  const lock = path.join(root, 'download.lock');
  const handle = await fs.open(lock, 'wx');
  await handle.writeFile(JSON.stringify({pid: process.pid}));
  const storageCheck = async planned => {
    const stat = await fs.statfs(root);
    if (stat.bavail * stat.bsize - planned < config.reserve_bytes) fail('disk reserve insufficient');
    async function size(dir) {let n = 0; for (const e of await fs.readdir(dir, {withFileTypes: true})) {
      const p = path.join(dir, e.name); if (e.isSymbolicLink()) fail('symlink in data root');
      n += e.isDirectory() ? await size(p) : (await fs.stat(p)).size;
    } return n;}
    if (await size(root) + planned > config.storage_limit_bytes) fail('storage budget exceeded');
  };
  let downloaded = 0, reused = 0;
  try {
    await storageCheck(0);
    if (job.action === 'index') {
      for (const url of job.urls) {
        const cache = path.join(root, 'cache', path.basename(new URL(url).pathname) + '.directory.json');
        const identity = await client.head(url);
        let saved;
        try {saved = JSON.parse(await fs.readFile(cache));} catch (e) {if (e.code !== 'ENOENT') throw e;}
        if (saved && JSON.stringify([saved.size, saved.etag, saved.lastModified]) !==
            JSON.stringify([identity.size, identity.etag, identity.lastModified])) fail('archive identity changed; use new data root');
        if (!saved) {const listing = await directory(client, identity);
          await storageCheck(Buffer.byteLength(JSON.stringify(listing))); await atomicJSON(cache, listing); downloaded++;}
        else reused++;
      }
    } else if (job.action === 'metadata-zip') {
      const a = await client.head(job.url);
      if (a.size > 32 * 1024 ** 2) fail('metadata ZIP size exceeds bound');
      const dest = path.join(root, 'cache', 'suitcase_000.zip');
      let old;
      try {old = await fs.readFile(dest);} catch(e) {if (e.code !== 'ENOENT') throw e;}
      if (old && sha256(old) === config.metadata_sha256) reused++;
      else {
        await storageCheck(a.size * 2);
        const chunks = [];
        for (let start = 0; start < a.size; start += 1024 ** 2)
          chunks.push(await client.range(a, start, Math.min(a.size - 1, start + 1024 ** 2 - 1)));
        const zip = Buffer.concat(chunks);
        if (sha256(zip) !== config.metadata_sha256) fail('Phase 1 metadata ZIP SHA256 mismatch');
        await fs.writeFile(dest + '.part', zip); await fs.rename(dest + '.part', dest); downloaded++;
      }
    } else if (job.action === 'download') {
      const archives = new Map();
      for (const item of job.items) {
        if (!archives.has(item.archive)) {
          const a = JSON.parse(await fs.readFile(path.join(root, 'cache', item.archive + '.directory.json')));
          const now = await client.head(a.url);
          if (JSON.stringify([a.size, a.etag, a.lastModified]) !== JSON.stringify([now.size, now.etag, now.lastModified]))
            fail('archive identity changed');
          archives.set(item.archive, {...a, map: new Map(a.entries.map(e => [e.name, e]))});
        }
      }
      // Sequential writes avoid racing persistent byte budgets and checkpoints.
      // concurrency is an upper bound; v1 deliberately uses one worker.
      for (const item of job.items) {
        const a = archives.get(item.archive), e = a.map.get(item.name);
        if (!e) fail('missing member');
        const destination = path.join(root, safeName(item.name));
        let old, checkpoint;
        try {old = await fs.readFile(destination); checkpoint = JSON.parse(await fs.readFile(destination + '.verified.json'));}
        catch (error) {if (error.code !== 'ENOENT') throw error;}
        if (old && checkpoint && old.length === e.uncompressed && crc32(old) === e.crc && sha256(old) === checkpoint.sha256) {
          reused++; continue;
        }
        await storageCheck(e.uncompressed * 2);
        const out = await member(client, a, e);
        await fs.mkdir(path.dirname(destination), {recursive: true});
        await fs.writeFile(destination + '.part', out); await fs.rename(destination + '.part', destination);
        await atomicJSON(destination + '.verified.json', {archive: item.archive, size: out.length, crc32: e.crc,
          sha256: sha256(out), directorySha256: a.directorySha256});
        downloaded++;
        if (job.stop_after && downloaded >= job.stop_after) {fail('controlled interruption after checkpoint');}
      }
    } else fail('unknown worker action');
    console.log(JSON.stringify({downloaded, reused, transferred: client.transferred, requests: client.requests, retries: client.retries}));
  } finally {await handle.close(); await fs.unlink(lock);}
}
if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  try {await run(JSON.parse(await fs.readFile(process.argv[2], 'utf8')));}
  catch (error) {console.error(error.message); process.exitCode = 1;}
}
