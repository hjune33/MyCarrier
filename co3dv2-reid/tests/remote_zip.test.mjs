import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import zlib from 'node:zlib';
import {spawn} from 'node:child_process';
import {Client, crc32, directory, member, parseCentral, safeName, sha256} from '../remote_zip.mjs';

function fixture({zip64 = false, method = 8, descriptor = false, name = 'suitcase/a/images/f.jpg', corruptCRC = false} = {}) {
  const data = Buffer.from('hello member integrity'), compressed = method === 8 ? zlib.deflateRawSync(data) : data;
  const local = Buffer.alloc(30), n = Buffer.from(name);
  local.writeUInt32LE(0x04034b50); local.writeUInt16LE(descriptor ? 8 : 0, 6); local.writeUInt16LE(method, 8);
  local.writeUInt16LE(n.length, 26);
  const cd = Buffer.alloc(46); cd.writeUInt32LE(0x02014b50);
  cd.writeUInt16LE(descriptor ? 8 : 0, 8); cd.writeUInt16LE(method, 10);
  cd.writeUInt32LE((crc32(data) + (corruptCRC ? 1 : 0)) >>> 0, 16);
  cd.writeUInt32LE(zip64 ? 0xffffffff : compressed.length, 20);
  cd.writeUInt32LE(zip64 ? 0xffffffff : data.length, 24);
  cd.writeUInt16LE(n.length, 28); cd.writeUInt16LE(zip64 ? 28 : 0, 30);
  cd.writeUInt32LE(zip64 ? 0xffffffff : 0, 42);
  const extra = Buffer.alloc(zip64 ? 28 : 0);
  if (zip64) {extra.writeUInt16LE(1); extra.writeUInt16LE(24, 2);
    extra.writeBigUInt64LE(BigInt(data.length), 4); extra.writeBigUInt64LE(BigInt(compressed.length), 12); extra.writeBigUInt64LE(0n, 20);}
  const payload = Buffer.concat([local, n, compressed, descriptor ? Buffer.alloc(16) : Buffer.alloc(0)]);
  const central = Buffer.concat([cd, n, extra]);
  const end = Buffer.alloc(22); end.writeUInt32LE(0x06054b50);
  end.writeUInt16LE(zip64 ? 0xffff : 1, 8); end.writeUInt16LE(zip64 ? 0xffff : 1, 10);
  end.writeUInt32LE(zip64 ? 0xffffffff : central.length, 12);
  end.writeUInt32LE(zip64 ? 0xffffffff : payload.length, 16);
  let record = Buffer.alloc(0), locator = Buffer.alloc(0);
  if (zip64) {record = Buffer.alloc(56); record.writeUInt32LE(0x06064b50); record.writeBigUInt64LE(44n, 4);
    record.writeBigUInt64LE(1n, 24); record.writeBigUInt64LE(1n, 32);
    record.writeBigUInt64LE(BigInt(central.length), 40); record.writeBigUInt64LE(BigInt(payload.length), 48);
    locator = Buffer.alloc(20); locator.writeUInt32LE(0x07064b50);
    locator.writeBigUInt64LE(BigInt(payload.length + central.length), 8); locator.writeUInt32LE(1, 16);}
  return {zip: Buffer.concat([payload, central, record, locator, end]), data, central};
}

async function server(zip, fn) {
  let mode = 'ok', calls = 0;
  const s = http.createServer((req, res) => {
    calls++;
    if (req.method === 'HEAD') {res.writeHead(200, {'content-length': zip.length, etag: mode === 'changed' ? '"v2"' : '"v1"'}); res.end(); return;}
    if (mode === 'retry' && calls <= 2) {res.writeHead(503, {'retry-after': '0'}); res.end(); return;}
    if (mode === '429' && calls <= 2) {res.writeHead(429, {'retry-after': '0'}); res.end(); return;}
    if (mode === 'full') {res.writeHead(200, {'content-length': zip.length}); res.end(zip); return;}
    if (mode === 'timeout') return;
    const [, lo, hi] = /^bytes=(\d+)-(\d+)$/.exec(req.headers.range);
    const start = Number(lo), end = Number(hi);
    const body = zip.subarray(start, end + 1);
    res.writeHead(206, {'content-range': `bytes ${mode === 'bad-range' ? 1 : start}-${end}/${zip.length}`,
      etag: mode === 'changed' ? '"v2"' : '"v1"', 'content-length': mode === 'short' ? body.length - 1 : body.length});
    res.end(mode === 'short' ? body.subarray(0, body.length - 1) : body);
  });
  await new Promise(r => s.listen(0, '127.0.0.1', r));
  const url = `http://127.0.0.1:${s.address().port}/suitcase_001.zip`;
  try {await fn({url, setMode: v => {mode = v; calls = 0;}, calls: () => calls});}
  finally {s.closeAllConnections(); await new Promise(r => s.close(r));}
}

test('CRC32 standard test vector', () => assert.equal(crc32(Buffer.from('123456789')), 0xcbf43926));
for (const options of [{method: 0}, {method: 8}, {zip64: true}, {descriptor: true}]) {
  test(`ZIP extraction ${JSON.stringify(options)}`, async () => {
    const f = fixture(options);
    await server(f.zip, async ({url}) => {
      const client = new Client(); const a = await directory(client, await client.head(url));
      assert.equal(a.entries.length, 1); assert.deepEqual(await member(client, a, a.entries[0]), f.data);
    });
  });
}
test('unsafe paths and malformed central directory rejected', () => {
  for (const n of ['../x', '/x', 'a/../b', 'a\\b', 'C:/x', 'a\0x']) assert.throws(() => safeName(n));
  assert.throws(() => parseCentral(Buffer.alloc(2), 100));
  const f = fixture(); const cd = Buffer.from(f.central); cd.writeUInt16LE(1, 8);
  assert.throws(() => parseCentral(cd, f.zip.length), /encrypted/);
  cd.writeUInt16LE(0, 8); cd.writeUInt16LE(99, 10);
  assert.throws(() => parseCentral(cd, f.zip.length), /compression/);
  assert.throws(() => parseCentral(f.central, 10), /outside/);
  const large = fixture({zip64: true});
  const unsafe = Buffer.from(large.central);
  unsafe.writeBigUInt64LE(2n ** 60n, 46 + Buffer.byteLength('suitcase/a/images/f.jpg') + 4);
  assert.throws(() => parseCentral(unsafe, large.zip.length), /unsafe ZIP integer/);
  assert.throws(() => parseCentral(Buffer.concat([f.central, f.central]), f.zip.length), /duplicate/);
});
test('CRC corruption and local header corruption rejected', async () => {
  for (const kind of ['crc', 'header']) {
    const f = fixture({corruptCRC: kind === 'crc'}); if (kind === 'header') f.zip.writeUInt32LE(0, 0);
    await server(f.zip, async ({url}) => {const c = new Client({sleep: async () => {}}), a = await directory(c, await c.head(url));
      await assert.rejects(member(c, a, a.entries[0]), kind === 'crc' ? /CRC32/ : /header/);});
  }
});
test('HTTP safety, retry, budget and timeout', async () => {
  const f = fixture();
  await server(f.zip, async ({url, setMode, calls}) => {
    for (const mode of ['full', 'bad-range', 'changed']) {
      const c = new Client({sleep: async () => {}}), a = await c.head(url); setMode(mode);
      await assert.rejects(c.range(a, 0, 10)); assert.equal(calls(), 1);
    }
    for (const mode of ['retry', '429']) {
      setMode('ok'); const c = new Client({sleep: async () => {}}), a = await c.head(url); setMode(mode);
      assert.equal((await c.range(a, 0, 10)).length, 11); assert.equal(c.retries, 2);
    }
    setMode('ok'); let c = new Client({transfer_limit_bytes: 4}), a = await c.head(url);
    await assert.rejects(c.range(a, 0, 10), /budget/);
    setMode('ok'); c = new Client({attempts: 2, sleep: async () => {}}); a = await c.head(url); setMode('short');
    await assert.rejects(c.range(a, 0, 10), /truncated/); assert.equal(c.retries, 1);
    setMode('ok'); c = new Client({attempts: 2, timeout_ms: 25, sleep: async () => {}}); a = await c.head(url); setMode('timeout');
    await assert.rejects(c.range(a, 0, 10)); assert.equal(c.retries, 1);
  });
});
function processJob(job, temp) {
  return new Promise(async resolve => {
    const file = path.join(temp, 'job.json'); await fs.writeFile(file, JSON.stringify(job));
    const p = spawn(process.execPath, [new URL('../remote_zip.mjs', import.meta.url).pathname, file]);
    let stdout = '', stderr = '';
    p.stdout.on('data', b => stdout += b); p.stderr.on('data', b => stderr += b);
    p.on('close', code => resolve({code, stdout, stderr}));
  });
}
test('worker interruption, restart reuse, corruption repair and archive change', async () => {
  const f = fixture(), temp = await fs.mkdtemp(path.join(os.tmpdir(), 'co3d-test-'));
  try {await server(f.zip, async ({url, setMode}) => {
    const c = new Client(), a = await directory(c, await c.head(url));
    await fs.mkdir(path.join(temp, 'cache')); await fs.writeFile(path.join(temp, 'cache/suitcase_001.zip.directory.json'), JSON.stringify(a));
    const job = {root: temp, config: {reserve_bytes: 0, storage_limit_bytes: 10 ** 7, transfer_limit_bytes: 10 ** 7},
      action: 'download', items: [{archive: 'suitcase_001.zip', name: a.entries[0].name}], stop_after: 1};
    let r = await processJob(job, temp); assert.equal(r.code, 1); assert.match(r.stderr, /controlled interruption/);
    delete job.stop_after; r = await processJob(job, temp); assert.equal(r.code, 0);
    assert.equal(JSON.parse(r.stdout).reused, 1); assert.equal(JSON.parse(r.stdout).transferred, 0);
    await fs.writeFile(path.join(temp, a.entries[0].name), 'damaged');
    r = await processJob(job, temp); assert.equal(r.code, 0); assert.equal(JSON.parse(r.stdout).downloaded, 1);
    assert.equal(sha256(await fs.readFile(path.join(temp, a.entries[0].name))), sha256(f.data));
    job.config.reserve_bytes = 10 ** 16; r = await processJob(job, temp); assert.match(r.stderr, /reserve/);
    job.config.reserve_bytes = 0; setMode('changed'); r = await processJob(job, temp); assert.notEqual(r.code, 0);
  });} finally {await fs.rm(temp, {recursive: true, force: true});}
});
