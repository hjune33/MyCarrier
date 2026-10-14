import fs from 'node:fs/promises';
import zlib from 'node:zlib';
export let transferred = 0;
export async function range(url,start,end) {
 const r=await fetch(url,{headers:{Range:`bytes=${start}-${end}`},signal:AbortSignal.timeout(30000)});
 if(r.status!==206){await r.body?.cancel();throw Error(`Expected 206, got ${r.status}`);}
 const b=Buffer.from(await r.arrayBuffer()); transferred+=b.length;
 if(b.length!==end-start+1)throw Error('range size mismatch');return b;
}
export async function directory(url,size) {
 const tail=await range(url,Math.max(0,size-131072),size-1);
 const e=tail.lastIndexOf(Buffer.from('504b0506','hex'));
 if(e<0)throw Error('EOCD not found');
 let cdSize=tail.readUInt32LE(e+12),cdOffset=tail.readUInt32LE(e+16);
 if(cdSize===0xffffffff||cdOffset===0xffffffff){
  const loc=tail.lastIndexOf(Buffer.from('504b0607','hex'),e);
  const off=Number(tail.readBigUInt64LE(loc+8));
  const rec=await range(url,off,off+55);
  cdSize=Number(rec.readBigUInt64LE(40));cdOffset=Number(rec.readBigUInt64LE(48));
 }
 const cd=await range(url,cdOffset,cdOffset+cdSize-1);let entries=[];
 for(let i=0;i<cd.length;){
  if(cd.readUInt32LE(i)!==0x02014b50)throw Error('central signature');
  let compressed=cd.readUInt32LE(i+20),uncompressed=cd.readUInt32LE(i+24),offset=cd.readUInt32LE(i+42);
  const nl=cd.readUInt16LE(i+28),el=cd.readUInt16LE(i+30),cl=cd.readUInt16LE(i+32);
  const extra=cd.subarray(i+46+nl,i+46+nl+el);
  for(let j=0;j+4<=extra.length;){const id=extra.readUInt16LE(j),len=extra.readUInt16LE(j+2);if(id===1){let k=j+4;if(uncompressed===0xffffffff){uncompressed=Number(extra.readBigUInt64LE(k));k+=8;}if(compressed===0xffffffff){compressed=Number(extra.readBigUInt64LE(k));k+=8;}if(offset===0xffffffff){offset=Number(extra.readBigUInt64LE(k));}}j+=4+len;}
  entries.push({name:cd.subarray(i+46,i+46+nl).toString(),compressed,uncompressed,offset,method:cd.readUInt16LE(i+10),crc:cd.readUInt32LE(i+16)});
  i+=46+nl+el+cl;
 }
 return {url,size,cdSize,cdOffset,entries};
}
export async function member(archive,entry) {
 const h=await range(archive.url,entry.offset,entry.offset+29);
 const start=entry.offset+30+h.readUInt16LE(26)+h.readUInt16LE(28);
 const b=await range(archive.url,start,start+entry.compressed-1);
 const out=entry.method===0?b:entry.method===8?zlib.inflateRawSync(b):null;
 if(!out||out.length!==entry.uncompressed)throw Error('member size/method');return out;
}
