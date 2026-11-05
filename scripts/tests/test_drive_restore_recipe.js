const test = require("node:test");
const assert = require("node:assert/strict");
const {run, EXPECTED_DRIVE_SOURCE} = require("../drive_restore_recipe.js");

function fixture() {
  const listings = new Map([["root", []]]), files = new Map();
  const root = listings.get("root");
  root.push({id:"root_movie", title:"original.MOV", mime_type:"video/quicktime", size:"50"});
  let fileIndex = 0, sessionIndex = 0;
  for (let idIndex = 1; idIndex <= 174; idIndex++) {
    const name = "C" + String(idIndex).padStart(2, "0"), folderId = "folder_" + name;
    root.push({id:folderId, title:name, mime_type:"application/vnd.google-apps.folder"});
    const idChildren = [];
    listings.set(folderId, idChildren);
    for (let s = 1; s <= (idIndex === 1 ? 2 : 1); s++) {
      const sessionName = "session" + String(s).padStart(2, "0"), sessionId = folderId + "_" + sessionName;
      idChildren.push({id:sessionId, title:sessionName, mime_type:"application/vnd.google-apps.folder"});
      const images = [];
      listings.set(sessionId, images);
      const count = sessionIndex++ < 150 ? 5 : 4;
      for (let i = 0; i < count; i++) {
        const id = "drive_" + fileIndex;
        const size = Math.floor(EXPECTED_DRIVE_SOURCE.bytes / 850) + (fileIndex < EXPECTED_DRIVE_SOURCE.bytes % 850 ? 1 : 0);
        const title = idIndex === 21 && i < 2 ? "duplicate.HEIC" : "image_" + i + ".jpg";
        const meta = {id, title, mime_type: title.endsWith("HEIC") ? "image/heic" : "image/jpeg", size:String(size), parent_ids:[sessionId]};
        files.set(id, meta);
        images.push(meta);
        fileIndex++;
      }
    }
  }
  const counts = {fetch:0, download:0, checkpoints:0};
  const tools = {
    async mcp__codex_apps__google_drive_list_folder({url}) {
      const id = url.split("/").at(-1);
      return {structuredContent:{files:listings.get(id)}};
    },
    async mcp__codex_apps__google_drive_get_file_metadata({fileId}) {
      return {structuredContent:{file:files.get(fileId)}};
    },
    async mcp__codex_apps__google_drive_fetch({url,download_raw_file,include_base64}) {
      assert.equal(download_raw_file,true);
      assert.equal(include_base64,false);
      counts.fetch++;
      const meta=files.get(url.split("/").at(-2));
      return {structuredContent:{file_uri:{file_id:"file_"+meta.id,size_bytes:Number(meta.size)},
        private_download_url:"https://example.invalid/?token=never-persist-this"}};
    },
    async download_file({file_id}) {
      counts.download++;
      const meta=files.get(file_id.replace(/^file_/,""));
      return {workspace_path:"/workspace/staging/"+meta.id+"/"+meta.title,bytes:Number(meta.size)};
    }
  };
  const snapshots=[];
  const config={rootDriveId:"root",concurrency:20,retries:0,checkpoint:async state=>{
    counts.checkpoints++;
    snapshots.push(state);
    assert.equal(JSON.stringify(state).includes("never-persist-this"),false);
    assert.equal(JSON.stringify(state).includes("file_uri"),false);
  }};
  return {tools,config,counts,files,listings,snapshots};
}

test("full source is staged without inventing C21 collision aliases or persisting signed URLs",async()=>{
  const f=fixture(), result=await run(f.tools,f.config);
  assert.deepEqual(result.observed,EXPECTED_DRIVE_SOURCE);
  assert.equal(f.counts.download,850);
  assert.equal(result.entries.length,850);
  assert.equal(result.ready_for_local_plan,false);
  assert.equal(result.entries.filter(x=>x.relative_path===null).length,2);
  assert.equal(result.skipped_root_videos.length,1);
  assert.equal(result.local_sha256_computation_required,true);
  assert.equal(result.original_dataset_identity_verified,false);
});

test("explicit historical map fixes only known collision aliases",async()=>{
  const f=fixture();
  const ids=[...f.files.values()].filter(x=>x.title==="duplicate.HEIC").map(x=>x.id);
  f.config.exactNamingMap=Object.fromEntries(ids.map(id=>[id,"C21/session01/duplicate__"+id+".HEIC"]));
  f.config.namingMapProvenance="authenticated original source manifest SHA";
  const result=await run(f.tools,f.config);
  assert.equal(result.ready_for_local_plan,true);
  assert.equal(new Set(result.entries.map(x=>x.relative_path)).size,850);
});

test("resume requires fresh local SHA/size checks and reuses verified staged bytes",async()=>{
  const f=fixture(), prior=await run(f.tools,f.config);
  const next=fixture();
  next.config.resume=prior;
  next.config.verifyLocal=async entry=>({exists:true,bytes:entry.size,sha256:"a".repeat(64)});
  const result=await run(next.tools,next.config);
  assert.equal(next.counts.fetch,0);
  assert.equal(next.counts.download,0);
  assert.equal(result.local_sha256_computation_required,false);
  assert.equal(result.entries.every(x=>x.checksum_provenance==="local_download"),true);
});

test("source count drift blocks before a binary fetch",async()=>{
  const f=fixture();
  f.listings.get("folder_C174_session01").pop();
  await assert.rejects(run(f.tools,f.config),/counts\/total bytes/);
  assert.equal(f.counts.fetch,0);
  assert.equal(f.snapshots.at(-1).phase,"blocked_inventory_mismatch");
});

test("raw fetch must expose a top-level authenticated file URI",async()=>{
  const f=fixture();
  f.tools.mcp__codex_apps__google_drive_fetch=async()=>({structuredContent:{nested:{file_uri:{file_id:"file_wrong"}}}});
  await assert.rejects(run(f.tools,f.config),/Some source files could not be staged/);
  assert.equal(f.counts.download,0);
  assert.equal(f.snapshots.at(-1).failures.length,20);
});

test("local path from an earlier environment cannot be trusted without verification callback",async()=>{
  const f=fixture();
  f.config.resumeEntries=[{drive_id:"drive_0",workspace_path:"/workspace/old/missing.jpg"}];
  await assert.rejects(run(f.tools,f.config),/Resume requires/);
  assert.equal(f.counts.fetch,0);
});
