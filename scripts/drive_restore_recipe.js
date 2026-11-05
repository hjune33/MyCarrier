/* Connector-side recipe. No Node/filesystem/network APIs are used here.
 * Evaluate this file in the tool orchestration runtime, then call run(tools, config).
 * config.checkpoint must durably save the sanitized JSON snapshot after every batch.
 * See docs/RECOVERY.md. This recipe stages source bytes; it never creates labels/splits.
 */
const EXPECTED_DRIVE_SOURCE = Object.freeze({ids: 174, sessions: 175, images: 850, bytes: 401271709});
const FOLDER_MIME = "application/vnd.google-apps.folder";

function recipePayload(result) {
  if (result?.isError) throw new Error("Connector returned an error");
  if (result?.structuredContent) return result.structuredContent;
  if (Array.isArray(result?.content)) {
    const blocks = result.content.filter(x => x.type === "text");
    if (blocks.length !== 1) throw new Error("Expected one structured connector response");
    return JSON.parse(blocks[0].text);
  }
  return typeof result === "string" ? JSON.parse(result) : result;
}

function recipeName(value) {
  if (typeof value !== "string" || !value || [".", ".."].includes(value)
      || /[\\/\x00-\x1f]/.test(value)) throw new Error("Unsafe original filename");
  return value;
}

function recipeId(value) {
  if (typeof value !== "string" || !/^[A-Za-z0-9_-]+$/.test(value)) throw new Error("Invalid provider ID");
  return value;
}

function recipeMetadata(payload) {
  const file = payload?.file || payload;
  const size = file.size === undefined || file.size === null ? null : Number(file.size);
  if (size !== null && (!Number.isSafeInteger(size) || size < 0)) throw new Error("Invalid provider size");
  return {id: recipeId(file.id), original_name: recipeName(file.name || file.title),
    mime_type: file.mimeType || file.mime_type, size,
    modified_time: file.modifiedTime || file.modified_time || null,
    parent_ids: file.parents || file.parent_ids || null};
}

function recipeChildren(payload, limit) {
  if (payload?.has_more || payload?.hasMore || payload?.truncated || payload?.next_page_token
      || payload?.nextPageToken || payload?.next_cursor) throw new Error("Folder listing is incomplete");
  const items = Array.isArray(payload) ? payload : payload.files || payload.items || payload.children || payload.results;
  if (!Array.isArray(items) || items.length >= limit) throw new Error("Cannot establish a complete folder listing");
  return items;
}

function recipeLocalPath(payload) {
  const path = payload?.workspace_path || payload?.path || payload?.local_path;
  const bytes = Number(payload?.bytes ?? payload?.byte_count ?? payload?.size_bytes ?? payload?.size);
  if (typeof path !== "string" || !path.startsWith("/") || /[\x00-\x1f]/.test(path)
      || !Number.isSafeInteger(bytes) || bytes < 0) throw new Error("Materialization did not return a local path and byte count");
  return {workspace_path: path, downloaded_bytes: bytes};
}

async function run(tools, config) {
  if (typeof config?.checkpoint !== "function") throw new Error("A durable checkpoint callback is required");
  const rootId = recipeId(config.rootDriveId);
  const concurrency = config.concurrency ?? 20;
  const retries = config.retries ?? 2;
  if (!Number.isInteger(concurrency) || concurrency < 1 || concurrency > 50
      || !Number.isInteger(retries) || retries < 0 || retries > 5) throw new Error("Invalid bounded concurrency/retry configuration");
  const listLimit = 1000;
  const resume = config.resume?.entries || config.resumeEntries || [];
  if (!Array.isArray(resume)) throw new Error("Persisted resume entries must be an array");
  if (resume.length && typeof config.verifyLocal !== "function") throw new Error("Resume requires a local byte-integrity verification callback");
  if (config.resume?.root_drive_id && config.resume.root_drive_id !== rootId) throw new Error("Resume belongs to a different Drive root");
  const byId = new Map();
  for (const entry of resume) {
    const id = recipeId(entry.drive_id);
    if (byId.has(id)) throw new Error("Duplicate Drive ID in persisted resume plan");
    byId.set(id, entry);
  }
  const state = {schema: "mycarrier-drive-stage-v1", root_drive_id: rootId,
    expected: {...EXPECTED_DRIVE_SOURCE}, phase: "listing", folders: [], source_files: [],
    entries: [], skipped_root_videos: [], failures: [],
    original_dataset_identity_verified: false, provider_checksums_used: false,
    local_sha256_computation_required: true, ready_for_local_plan: false};
  async function checkpoint() {
    // The callback receives only an explicit serializable whitelist. Raw tool
    // results, authenticated URIs, signed URLs and inline file content never enter it.
    await config.checkpoint(JSON.parse(JSON.stringify(state)));
  }
  async function retry(operation, label) {
    for (let attempt = 0; ; attempt++) {
      try { return await operation(); }
      catch (_) {
        if (attempt >= retries) throw new Error(label + " failed after bounded retries");
        const milliseconds = Math.min(1000 * (2 ** attempt), 8000);
        if (config.wait) await config.wait(milliseconds);
        else await new Promise(resolve => setTimeout(resolve, milliseconds));
      }
    }
  }
  const folders = [{id: rootId, relative: "", parent_id: null}];
  const seenFolders = new Set([rootId]), seenFiles = new Set();
  for (let cursor = 0; cursor < folders.length; cursor++) {
    const folder = folders[cursor];
    const raw = await retry(() => tools.mcp__codex_apps__google_drive_list_folder({
      url: "https://drive.google.com/drive/folders/" + folder.id, top_k: listLimit}), "Folder listing");
    const children = recipeChildren(recipePayload(raw), listLimit);
    for (const child of children) {
      const meta = recipeMetadata(child);
      const relative = folder.relative ? folder.relative + "/" + meta.original_name : meta.original_name;
      if (meta.mime_type === FOLDER_MIME || child.file_or_folder === "folder") {
        if (seenFolders.has(meta.id)) throw new Error("Repeated/cyclic folder membership");
        const depth = relative.split("/").length;
        if (depth > 2 || depth === 1 && !/^C[0-9]+$/.test(meta.original_name)
            || depth === 2 && !/^session[0-9]+$/.test(meta.original_name)) throw new Error("Unexpected original ID/session folder structure");
        seenFolders.add(meta.id);
        const next = {id: meta.id, relative, parent_id: folder.id};
        folders.push(next);
        state.folders.push(next);
      } else if (!folder.relative && /\.mov$/i.test(meta.original_name)) {
        state.skipped_root_videos.push({drive_id: meta.id, original_name: meta.original_name});
      } else {
        if (!String(meta.mime_type).startsWith("image/") || folder.relative.split("/").length !== 2
            || meta.size === null) throw new Error("Unexpected source file/MIME/size");
        if (seenFiles.has(meta.id)) throw new Error("A source Drive ID appears in multiple places");
        seenFiles.add(meta.id);
        state.source_files.push({...meta, drive_id: meta.id, parent_id: folder.id,
          source_relative_path: relative});
      }
    }
    if ((cursor + 1) % concurrency === 0) await checkpoint();
  }
  state.observed = {ids: state.folders.filter(x => x.relative.split("/").length === 1).length,
    sessions: state.folders.filter(x => x.relative.split("/").length === 2).length,
    images: state.source_files.length, bytes: state.source_files.reduce((sum, x) => sum + x.size, 0)};
  if (Object.keys(EXPECTED_DRIVE_SOURCE).some(key => state.observed[key] !== EXPECTED_DRIVE_SOURCE[key])) {
    state.phase = "blocked_inventory_mismatch";
    await checkpoint();
    throw new Error("Drive counts/total bytes do not match the recorded 174/175/850/401271709 source");
  }
  const sourceIds = new Set(state.source_files.map(x => x.drive_id));
  if ([...byId.keys()].some(id => !sourceIds.has(id))) throw new Error("Resume includes unknown Drive source IDs");
  const mapping = config.exactNamingMap || {};
  if (Object.keys(mapping).some(id => !sourceIds.has(id))) throw new Error("Naming map includes unknown Drive source IDs");
  const collisions = new Map();
  for (const file of state.source_files) {
    const key = file.source_relative_path.toLowerCase();
    collisions.set(key, [...(collisions.get(key) || []), file.drive_id]);
  }
  const finalPaths = new Set();
  for (const file of state.source_files) {
    const alias = mapping[file.drive_id];
    const collision = collisions.get(file.source_relative_path.toLowerCase()).length > 1;
    file.relative_path = alias ?? (collision ? null : file.source_relative_path);
    file.dataset_mapping_status = file.relative_path ? (alias ? "explicit_verified_map" : "original_unique_path") : "needs_verified_alias";
    if (alias) {
      const parts = String(alias).split("/");
      if (parts.length !== 3 || parts.slice(0, 2).join("/") !== file.source_relative_path.split("/").slice(0, 2).join("/")) throw new Error("Naming map must preserve original ID/session membership");
      parts.forEach(recipeName);
      if (!config.namingMapProvenance) throw new Error("Exact naming aliases require their historical provenance");
    }
    if (file.relative_path) {
      const key = file.relative_path.toLowerCase();
      if (finalPaths.has(key)) throw new Error("Naming map still has target collisions");
      finalPaths.add(key);
    }
  }
  state.naming_map_provenance = config.namingMapProvenance || null;
  state.phase = "downloading";
  await checkpoint();
  async function stage(file) {
    const metaResult = await retry(() => tools.mcp__codex_apps__google_drive_get_file_metadata({
      fileId: file.drive_id, fields: "id,name,mimeType,size,modifiedTime,parents,md5Checksum,sha256Checksum"}), "Source metadata");
    const meta = recipeMetadata(recipePayload(metaResult));
    if (meta.id !== file.drive_id || meta.size !== file.size || meta.mime_type !== file.mime_type
        || meta.original_name !== file.original_name
        || meta.parent_ids && !meta.parent_ids.includes(file.parent_id)) throw new Error("Source metadata changed after listing");
    const old = byId.get(file.drive_id);
    let local;
    if (old) {
      if (old.size !== meta.size || old.original_name !== meta.original_name) throw new Error("Persisted source identity/size differs");
      const checked = await config.verifyLocal(old);
      if (checked?.exists && checked.bytes === meta.size && checked.sha256
          && (!old.sha256 || checked.sha256 === old.sha256)) {
        local = {workspace_path: old.workspace_path, downloaded_bytes: checked.bytes, sha256: checked.sha256};
      }
    }
    if (!local) {
      const fetched = recipePayload(await retry(() => tools.mcp__codex_apps__google_drive_fetch({
        url: "https://drive.google.com/file/d/" + file.drive_id + "/view", download_raw_file: true,
        include_base64: false}), "Raw source fetch"));
      // Deliberately do not search arbitrary nested file IDs or use download URLs.
      const ref = fetched?.file_uri;
      if (!ref || typeof ref !== "object" || typeof ref.file_id !== "string") throw new Error("Missing top-level authenticated file_uri.file_id");
      const sedimentId = ref.file_id.replace(/^sediment:\/\//, "");
      if (!/^file_[A-Za-z0-9_-]+$/.test(sedimentId)) throw new Error("Expected a Sediment-backed file ID");
      const refSize = ref.size_bytes ?? ref.size;
      if (refSize !== undefined && Number(refSize) !== meta.size) throw new Error("Fetched reference size mismatch");
      local = recipeLocalPath(recipePayload(await retry(() => tools.download_file({file_id: sedimentId}), "Authenticated materialization")));
      if (local.downloaded_bytes !== meta.size) throw new Error("Materialized byte count differs from Drive metadata");
    }
    return {relative_path: file.relative_path, source_relative_path: file.source_relative_path,
      dataset_mapping_status: file.dataset_mapping_status, workspace_path: local.workspace_path,
      drive_id: meta.id, parent_id: file.parent_id, original_name: meta.original_name,
      mime_type: meta.mime_type, size: meta.size, modified_time: meta.modified_time,
      downloaded_bytes: local.downloaded_bytes, ...(local.sha256 ? {sha256: local.sha256} : {}),
      checksum_provenance: local.sha256 ? "local_download" : "local_download_pending"};
  }
  for (let offset = 0; offset < state.source_files.length; offset += concurrency) {
    const chunk = state.source_files.slice(offset, offset + concurrency);
    const results = await Promise.allSettled(chunk.map(stage));
    results.forEach((result, index) => {
      if (result.status === "fulfilled") state.entries.push(result.value);
      else state.failures.push({drive_id: chunk[index].drive_id, operation: "source_staging_failed"});
    });
    if (state.failures.length) state.phase = "blocked_staging_failure";
    await checkpoint();
    if (state.failures.length) throw new Error("Some source files could not be staged; inspect sanitized checkpoint and resume by Drive ID");
  }
  state.phase = "staged";
  state.ready_for_local_plan = state.entries.every(x => x.relative_path !== null);
  state.local_sha256_computation_required = state.entries.some(x => !x.sha256);
  await checkpoint();
  return state;
}

// CommonJS is optional, solely for local unit tests. The orchestration runtime
// can evaluate this source and call the lexical run(tools, config) directly.
if (typeof module !== "undefined") module.exports = {run, EXPECTED_DRIVE_SOURCE};
