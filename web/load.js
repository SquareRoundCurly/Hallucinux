// Use a single transfer and hash bounded slices of the actual inference buffers.
// Fetches contain only public asset URLs. Conversations never go into the cache.
async function digest(bytes) {
  const sha = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return Array.from(sha, x => x.toString(16).padStart(2, "0")).join("");
}

export async function readManifest() {
  const response = await fetch("./assets/manifest.json", {cache: "no-cache"});
  if (!response.ok) throw new Error("Missing browser asset manifest");
  return response.json();
}

export async function localAsset(file, progress) {
  const response = await fetch(file.url);
  if (!response.ok) throw new Error("Runtime download failed (" + response.status + ")");
  let received = 0;
  let stream = response.body.pipeThrough(new TransformStream({
    transform(part, controller) {
      received += part.length;
      progress(received);
      controller.enqueue(part);
    }
  }));
  if (file.expanded !== file.size) stream = stream.pipeThrough(new DecompressionStream("gzip"));
  const bytes = new Uint8Array(file.expanded);
  let at = 0;
  const reader = stream.getReader();
  while (true) {
    const {value, done} = await reader.read();
    if (done) break;
    bytes.set(value, at);
    at += value.length;
  }
  if (at !== file.expanded || received !== file.size || await digest(bytes) !== file.sha256) {
    throw new Error("Local asset failed its integrity check. Reload the page.");
  }
  return bytes;
}

async function weightCache() {
  try {
    return await caches.open("hallucinux-qwen-v1");
  } catch {
    return null; // No persistent storage in some private browser sessions.
  }
}

export async function upstream(file, target, progress) {
  if (target.length !== file.size) throw new Error("Unexpected model buffer size");
  let cache = await weightCache();
  let reader, pending;
  let at = 0, index = 0;
  // Only resume a verified prefix. No arbitrary range stitching.
  for (; cache && index < file.hashes.length; index++) {
    let hit;
    const url = new URL("./cache/" + file.hashes[index], import.meta.url);
    try {
      hit = await cache.match(url);
      if (!hit) break;
      const bytes = new Uint8Array(await hit.arrayBuffer());
      if (bytes.length !== Math.min(file.chunk, file.size - at) ||
          await digest(bytes) !== file.hashes[index]) {
        await cache.delete(url);
        break;
      }
      target.set(bytes, at);
      at += bytes.length;
      progress(at);
    } catch { cache = null; break; }
  }
  if (at === file.size) return;
  const response = await fetch(file.url, {
    headers: at ? {Range: "bytes=" + at + "-"} : {},
    credentials: "omit", cache: "no-store", referrerPolicy: "no-referrer"
  });
  if (response.status === 200) { at = 0; index = 0; }
  else if (response.status !== 206 ||
    response.headers.get("content-range") !== "bytes " + at + "-" + (file.size - 1) + "/" + file.size) {
    throw new Error("Qwen download failed (" + response.status + "). Retry to resume.");
  }
  reader = response.body.getReader();
  try {
    for (; index < file.hashes.length; index++) {
      const start = at, end = Math.min(file.size, at + file.chunk);
      while (at < end) {
        if (!pending?.length) {
          const {value, done} = await reader.read();
          if (done) throw new Error("Incomplete model download. Retry to resume.");
          pending = value;
        }
        const n = Math.min(end - at, pending.length);
        target.set(pending.subarray(0, n), at);
        pending = pending.subarray(n);
        at += n;
        progress(at);
      }
      const part = target.subarray(start, end);
      if (await digest(part) !== file.hashes[index]) {
        throw new Error("Qwen data failed its integrity check. Retry to resume.");
      }
      if (cache) {
        const url = new URL("./cache/" + file.hashes[index], import.meta.url);
        try { await cache.put(url, new Response(part)); }
        catch { cache = null; }
      }
    }
    if (at !== file.size || pending?.length || !(await reader.read()).done) {
      throw new Error("Incorrect Qwen file size");
    }
  } finally { await reader.cancel().catch(() => {}); }
}
