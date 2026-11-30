// unload8080.js - free VRAM/RAM held by the macube 8080 router model
//
// Run ONCE at the start of any llama-cli/llama-bench session (see
// private/README.md "Benchmark discipline"). llama-cli/-bench cannot
// unload the router's model; the router reports status.value "loaded".
//
//   node private/tools/unload8080.js

const BASE = 'http://127.0.0.1:8080';
const KEY = 'AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=';

async function req(path, opts = {}) {
  const r = await fetch(BASE + path, {
    ...opts,
    headers: { 'Authorization': 'Bearer ' + KEY, 'Content-Type': 'application/json', ...(opts.headers || {}) },
  });
  const t = await r.text();
  try { return { status: r.status, json: JSON.parse(t) }; } catch { return { status: r.status, text: t }; }
}

const props = await req('/models');
const loaded = (props.json?.data || [])
  .filter(m => ['running', 'loaded', 'loading'].includes(m.status?.value ?? m.state ?? ''))
  .map(m => m.id);
console.log('loaded:', JSON.stringify(loaded));
for (const id of loaded) {
  const res = await req('/models/unload', { method: 'POST', body: JSON.stringify({ model: id }) });
  console.log('unload', id, '->', res.status);
}
console.log('done');
