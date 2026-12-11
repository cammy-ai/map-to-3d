// The models: Depth Anything V2 Small (Apache-2.0) for depth, MODNet
// (Apache-2.0) for cutting out whoever stands in front, MI-GAN (MIT) for
// painting the picture in behind them; all run by onnxruntime-web (MIT) on its
// WebAssembly backend. Everything they need is served beside the page: nothing
// is fetched from another host, and the picture never leaves the browser.
// Normally loaded by depth-worker.js; depth.js loads it on the main thread
// instead where a worker cannot be started.
import * as ort from '../ort/ort.wasm.min.mjs';

const ROOT = new URL('../', import.meta.url);
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];

// One session per model, opened the first time it is asked for.
const sessions = new Map();
let runtime = null;

// Download one file, reporting how many bytes have arrived.
async function fetchBytes(path, onBytes) {
  const res = await fetch(new URL(path, ROOT));
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  if (!res.body) { const b = new Uint8Array(await res.arrayBuffer()); onBytes(b.length); return b; }
  const reader = res.body.getReader(), chunks = [];
  let n = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); n += value.length; onBytes(value.length);
  }
  const out = new Uint8Array(n);
  let o = 0;
  for (const c of chunks) { out.set(c, o); o += c.length; }
  return out;
}

// Base64 text, as bytes, back to the bytes it stands for.
const B64 = new Uint8Array(256);
for (let i = 0; i < 64; i++) B64['ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'.charCodeAt(i)] = i;
function fromBase64(txt) {
  let len = txt.length;
  while (len && (txt[len - 1] === 10 || txt[len - 1] === 13 || txt[len - 1] === 32)) len--;
  if (len % 4) throw new Error('model part is cut short');
  const pad = txt[len - 1] === 61 ? (txt[len - 2] === 61 ? 2 : 1) : 0;
  const out = new Uint8Array(len / 4 * 3 - pad), whole = out.length - (out.length % 3);
  let i = 0, o = 0;
  for (; o < whole; i += 4, o += 3) {
    const v = (B64[txt[i]] << 18) | (B64[txt[i + 1]] << 12) | (B64[txt[i + 2]] << 6) | B64[txt[i + 3]];
    out[o] = v >> 16; out[o + 1] = (v >> 8) & 255; out[o + 2] = v & 255;
  }
  if (o < out.length) {
    const v = (B64[txt[i]] << 18) | (B64[txt[i + 1]] << 12) | (B64[txt[i + 2]] << 6);
    out[o++] = v >> 16;
    if (o < out.length) out[o] = (v >> 8) & 255;
  }
  return out;
}

// A file may be stored deflated (a zlib stream) to stay inside the host's size
// limit; one that is not is passed through as it is.
async function inflated(bytes) {
  if (!(bytes[0] === 0x78 && ((bytes[0] << 8) | bytes[1]) % 31 === 0)) return bytes;
  return new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate'))).arrayBuffer());
}

// The WebAssembly runtime, fetched once and shared by every model. It is
// stored like the models: deflated, as base64 text.
function startRuntime(model, tick) {
  if (!runtime) {
    runtime = fetchBytes(model.wasm, tick).then(txt => inflated(fromBase64(txt))).then(wasm => {
      ort.env.wasm.wasmBinary = wasm.buffer;
      // threads need a cross-origin isolated page; without one this runs on a single thread
      ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
    });
    runtime.catch(() => { runtime = null; });
  }
  return runtime;
}

// A model is stored as base64 text in parts (the host serves text, and caps
// the size of one file): fetch them together, decode them and join them back
// into one ONNX file.
async function load(model, say) {
  let got = 0;
  const total = model.bytes + (runtime ? 0 : model.wasmBytes);
  const tick = n => { got += n; say('load', Math.min(0.99, got / total)); };
  const [, ...parts] = await Promise.all([
    startRuntime(model, tick), ...model.parts.map(p => fetchBytes(p, tick).then(fromBase64)),
  ]);
  let size = 0;
  for (const p of parts) size += p.length;
  const joined = new Uint8Array(size);
  let o = 0;
  for (const p of parts) { joined.set(p, o); o += p.length; }
  const onnx = await inflated(joined);
  if (model.size && onnx.length !== model.size) throw new Error('the model did not arrive whole');
  say('start', 1);
  return ort.InferenceSession.create(onnx, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
}
function open(model, say) {
  const key = model.parts[0];
  let s = sessions.get(key);
  if (!s) {
    s = load(model, say);
    sessions.set(key, s);
    s.catch(() => sessions.delete(key));
  }
  return s;
}

// The picture as the three colour planes a model takes, (v / 255 - mean) / std.
function planes(rgba, n, mean, std) {
  const x = new Float32Array(3 * n);
  for (let p = 0, i = 0; p < n; p++, i += 4) {
    x[p] = (rgba[i] / 255 - mean[0]) / std[0];
    x[n + p] = (rgba[i + 1] / 255 - mean[1]) / std[1];
    x[2 * n + p] = (rgba[i + 2] / 255 - mean[2]) / std[2];
  }
  return x;
}

// Relative inverse depth (larger = nearer), at the size the model answers in.
async function depth(session, { rgba, w, h }) {
  const x = planes(rgba, w * h, MEAN, STD);
  const out = await session.run({ [session.inputNames[0]]: new ort.Tensor('float32', x, [1, 3, h, w]) });
  const t = out[session.outputNames[0]], dims = t.dims;
  return { depth: Float32Array.from(t.data), w: dims[dims.length - 1], h: dims[dims.length - 2] };
}

// How much of each pixel belongs to the person in front, 0..1.
async function matte(session, { rgba, w, h }) {
  const x = planes(rgba, w * h, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]);
  const out = await session.run({ [session.inputNames[0]]: new ort.Tensor('float32', x, [1, 3, h, w]) });
  return { alpha: Float32Array.from(out[session.outputNames[0]].data), w, h };
}

// The picture with the pixels marked in `hole` painted over from what is
// around them. The model takes whole bytes, and a mask of what to keep.
async function inpaint(session, { rgba, hole, w, h }) {
  const n = w * h, x = new Uint8Array(3 * n), keep = new Uint8Array(n);
  for (let p = 0, i = 0; p < n; p++, i += 4) {
    x[p] = rgba[i]; x[n + p] = rgba[i + 1]; x[2 * n + p] = rgba[i + 2];
    keep[p] = hole[p] ? 0 : 255;
  }
  const out = await session.run({ image: new ort.Tensor('uint8', x, [1, 3, h, w]), mask: new ort.Tensor('uint8', keep, [1, 1, h, w]) });
  const t = out[session.outputNames[0]].data, px = new Uint8ClampedArray(n * 4);
  for (let p = 0, i = 0; p < n; p++, i += 4) { px[i] = t[p]; px[i + 1] = t[n + p]; px[i + 2] = t[2 * n + p]; px[i + 3] = 255; }
  return { rgba: px, w, h };
}

// One run of one model; `task` says which ('matte', 'inpaint', depth if left
// out). `say(stage, value)` reports progress: 'load' with a 0..1 fraction
// while the model downloads, then 'start' and 'run'.
export async function infer(job, say) {
  const session = await open(job.model, say);
  say('run', 0);
  const t0 = performance.now();
  const r = await (job.task === 'matte' ? matte : job.task === 'inpaint' ? inpaint : depth)(session, job);
  return { ...r, ms: performance.now() - t0, threads: ort.env.wasm.numThreads };
}
