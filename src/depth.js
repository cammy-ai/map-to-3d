// A depth map for a picture that came without one.
//
// The viewer needs depth to build geometry. When only a picture is uploaded,
// Depth Anything V2 Small estimates it in a worker and the result is written
// as an ordinary gray depth map (white = near), so it goes through the same
// slot and the same decoding as a map made anywhere else.
//
// What the model returns is relative inverse depth: larger = nearer, right up
// to an unknown scale and offset. The map stores it as it is, stretched to
// 0..1, and the viewer's "Inverse" gray curve turns it into depth, with the
// Gray depth range slider standing in for the unknown offset.

// The model file, stored as base64 text in parts that are decoded and joined
// again where it runs. `bytes` is what has to be downloaded, `size` the model.
export const RUNTIME = { wasm: 'ort/ort-wasm-simd-threaded.wasm.z.b64.txt', wasmBytes: 5056624 };
const MODEL = {
  ...RUNTIME,
  parts: [1, 2, 3, 4, 5].map(i => `models/depth-anything-v2-small/model.part${i}.b64.txt`),
  bytes: 132081120, size: 99060839,
};
const PATCH = 14;        // the model works on 14 px patches
const OUT_LONG = 1440;   // long side of the map written out (the viewer samples no higher)

let worker = null, seq = 0, onMain = false;
const waiting = new Map();

// A worker that cannot start (the host may not allow one) is not an error in
// the estimate: mark it so the job can be run on the main thread instead.
function workerFailed(message) {
  const err = new Error(message || 'the depth worker could not start');
  err.workerFailed = true;
  for (const job of waiting.values()) job.reject(err);
  waiting.clear();
  if (worker) worker.terminate();
  worker = null;
}

function ensureWorker() {
  if (worker) return worker;
  worker = new Worker(new URL('./depth-worker.js', import.meta.url), { type: 'module' });
  worker.onmessage = e => {
    const job = waiting.get(e.data.id);
    if (!job) return;
    if (e.data.progress) return job.onProgress(e.data.progress, e.data.value);
    waiting.delete(e.data.id);
    e.data.error ? job.reject(new Error(e.data.error)) : job.resolve(e.data);
  };
  worker.onerror = e => { e.preventDefault(); workerFailed(e.message); };
  return worker;
}

function viaWorker(job, onProgress) {
  return new Promise((resolve, reject) => {
    const id = ++seq;
    waiting.set(id, { resolve, reject, onProgress });
    try { ensureWorker().postMessage({ id, ...job }); }
    catch (e) { waiting.delete(id); const err = new Error(String(e && e.message ? e.message : e)); err.workerFailed = true; reject(err); }
  });
}

// One estimate at a time: the model's session cannot run two at once. A
// request that is no longer wanted when its turn comes (`alive` says so) is
// skipped instead of being worked through.
let queue = Promise.resolve();
function run(job, onProgress, alive) { return inTurn(alive, () => runNow(job, onProgress)); }
// `work` gets a turn of its own, in which it may run several models one after
// another (runNow) with nothing else getting in between.
export function inTurn(alive, work) {
  const turn = queue.then(() => {
    if (!alive()) { const err = new Error('cancelled'); err.cancelled = true; throw err; }
    return work();
  });
  queue = turn.catch(() => {});
  return turn;
}

export async function runNow(job, onProgress) {
  if (!onMain) {
    try { return await viaWorker(job, onProgress); }
    catch (e) { if (!e.workerFailed) throw e; onMain = true; console.warn('Model worker unavailable, running on the main thread:', e.message); }
  }
  const core = await import('./depth-core.js');
  return core.infer(job, onProgress);
}

const canvas = document.createElement('canvas');
const ctx = canvas.getContext('2d', { willReadFrequently: true });

// Estimate depth for an image. `size` is the long side the model sees, in
// pixels; more is sharper and slower. Resolves to a PNG blob, its numbers, and
// `field`: the same map as numbers at the model's own size, which the viewer
// builds from so that the 8-bit picture of it does not terrace the surface.
//
// `tiles` > 1 adds detail the model cannot see in one look: the picture is
// also estimated as tiles × tiles overlapping pieces, each at the full `size`,
// and their fine detail is laid over the whole picture's estimate (see fuse).
export async function estimateDepth(img, size, onProgress = () => {}, alive = () => true, tiles = 1) {
  const iw = img.naturalWidth, ih = img.naturalHeight, k = size / Math.max(iw, ih);
  const w = Math.max(PATCH, Math.round(iw * k / PATCH) * PATCH), h = Math.max(PATCH, Math.round(ih * k / PATCH) * PATCH);
  const look = (sx, sy, sw, sh, say) => {
    canvas.width = w; canvas.height = h;
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(img, sx, sy, sw, sh, 0, 0, w, h);
    return run({ model: MODEL, rgba: ctx.getImageData(0, 0, w, h).data, w, h }, say, alive);
  };
  const n = Math.max(1, Math.min(4, Math.round(tiles))), runs = 1 + (n > 1 ? n * n : 0);
  let ms = 0, made = 0;
  const say = (stage, v) => onProgress(stage, v, made, runs);
  const res = await look(0, 0, iw, ih, say);
  ms += res.ms; made++;
  let raw = res.depth, fw = res.w, fh = res.h;
  if (n > 1) {
    // the fused map is as large as the tiles laid side by side with their overlap
    const sx = Math.round(w * (1 - OVERLAP)), sy = Math.round(h * (1 - OVERLAP));
    fw = w + (n - 1) * sx; fh = h + (n - 1) * sy;
    const base = enlarge(res.depth, res.w, res.h, fw, fh);
    const num = new Float32Array(fw * fh), den = new Float32Array(fw * fh);
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      const X0 = i * sx, Y0 = j * sy;
      say('tile', 0);
      const t = await look(X0 / fw * iw, Y0 / fh * ih, w / fw * iw, h / fh * ih, say);
      ms += t.ms; made++;
      fuse(t.depth, base, num, den, w, h, fw, X0, Y0, i > 0, i < n - 1, j > 0, j < n - 1, sx, sy);
    }
    raw = new Float32Array(fw * fh);
    for (let p = 0; p < fw * fh; p++) raw[p] = den[p] > 0 ? num[p] / den[p] : base[p];
  }
  const ko = Math.min(1, OUT_LONG / Math.max(iw, ih));
  const W = Math.max(2, Math.round(iw * ko)), H = Math.max(2, Math.round(ih * ko));
  const t = normalise(raw);
  const blob = await writeMap(resample(t, fw, fh, W, H), W, H);
  return { blob, W, H, modelW: fw, modelH: fh, ms, threads: res.threads, tiles: n,
    field: { t, w: fw, h: fh } };
}

// One tile into the fused map. The model's numbers are right only up to a
// scale and an offset, and a tile seen on its own gets the broad lie of the
// scene wrong, so: the tile is fitted to the whole picture's estimate over its
// area (scale and offset, least squares), and then only what the two disagree
// on at a fine scale is kept from the tile; the broad shape stays the whole
// picture's. A tile that does not fit (little in it to go by) counts for less.
// Tiles blend into each other across their overlap.
const OVERLAP = 0.3;
function fuse(D, base, num, den, w, h, fw, X0, Y0, left, right, up, down, sx, sy) {
  const n = w * h, B = new Float32Array(n);
  let sd = 0, sb = 0, sdd = 0, sdb = 0, sbb = 0;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const p = y * w + x, b = base[(Y0 + y) * fw + X0 + x], d = D[p];
    B[p] = b; sd += d; sb += b; sdd += d * d; sdb += d * b; sbb += b * b;
  }
  const vd = n * sdd - sd * sd, vb = n * sbb - sb * sb, cv = n * sdb - sd * sb;
  if (!(vd > 1e-12) || !(vb > 1e-12)) return;
  const a = cv / vd, c = (sb - a * sd) / n, r2 = cv * cv / (vd * vb);
  const trust = a > 0 ? Math.min(1, Math.max(0, (r2 - 0.2) / 0.4)) : 0;
  if (trust <= 0) return;
  const E = new Float32Array(n);
  for (let p = 0; p < n; p++) E[p] = a * D[p] + c - B[p];
  const broad = boxBlur(boxBlur(E, w, h, Math.round(w / 6)), w, h, Math.round(w / 6));
  const mx = w - sx, my = h - sy; // the overlap with the next tile
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const p = y * w + x, q = (Y0 + y) * fw + X0 + x;
    let wt = 1;
    if (left) wt = Math.min(wt, (x + 0.5) / mx);
    if (right) wt = Math.min(wt, (w - x - 0.5) / mx);
    if (up) wt = Math.min(wt, (y + 0.5) / my);
    if (down) wt = Math.min(wt, (h - y - 0.5) / my);
    wt = Math.max(1e-3, wt) * (0.05 + 0.95 * trust);
    num[q] += wt * (B[p] + trust * (E[p] - broad[p])); den[q] += wt;
  }
}

function boxBlur(src, w, h, r) {
  const tmp = new Float32Array(w * h), out = new Float32Array(w * h), n = 2 * r + 1;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    let s = 0;
    for (let i = -r; i <= r; i++) s += src[row + Math.min(w - 1, Math.max(0, i))];
    for (let x = 0; x < w; x++) { tmp[row + x] = s / n; s += src[row + Math.min(w - 1, x + r + 1)] - src[row + Math.max(0, x - r)]; }
  }
  for (let x = 0; x < w; x++) {
    let s = 0;
    for (let i = -r; i <= r; i++) s += tmp[Math.min(h - 1, Math.max(0, i)) * w + x];
    for (let y = 0; y < h; y++) { out[y * w + x] = s / n; s += tmp[Math.min(h - 1, y + r + 1) * w + x] - tmp[Math.max(0, y - r) * w + x]; }
  }
  return out;
}

// Plain bilinear enlargement, for the whole picture's estimate under the tiles.
function enlarge(t, w, h, W, H) {
  const out = new Float32Array(W * H);
  for (let Y = 0; Y < H; Y++) {
    const fy = Math.min(h - 1, Math.max(0, (Y + 0.5) * h / H - 0.5)), y0 = Math.floor(fy), y1 = Math.min(h - 1, y0 + 1), ty = fy - y0;
    for (let X = 0; X < W; X++) {
      const fx = Math.min(w - 1, Math.max(0, (X + 0.5) * w / W - 0.5)), x0 = Math.floor(fx), x1 = Math.min(w - 1, x0 + 1), tx = fx - x0;
      out[Y * W + X] = (t[y0 * w + x0] * (1 - tx) + t[y0 * w + x1] * tx) * (1 - ty) + (t[y1 * w + x0] * (1 - tx) + t[y1 * w + x1] * tx) * ty;
    }
  }
  return out;
}

// Stretch the model's output to 0 (farthest) … 1 (nearest).
function normalise(d) {
  // between robust extremes, so one stray pixel cannot squash the scene
  const sample = [];
  for (let i = 0; i < d.length; i += 7) sample.push(d[i]);
  sample.sort((a, b) => a - b);
  const lo = sample[Math.floor(sample.length * 0.002)], hi = sample[Math.floor(sample.length * 0.998)];
  const span = hi - lo > 1e-9 ? hi - lo : 1;
  const t = new Float32Array(d.length);
  for (let i = 0; i < d.length; i++) t[i] = Math.min(1, Math.max(0, (d[i] - lo) / span));
  return t;
}

// Enlarge the map to W×H. Smooth surfaces are interpolated; across a depth
// step the nearer or the farther side is kept whole, because a blend of the
// two would be a surface that is not there. A step is a jump of more than
// about 17% in depth between neighbouring model pixels, judged at the viewer's
// default range of 1 : 25.
const OFFSET = 1 / 24, STEP = Math.log(1.17);
export function resample(t, w, h, W, H) {
  const out = new Float32Array(W * H);
  for (let Y = 0; Y < H; Y++) {
    const fy = Math.min(h - 1, Math.max(0, (Y + 0.5) * h / H - 0.5)), y0 = Math.floor(fy), y1 = Math.min(h - 1, y0 + 1), ty = fy - y0;
    for (let X = 0; X < W; X++) {
      const fx = Math.min(w - 1, Math.max(0, (X + 0.5) * w / W - 0.5)), x0 = Math.floor(fx), x1 = Math.min(w - 1, x0 + 1), tx = fx - x0;
      const a = t[y0 * w + x0], b = t[y0 * w + x1], c = t[y1 * w + x0], d = t[y1 * w + x1];
      let v = (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty;
      const mn = Math.min(a, b, c, d), mx = Math.max(a, b, c, d);
      if (Math.log((mx + OFFSET) / (mn + OFFSET)) > STEP) {
        let best = a, bd = Math.abs(a - v);
        if (Math.abs(b - v) < bd) { best = b; bd = Math.abs(b - v); }
        if (Math.abs(c - v) < bd) { best = c; bd = Math.abs(c - v); }
        if (Math.abs(d - v) < bd) best = d;
        v = best;
      }
      out[Y * W + X] = v;
    }
  }
  return out;
}

// Write a W×H map as a gray PNG (white = near).
function writeMap(v, W, H) {
  const out = new ImageData(W, H), px = out.data;
  for (let p = 0, i = 0; p < W * H; p++, i += 4) {
    // The three channels differ by at most one step, which gives 766 levels
    // through the viewer's (r + g + b) / 765 instead of 256.
    const s = Math.round(v[p] * 765);
    px[i] = Math.floor(s / 3); px[i + 1] = Math.floor((s + 1) / 3); px[i + 2] = Math.floor((s + 2) / 3); px[i + 3] = 255;
  }
  canvas.width = W; canvas.height = H;
  ctx.putImageData(out, 0, 0);
  return new Promise((resolve, reject) => canvas.toBlob(b => (b ? resolve(b) : reject(new Error('could not write the depth map'))), 'image/png'));
}
