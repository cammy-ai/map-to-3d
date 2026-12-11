// Maps worked out from other maps, for scenes that came without them.
import { NORMAL_X } from './maps.js';

// ---- normals from depth ----
// A normal map for a scene that has none, taken from the built depth: the
// slope between a pixel's neighbours on the same surface, smoothed a little,
// never across a depth break. Written in the same colours as a Nano Banana 3
// normal map (x pointing left, y up, z towards the viewer), so the viewer
// reads it like one.
//
// It says nothing the depth did not already say, so it is used for shading
// and for looking at, and never to correct the depth it was made from.
export function normalsFromDepth(L, W, H, f, T) {
  const N = W * H;
  const X = new Float32Array(N), Y = new Float32Array(N), Z = new Float32Array(N);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const p = y * W + x, d = Math.exp(L[p]);
    X[p] = (x + 0.5 - W / 2) / f * d; Y[p] = -(y + 0.5 - H / 2) / f * d; Z[p] = -d;
  }
  // "same surface" below: |L[q] − L[p]| ≤ T, which is false for a missing pixel
  let n = new Float32Array(N * 3), m = new Float32Array(N * 3);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const p = y * W + x, i = p * 3;
    if (L[p] !== L[p]) { n[i + 2] = 1; continue; }
    const c = L[p];
    const l = x > 0 && Math.abs(L[p - 1] - c) <= T ? p - 1 : p, r = x < W - 1 && Math.abs(L[p + 1] - c) <= T ? p + 1 : p;
    const u = y > 0 && Math.abs(L[p - W] - c) <= T ? p - W : p, d = y < H - 1 && Math.abs(L[p + W] - c) <= T ? p + W : p;
    let nx = 0, ny = 0, nz = 0;
    if (l !== r && u !== d) {
      const ax = X[d] - X[u], ay = Y[d] - Y[u], az = Z[d] - Z[u];   // down the picture
      const bx = X[r] - X[l], by = Y[r] - Y[l], bz = Z[r] - Z[l];   // across it
      nx = ay * bz - az * by; ny = az * bx - ax * bz; nz = ax * by - ay * bx;
    }
    let len = Math.hypot(nx, ny, nz);
    if (!(len > 0)) { nx = -X[p]; ny = -Y[p]; nz = -Z[p]; len = Math.hypot(nx, ny, nz) || 1; } // a lone pixel faces the camera
    n[i] = nx / len; n[i + 1] = ny / len; n[i + 2] = nz / len;
  }
  for (let k = 0; k < 2; k++) {
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const p = y * W + x, i = p * 3;
      if (L[p] !== L[p]) { m[i] = 0; m[i + 1] = 0; m[i + 2] = 1; continue; }
      const c = L[p];
      let sx = n[i], sy = n[i + 1], sz = n[i + 2];
      const y0 = y > 0 ? -1 : 0, y1 = y < H - 1 ? 1 : 0, x0 = x > 0 ? -1 : 0, x1 = x < W - 1 ? 1 : 0;
      for (let dy = y0; dy <= y1; dy++) for (let dx = x0; dx <= x1; dx++) {
        const q = p + dy * W + dx;
        if (q === p || !(Math.abs(L[q] - c) <= T)) continue;
        const j = q * 3; sx += n[j]; sy += n[j + 1]; sz += n[j + 2];
      }
      const len = Math.hypot(sx, sy, sz) || 1;
      m[i] = sx / len; m[i + 1] = sy / len; m[i + 2] = sz / len;
    }
    [n, m] = [m, n];
  }
  const out = new Uint8ClampedArray(N * 4);
  for (let p = 0, i = 0, j = 0; p < N; p++, i += 3, j += 4) {
    out[j] = Math.round((NORMAL_X * n[i] + 1) * 127.5);
    out[j + 1] = Math.round((n[i + 1] + 1) * 127.5);
    out[j + 2] = Math.round((n[i + 2] + 1) * 127.5);
    out[j + 3] = 255;
  }
  return out;
}

// ---- an estimated background depth, matched to the scene ----
// The depth model gives each picture its own relative inverse depth (larger =
// nearer), right up to a scale and an offset. Three steps put the emptied
// background's estimate `vb` on the scene's scale:
//
// 1. Like with like. `vs` is the same model's estimate for the scene picture.
//    Where the two pictures show the same thing the two estimates should be
//    the same number, which gives the scale and offset between them. Comparing
//    the model with itself matters: against a depth map made some other way
//    (a Nano Banana 3 map, say) the model disagrees by more than the viewer's
//    "is something in front here?" margin over wide areas, and all of that
//    would be taken for removed objects. With no `vs`, the scene's own inverse
//    depth stands in for it.
// 2. The scene's depth map says how the model's numbers turn into distance:
//    1/depth = a · vs + c.
// 3. What is left is a slow drift between the two estimates (the model saw two
//    slightly different pictures). It is measured around each spot on pixels
//    that look unchanged and taken out.
//
// The result is the scene's own log depth `L`, pushed back by however much
// farther the model sees the background than the scene. `skip` marks scene
// pixels whose depth is not a measurement (sky). Returns null when the two
// pictures could not be matched.
const MARGIN = 0.10; // the viewer's margin: background this much farther (log depth) = something was in front
export function alignBackground(vs, vb, L, skip, col, colB, W, H) {
  const N = W * H;
  const known = new Uint8Array(N), same = new Uint8Array(N);
  let lMax = -Infinity;
  for (let p = 0, i = 0; p < N; p++, i += 4) {
    if (L[p] !== L[p]) continue;
    if (L[p] > lMax) lMax = L[p];
    if (skip && skip[p]) continue;
    known[p] = 1;
    if (!(col && colB) || Math.abs(col[i] - colB[i]) + Math.abs(col[i + 1] - colB[i + 1]) + Math.abs(col[i + 2] - colB[i + 2]) <= 45) same[p] = 1;
  }
  const inv = new Float32Array(N);
  for (let p = 0; p < N; p++) inv[p] = Math.exp(-L[p]);

  // 2: scene depth from the model's scene estimate
  let a = 1, c = 0;
  if (vs) {
    const f = fitLine(vs, inv, known, N, p => 1 / (inv[p] * inv[p]), false);
    if (!f || !(f.a > 0)) return null;
    a = f.a; c = f.c;
  } else vs = inv;

  // 1: background estimate on the scene estimate's scale. A removed object
  // only ever makes the scene nearer than the background, so pixels far out
  // on that side are dropped from the fit.
  const g = fitLine(vb, vs, same, N, null, true);
  if (!g || !(g.a > 0)) return null;

  // how much farther the background is than the scene, in log depth
  const floor = Math.exp(-lMax) / 3; // nothing is taken to be over three times as far as the farthest thing in the scene
  const far = new Float32Array(N);
  for (let p = 0; p < N; p++) {
    const s = Math.max(floor, a * vs[p] + c), b = Math.max(floor, a * (g.a * vb[p] + g.c) + c);
    far[p] = Math.log(s / b);
  }
  // 3: the drift, from unchanged-looking pixels that do not stand out in front
  const r = Math.max(8, Math.round(W / 24));
  const num = new Float32Array(N), den = new Float32Array(N);
  let drift = null;
  for (let pass = 0; pass < 2; pass++) {
    for (let p = 0; p < N; p++) {
      const ok = same[p] && far[p] - (drift ? drift[p] : 0) < MARGIN;
      num[p] = ok ? far[p] : 0; den[p] = ok ? 1 : 0;
    }
    const sn = boxBlur(boxBlur(num, W, H, r), W, H, r), sd = boxBlur(boxBlur(den, W, H, r), W, H, r);
    for (let p = 0; p < N; p++) sn[p] = sd[p] > 1e-4 ? sn[p] / sd[p] : 0;
    drift = sn;
  }
  const Lb = new Float32Array(N);
  for (let p = 0; p < N; p++) Lb[p] = L[p] === L[p] ? L[p] + far[p] - drift[p] : -Math.log(Math.max(floor, a * (g.a * vb[p] + g.c) + c));
  return { Lb, used: g.used / N };
}

// Weighted least squares y = a·x + c over the pixels in `mask`, refitted twice
// without the worst ones. `oneSided` also drops pixels where y is far above
// the line (the scene much nearer than the background).
function fitLine(x, y, mask, N, weight, oneSided) {
  let a = 0, c = 0, used = 0, cut = Infinity;
  for (let pass = 0; pass < 3; pass++) {
    let sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0, m = 0;
    for (let p = 0; p < N; p++) {
      if (!mask[p]) continue;
      const w = weight ? weight(p) : 1;
      if (pass) { const e = (y[p] - a * x[p] - c) * Math.sqrt(w); if (Math.abs(e) > cut || (oneSided && e > cut * 0.5)) continue; }
      sw += w; sx += w * x[p]; sy += w * y[p]; sxx += w * x[p] * x[p]; sxy += w * x[p] * y[p]; m++;
    }
    const den = sw * sxx - sx * sx;
    if (m < 200 || !(Math.abs(den) > 1e-12)) return null;
    a = (sw * sxy - sx * sy) / den; c = (sy - a * sx) / sw; used = m;
    let e2 = 0, k = 0;
    for (let p = 0; p < N; p += 3) {
      if (!mask[p]) continue;
      const e = y[p] - a * x[p] - c;
      e2 += e * e * (weight ? weight(p) : 1); k++;
    }
    cut = 2.5 * Math.sqrt(e2 / Math.max(1, k));
  }
  return { a, c, used };
}

// Mean over a (2r+1)² window, clipped at the picture's edges.
function boxBlur(src, W, H, r) {
  const tmp = new Float32Array(W * H), out = new Float32Array(W * H);
  for (let y = 0; y < H; y++) {
    let sum = 0, n = 0;
    const row = y * W;
    for (let x = 0; x < Math.min(W, r + 1); x++) { sum += src[row + x]; n++; }
    for (let x = 0; x < W; x++) {
      tmp[row + x] = sum / n;
      if (x + r + 1 < W) { sum += src[row + x + r + 1]; n++; }
      if (x - r >= 0) { sum -= src[row + x - r]; n--; }
    }
  }
  for (let x = 0; x < W; x++) {
    let sum = 0, n = 0;
    for (let y = 0; y < Math.min(H, r + 1); y++) { sum += tmp[y * W + x]; n++; }
    for (let y = 0; y < H; y++) {
      out[y * W + x] = sum / n;
      if (y + r + 1 < H) { sum += tmp[(y + r + 1) * W + x]; n++; }
      if (y - r >= 0) { sum -= tmp[(y - r) * W + x]; n--; }
    }
  }
  return out;
}

// ---- objects, from depth alone ----
// A rough answer to "what stands in front here?" for a scene with no segment
// map. The background surface is taken to be what is left of the depth after
// everything narrower than a window has been pushed back to its surroundings
// (a morphological opening of 1/depth; it leaves flat floors and walls exactly
// as they are, because 1/depth of a plane is a straight ramp across the
// picture). A pixel well in front of that surface belongs to an object.
// It knows nothing about what things are: a pillar is an object, a wide near
// wall is not, and something leaning on the wall behind it is missed.
// A patch that runs off the edge of the picture is left alone: that is mostly
// structure (eaves, door frames, the near end of a wall), and nothing in the
// picture says what is behind the part that is out of frame.
const REACH = 0.12;      // half the widest object, as a share of the picture's long side
const IN_FRONT = 0.10;   // somewhere, an object is at least this much nearer (log depth) than what is behind it
const ATTACHED = 0.04;   // and it reaches as far as it stays this much nearer (down to where it meets the floor)
const SMALLEST = 0.0005; // patches under this share of the picture are dropped
const LARGEST = 0.15;    // and so are patches over this share: that is a part of the room, not a thing in it
// Those rules decide what is cut out and filled in behind, where a wrong guess
// shows. The segment map is only looked at, so it is more generous: it also
// takes patches that run off the picture's edge and larger ones (up to
// PART_LARGEST), keeps smaller ones (down to PART_SMALLEST), and splits a
// patch wherever the depth breaks (more than T), so that one thing standing in
// front of another gets its own colour. `parts` / `partCount` hold that map.
// `loose` / `looseCount` is the cut for a background that is painted in by a
// model and not smeared in: the same patches, and those that run off the
// picture's edge as well (a pole standing on the bottom edge), since the model
// paints something behind them either way. `loose` holds each patch's number
// (from 1) and `looseSizes` its size in pixels.
const PART_SMALLEST = 0.0002, PART_LARGEST = 0.4;
export function findObjects(L, W, H, T = 0.08) {
  const N = W * H;
  // 1/depth on a coarse grid (missing pixels and sky count as infinitely far)
  const k = Math.min(1, 256 / Math.max(W, H)), w = Math.max(2, Math.round(W * k)), h = Math.max(2, Math.round(H * k));
  const low = new Float32Array(w * h), cnt = new Float32Array(w * h);
  for (let y = 0; y < H; y++) {
    const yy = Math.min(h - 1, Math.floor(y * h / H)) * w;
    for (let x = 0; x < W; x++) {
      const p = y * W + x, q = yy + Math.min(w - 1, Math.floor(x * w / W));
      if (L[p] === L[p]) low[q] += Math.exp(-L[p]);
      cnt[q]++;
    }
  }
  for (let q = 0; q < w * h; q++) low[q] /= Math.max(1, cnt[q]);
  const open = opening(low, w, h, Math.max(2, Math.round(Math.max(w, h) * REACH)));
  // compare at full size, so thin things keep their outline
  const mask = new Uint8Array(N);
  for (let y = 0; y < H; y++) {
    const fy = Math.min(h - 1, Math.max(0, (y + 0.5) * h / H - 0.5)), y0 = Math.floor(fy), y1 = Math.min(h - 1, y0 + 1), ty = fy - y0;
    for (let x = 0; x < W; x++) {
      const p = y * W + x;
      if (L[p] !== L[p]) continue;
      const fx = Math.min(w - 1, Math.max(0, (x + 0.5) * w / W - 0.5)), x0 = Math.floor(fx), x1 = Math.min(w - 1, x0 + 1), tx = fx - x0;
      const o = (open[y0 * w + x0] * (1 - tx) + open[y0 * w + x1] * tx) * (1 - ty) + (open[y1 * w + x0] * (1 - tx) + open[y1 * w + x1] * tx) * ty;
      const d = -L[p] - Math.log(Math.max(o, 1e-9));
      if (d > ATTACHED) mask[p] = d > IN_FRONT ? 2 : 1;
    }
  }
  // connected patches; small ones are noise
  const label = new Int32Array(N), stack = new Int32Array(N), parts = new Int32Array(N), loose = new Int32Array(N), looseSizes = [0];
  const least = Math.max(12, Math.round(N * SMALLEST)), most = N * LARGEST;
  const rim = Math.max(1, Math.round(Math.max(W, H) * 0.01)); // this close to the edge counts as running off it
  let count = 0, looseCount = 0;
  for (let s = 0; s < N; s++) {
    if (!mask[s] || label[s]) continue;
    let top = 0, size = 0, framed = true, sure = false;
    const id = count + 1;
    stack[top++] = s; label[s] = id;
    while (top) {
      const p = stack[--top], x = p % W;
      stack[N - 1 - size++] = p; // members are kept at the far end of the same array
      if (mask[p] === 2) sure = true;
      if (x < rim || x >= W - rim || p < rim * W || p >= N - rim * W) framed = false;
      if (x > 0 && mask[p - 1] && !label[p - 1]) { label[p - 1] = id; stack[top++] = p - 1; }
      if (x < W - 1 && mask[p + 1] && !label[p + 1]) { label[p + 1] = id; stack[top++] = p + 1; }
      if (p >= W && mask[p - W] && !label[p - W]) { label[p - W] = id; stack[top++] = p - W; }
      if (p < N - W && mask[p + W] && !label[p + W]) { label[p + W] = id; stack[top++] = p + W; }
    }
    // -1 in `parts`: belongs to a patch the segment map takes, not yet split
    if (sure && size >= least && size <= N * PART_LARGEST) for (let j = 0; j < size; j++) parts[stack[N - 1 - j]] = -1;
    if (sure && size >= least && size <= most) { looseCount++; looseSizes.push(size); for (let j = 0; j < size; j++) loose[stack[N - 1 - j]] = looseCount; }
    if (sure && framed && size >= least && size <= most) { count++; continue; }
    for (let j = 0; j < size; j++) { const p = stack[N - 1 - j]; mask[p] = 0; label[p] = -1; }
  }
  for (let p = 0; p < N; p++) { if (label[p] < 0) label[p] = 0; if (mask[p]) mask[p] = 1; }
  // split at depth breaks; scraps go back to the background
  const small = Math.max(8, Math.round(N * PART_SMALLEST));
  let partCount = 0;
  for (let s = 0; s < N; s++) {
    if (parts[s] !== -1) continue;
    let top = 0, size = 0;
    const id = partCount + 1;
    stack[top++] = s; parts[s] = id;
    while (top) {
      const p = stack[--top], x = p % W, l = L[p];
      stack[N - 1 - size++] = p;
      if (x > 0 && parts[p - 1] === -1 && Math.abs(L[p - 1] - l) <= T) { parts[p - 1] = id; stack[top++] = p - 1; }
      if (x < W - 1 && parts[p + 1] === -1 && Math.abs(L[p + 1] - l) <= T) { parts[p + 1] = id; stack[top++] = p + 1; }
      if (p >= W && parts[p - W] === -1 && Math.abs(L[p - W] - l) <= T) { parts[p - W] = id; stack[top++] = p - W; }
      if (p < N - W && parts[p + W] === -1 && Math.abs(L[p + W] - l) <= T) { parts[p + W] = id; stack[top++] = p + W; }
    }
    if (size >= small) { partCount++; continue; }
    for (let j = 0; j < size; j++) parts[stack[N - 1 - j]] = -2;
  }
  for (let p = 0; p < N; p++) if (parts[p] < 0) parts[p] = 0;
  return { mask, label, count, parts, partCount, loose, looseCount, looseSizes };
}

// A subject that was cut out of the picture by its outline (`cut`), added to
// the parts: split wherever its depth breaks, so an arm held out in front of
// the body gets its own colour. Scraps join the subject's largest part.
export function partsOfSubject(parts, partCount, cut, L, W, H, T) {
  const N = W * H, label = parts ? Int32Array.from(parts) : new Int32Array(N), stack = new Int32Array(N);
  for (let p = 0; p < N; p++) if (cut[p]) label[p] = -1;
  const small = Math.max(8, Math.round(N * PART_SMALLEST));
  let count = partCount, biggest = 0, most = 0, scraps = false;
  for (let s = 0; s < N; s++) {
    if (label[s] !== -1) continue;
    let top = 0, size = 0;
    const id = count + 1;
    stack[top++] = s; label[s] = id;
    const step = (p, n) => {
      if (label[n] === -1 && (Math.abs(L[n] - L[p]) <= T || L[n] !== L[n] || L[p] !== L[p])) { label[n] = id; stack[top++] = n; }
    };
    while (top) {
      const p = stack[--top], x = p % W;
      stack[N - 1 - size++] = p;
      if (x > 0) step(p, p - 1);
      if (x < W - 1) step(p, p + 1);
      if (p >= W) step(p, p - W);
      if (p < N - W) step(p, p + W);
    }
    if (size >= small) { count++; if (size > most) { most = size; biggest = id; } continue; }
    for (let j = 0; j < size; j++) label[stack[N - 1 - j]] = -2;
    scraps = true;
  }
  if (scraps) for (let p = 0; p < N; p++) if (label[p] === -2) label[p] = biggest;
  return { label, count };
}

// A depth map estimated by a model is soft where one thing ends and the next
// begins: the step from a pole to the wall behind it is spread over several
// pixels. Built into a surface, that slope is a skin stretched between the
// two, and when the view turns the pole trails off into the wall. The picture
// knows where the pole ends. So a pixel on such a slope takes the depth of the
// level pixel near it that it most looks like: the slope becomes a step, on
// the picture's own edge. Level ground and gentle slopes are left alone (there
// is no step near them), and so is a slope with nothing level within reach.
export function sharpenEdges(L, col, W, H, T, passes = 2) {
  const N = W * H, r = Math.max(3, Math.round(Math.max(W, H) / 200));
  const slide = (src, max) => { // min or max over a (2r+1)² window, NaN skipped
    const pass = (a, n, stride, lines, lineStride) => {
      const out = new Float32Array(N);
      for (let l = 0; l < lines; l++) for (let i = 0; i < n; i++) {
        let v = max ? -Infinity : Infinity;
        for (let j = Math.max(0, i - r); j <= Math.min(n - 1, i + r); j++) {
          const t = a[l * lineStride + j * stride];
          if (t === t && (max ? t > v : t < v)) v = t;
        }
        out[l * lineStride + i * stride] = v;
      }
      return out;
    };
    return pass(pass(src, W, 1, H, W), H, W, W, 1);
  };
  let cur = L, moved = 0;
  for (let k = 0; k < passes; k++) {
    const steep = new Float32Array(N);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const p = y * W + x, a = cur[p];
      let s = 0;
      if (x > 0) s = Math.max(s, Math.abs(cur[p - 1] - a) || 0);
      if (x < W - 1) s = Math.max(s, Math.abs(cur[p + 1] - a) || 0);
      if (y > 0) s = Math.max(s, Math.abs(cur[p - W] - a) || 0);
      if (y < H - 1) s = Math.max(s, Math.abs(cur[p + W] - a) || 0);
      steep[p] = s;
    }
    const lo = slide(cur, false), hi = slide(cur, true), out = Float32Array.from(cur), level = T * 0.2;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const p = y * W + x;
      if (!(hi[p] - lo[p] > T) || !(steep[p] >= level)) continue;
      const i = p * 4, cr = col[i], cg = col[i + 1], cb = col[i + 2];
      let best = Infinity, v = cur[p];
      for (let yy = Math.max(0, y - r); yy <= Math.min(H - 1, y + r); yy++) for (let xx = Math.max(0, x - r); xx <= Math.min(W - 1, x + r); xx++) {
        const q = yy * W + xx;
        if (!(steep[q] < level) || cur[q] !== cur[q]) continue;
        const j = q * 4, cost = Math.abs(col[j] - cr) + Math.abs(col[j + 1] - cg) + Math.abs(col[j + 2] - cb) + 3 * (Math.abs(xx - x) + Math.abs(yy - y));
        if (cost < best) { best = cost; v = cur[q]; }
      }
      if (best < Infinity && v !== cur[p]) { out[p] = v; moved++; }
    }
    cur = out;
  }
  return { L: cur, moved };
}

// A thin thing that was cut out (a pole, a lamp post, a ladder) is where the
// depth model is least sure: along its length the depth wanders towards
// whatever is behind it, and the piece comes out bent. Such a piece is taken
// to be flat: a plane is fitted to it (least squares, re-weighted so that what
// lies off the plane counts for little) and the piece is laid on the plane,
// like a card cut out of the picture. Pieces are the cut split at depth
// breaks; only thin ones are touched, and of those only what lies within two
// breaks' worth of the plane (the rest is something else that got joined on).
export function straightenThin(L, cut, W, H, T) {
  const N = W * H, out = Float32Array.from(L), seen = new Uint8Array(N), stack = new Int32Array(N), mem = new Int32Array(N);
  const thin = Math.max(W, H) * 0.07, s = T * 0.5;
  let moved = 0, pieces = 0;
  for (let s0 = 0; s0 < N; s0++) {
    if (!cut[s0] || seen[s0] || L[s0] !== L[s0]) continue;
    let top = 0, size = 0, x0 = W, x1 = 0, y0 = H, y1 = 0;
    stack[top++] = s0; seen[s0] = 1;
    while (top) {
      const p = stack[--top], x = p % W, y = (p / W) | 0, l = L[p];
      mem[size++] = p;
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
      if (x > 0 && cut[p - 1] && !seen[p - 1] && Math.abs(L[p - 1] - l) <= T) { seen[p - 1] = 1; stack[top++] = p - 1; }
      if (x < W - 1 && cut[p + 1] && !seen[p + 1] && Math.abs(L[p + 1] - l) <= T) { seen[p + 1] = 1; stack[top++] = p + 1; }
      if (y > 0 && cut[p - W] && !seen[p - W] && Math.abs(L[p - W] - l) <= T) { seen[p - W] = 1; stack[top++] = p - W; }
      if (y < H - 1 && cut[p + W] && !seen[p + W] && Math.abs(L[p + W] - l) <= T) { seen[p + W] = 1; stack[top++] = p + W; }
    }
    const long = Math.max(x1 - x0 + 1, y1 - y0 + 1);
    if (size < 150 || long < 40 || size / long > thin) continue;
    // a plane in (x, y) through the nearest of it: least squares, re-weighted so that what lies behind counts for little
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, stride = Math.max(1, Math.floor(size / 4000));
    let a = 0, b = 0, c = 0;
    for (let k = 0; k < 6; k++) {
      let sw = 0, su = 0, sv = 0, suu = 0, suv = 0, svv = 0, sl = 0, sul = 0, svl = 0;
      for (let j = 0; j < size; j += stride) {
        const p = mem[j], u = (p % W - cx) / long, v = (((p / W) | 0) - cy) / long, l = L[p];
        const r = k ? l - (a + b * u + c * v) : 0, w = 1 / (1 + (r / s) * (r / s) * 4);
        sw += w; su += w * u; sv += w * v; suu += w * u * u; suv += w * u * v; svv += w * v * v; sl += w * l; sul += w * u * l; svl += w * v * l;
      }
      const ridge = 1e-3 * sw;
      const m = [[sw, su, sv], [su, suu + ridge, suv], [sv, suv, svv + ridge]], y = [sl, sul, svl];
      const det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
      if (!(Math.abs(det) > 1e-12)) break;
      a = (y[0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (y[1] * m[2][2] - m[1][2] * y[2]) + m[0][2] * (y[1] * m[2][1] - m[1][1] * y[2])) / det;
      b = (m[0][0] * (y[1] * m[2][2] - m[1][2] * y[2]) - y[0] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * y[2] - y[1] * m[2][0])) / det;
      c = (m[0][0] * (m[1][1] * y[2] - y[1] * m[2][1]) - m[0][1] * (m[1][0] * y[2] - y[1] * m[2][0]) + y[0] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])) / det;
    }
    pieces++;
    for (let j = 0; j < size; j++) {
      const p = mem[j], fit = a + b * ((p % W - cx) / long) + c * ((((p / W) | 0) - cy) / long);
      if (Math.abs(L[p] - fit) <= 4 * s) { out[p] = fit; moved++; }
    }
  }
  return { L: out, moved, pieces };
}

// What a person holds, when the outline found in the picture left it out: a
// thin blade, a staff. The depth knows those as part of something standing in
// front (`parts`). The cut spreads into such pixels as long as the depth runs
// on without a break, stays within the range of depths the person's own body
// covers, and is not too far along from the person. The range is taken from
// the middle of the body's depths, because the outline's soft edge (hair, a
// fringe) reads the depth of what is behind it, and a spread that set out from
// there ran off along the horizon. If the spread still takes in more than a
// third again of the person, the cut is left as it was.
export function withHeld(cut, parts, L, W, H, T) {
  const N = W * H, out = Uint8Array.from(cut), queue = new Int32Array(N), steps = new Int32Array(N);
  const body = [];
  let head = 0, tail = 0;
  for (let p = 0; p < N; p++) if (cut[p]) { queue[tail++] = p; if (p % 3 === 0) body.push(L[p]); }
  if (!tail) return { mask: out, added: 0 };
  body.sort((a, b) => a - b);
  const lo = body[Math.floor(body.length * 0.1)] - 3 * T, hi = body[Math.floor(body.length * 0.75)] + 3 * T;
  const most = tail / 3, first = tail, far = Math.round(Math.max(W, H) * 0.25);
  const step = (p, n) => {
    if (out[n] || !parts[n] || steps[p] >= far || !(Math.abs(L[n] - L[p]) <= T) || !(L[n] >= lo && L[n] <= hi)) return;
    out[n] = 1; steps[n] = steps[p] + 1; queue[tail++] = n;
  };
  while (head < tail && tail - first <= most) {
    const p = queue[head++], x = p % W;
    if (x > 0) step(p, p - 1);
    if (x < W - 1) step(p, p + 1);
    if (p >= W) step(p, p - W);
    if (p < N - W) step(p, p + W);
  }
  return tail - first > most ? { mask: Uint8Array.from(cut), added: 0 } : { mask: out, added: (tail - first) / N };
}

// The background layer for a subject that was cut out by its outline, and a
// background painted in behind it. `cut.raw` is the subject, `cut.mask` the
// wider area in which the painted background's depth (`Lb`, already on the
// scene's scale) is used instead of the scene's. Returns what fitBackground
// returns.
//   - Where the two depths differ just outside that area, the difference is
//     carried inwards, so the layer joins the scene without a step.
//   - A background that was painted in is a guess, and the depth estimated
//     from it is lumpy: every lump would tear when the view turns. Its broad
//     shape is kept and the rest smoothed away.
export function cutBackground(L, Lb, cut, W, H) {
  const N = W * H, { raw, mask } = cut;
  const known = new Float32Array(N), ch = [new Float32Array(N)];
  let inside = 0;
  for (let p = 0; p < N; p++) {
    if (mask[p]) { inside++; continue; }
    if (L[p] === L[p] && Lb[p] === Lb[p]) { known[p] = 1; ch[0][p] = L[p] - Lb[p]; }
  }
  fillHoles(ch, known, W, H);
  const Lbg = new Float32Array(N), wt = new Float32Array(N), val = new Float32Array(N);
  for (let p = 0; p < N; p++) {
    Lbg[p] = mask[p] ? Lb[p] + ch[0][p] : L[p];
    if (Lbg[p] === Lbg[p]) { wt[p] = 1; val[p] = Lbg[p]; }
  }
  const r = Math.max(2, Math.round(Math.max(W, H) / 40));
  const sv = boxBlur(boxBlur(val, W, H, r), W, H, r), sw = boxBlur(boxBlur(wt, W, H, r), W, H, r);
  for (let p = 0; p < N; p++) {
    if (!mask[p]) continue;
    if (sw[p] > 1e-4) Lbg[p] = sv[p] / sw[p];
    if (raw[p] && L[p] === L[p] && !(Lbg[p] >= L[p] + 0.05)) Lbg[p] = L[p] + 0.05; // stay behind the subject
  }
  return { Lbg, raw, mask, covered: inside / N };
}

// A subject cut out by its outline has pixels the depth model put on the
// background, or part of the way there: thin things (fingers, strands of hair),
// glass, and whatever the two outlines disagree on. In the foreground layer
// they would trail off behind the subject when the view turns. A pixel is
// taken to lie on the subject's own surface when it is nearer to the nearest
// part of the subject around it than to the background behind it (`Lb`, the
// emptied background's depth on the scene's scale); the others take their
// depth from those, carried across.
export function settleSubject(L, Lb, cut, W, H) {
  const N = W * H;
  // the nearest the subject comes within about a sixteenth of the picture, on a coarse grid
  const q = 4, w = Math.ceil(W / q), h = Math.ceil(H / q), r = Math.max(2, Math.round(Math.max(w, h) / 16));
  let near = new Float32Array(w * h).fill(Infinity);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const p = y * W + x, c = (y >> 2) * w + (x >> 2);
    if (cut[p] && L[p] < near[c]) near[c] = L[p];
  }
  for (let pass = 0; pass < 2; pass++) {
    const out = new Float32Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let v = Infinity;
      if (pass) for (let j = Math.max(0, y - r); j <= Math.min(h - 1, y + r); j++) { const t = near[j * w + x]; if (t < v) v = t; }
      else for (let i = Math.max(0, x - r); i <= Math.min(w - 1, x + r); i++) { const t = near[y * w + i]; if (t < v) v = t; }
      out[y * w + x] = v;
    }
    near = out;
  }
  const known = new Float32Array(N), ch = [new Float32Array(N)];
  let sure = 0, loose = 0;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const p = y * W + x;
    if (!cut[p]) continue;
    const back = L[p] - near[(y >> 2) * w + (x >> 2)]; // how far behind the nearest part around it
    if (back <= 0.1 || (back <= 0.5 * Math.max(0.5, Lb[p] - L[p] + back) && Lb[p] - L[p] >= MARGIN)) { known[p] = 1; ch[0][p] = L[p]; sure++; }
    else loose++;
  }
  if (!loose || sure < 50) return { L, moved: 0 };
  fillHoles(ch, known, W, H);
  const out = Float32Array.from(L);
  let moved = 0;
  for (let p = 0; p < N; p++) if (cut[p] && !known[p] && !(L[p] <= ch[0][p])) { out[p] = ch[0][p]; moved++; }
  return { L: out, moved };
}

// The depth model's outline of a subject and the cut's outline are a few
// pixels apart, and its edges are ramps, not steps: a rim of the cut-out
// subject slopes away towards the depth of what is behind it. Those rim pixels
// take the subject's own depth instead, carried outwards from its inside.
// Only pixels within `r` of the outline that lie clearly behind what is inside
// them are moved; parts thinner than the rim have no inside and are left.
export function settleRim(L, cut, W, H, r, T) {
  const N = W * H, ring = new Uint8Array(N), out = Float32Array.from(L);
  const around = (p, visit) => {
    const x = p % W;
    if (x > 0) visit(p - 1);
    if (x < W - 1) visit(p + 1);
    if (p >= W) visit(p - W);
    if (p < N - W) visit(p + W);
  };
  const rings = [[]];
  for (let p = 0; p < N; p++) {
    if (!cut[p]) continue;
    const x = p % W;
    if ((x > 0 && !cut[p - 1]) || (x < W - 1 && !cut[p + 1]) || (p >= W && !cut[p - W]) || (p < N - W && !cut[p + W])) { ring[p] = 1; rings[0].push(p); }
  }
  for (let d = 2; d <= r; d++) {
    const next = [];
    for (const p of rings[d - 2]) around(p, n => { if (cut[n] && !ring[n]) { ring[n] = d; next.push(n); } });
    rings.push(next);
  }
  // carry: the depth of the inside, handed outwards ring by ring
  const done = new Uint8Array(N), carry = Float32Array.from(L);
  for (let p = 0; p < N; p++) if (cut[p] && !ring[p] && L[p] === L[p]) done[p] = 1;
  let moved = 0;
  for (let d = rings.length; d >= 1; d--) {
    const set = [];
    for (const p of rings[d - 1]) {
      let v = Infinity;
      around(p, n => { if (done[n] && carry[n] < v) v = carry[n]; });
      if (v === Infinity) continue;
      carry[p] = v;
      if (!(out[p] - v <= T * 0.5)) { out[p] = v; moved++; }
      set.push(p);
    }
    for (const p of set) done[p] = 1;
  }
  return { L: out, moved };
}

// Opening: a minimum over a (2r+1)² window, then a maximum over the same
// window. Window centres run past the picture's edges, so that a floor
// running out of the bottom of the picture is not mistaken for a bump.
function opening(src, w, h, r) {
  const pw = w + 2 * r, ph = h + 2 * r;
  const pass = (a, max) => {
    const t = new Float32Array(pw * ph), out = new Float32Array(pw * ph);
    for (let y = 0; y < ph; y++) {
      const row = y * pw;
      for (let x = 0; x < pw; x++) {
        let v = a[row + x];
        for (let i = row + Math.max(0, x - r), e = row + Math.min(pw - 1, x + r); i <= e; i++) { const q = a[i]; if (max ? q > v : q < v) v = q; }
        t[row + x] = v;
      }
    }
    for (let x = 0; x < pw; x++) for (let y = 0; y < ph; y++) {
      let v = t[y * pw + x];
      for (let i = Math.max(0, y - r) * pw + x, e = Math.min(ph - 1, y + r) * pw + x; i <= e; i += pw) { const q = t[i]; if (max ? q > v : q < v) v = q; }
      out[y * pw + x] = v;
    }
    return out;
  };
  const pad = new Float32Array(pw * ph).fill(Infinity); // outside the picture: no say in the minimum
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) pad[(y + r) * pw + x + r] = src[y * w + x];
  const hi = pass(pass(pad, false), true);
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) out[y * w + x] = hi[(y + r) * pw + x + r];
  return out;
}

// The objects as a segment map: one strong colour each, on black.
export function paintObjects(objs, N) {
  const out = new Uint8ClampedArray(N * 4), pal = new Uint8Array((objs.count + 1) * 3);
  for (let i = 1; i <= objs.count; i++) {
    const hue = (i * 0.61803398875) % 1 * 6, c = 1 - Math.abs(hue % 2 - 1), s = Math.floor(hue);
    const rgb = [[1, c, 0], [c, 1, 0], [0, 1, c], [0, c, 1], [c, 0, 1], [1, 0, c]][s % 6];
    for (let j = 0; j < 3; j++) pal[i * 3 + j] = Math.round(255 * (0.12 + 0.88 * rgb[j]));
  }
  for (let p = 0, j = 0; p < N; p++, j += 4) {
    const i = objs.label[p] * 3;
    out[j] = pal[i]; out[j + 1] = pal[i + 1]; out[j + 2] = pal[i + 2]; out[j + 3] = 255;
  }
  return out;
}

// ---- a rough emptied background ----
// With no picture of the scene without its objects, one is made up: each
// object is cut out, a little wider than its outline, and the hole is filled
// with the colours and the depth around it, blended inwards, the farther
// surroundings counting for more (what is behind an object is farther away
// than what is beside or under it). The cut is wide because the outline in the
// depth and the outline in the picture are a few pixels apart, and a rim of the
// object's own colour left outside the hole would be smeared into it. It is a smear,
// not a painting of what is really there, but it puts something behind the
// objects where there would otherwise be a hole. Returns what fitBackground
// returns, plus the picture.
export function roughBackground(L, col, objs, W, H) {
  const N = W * H;
  const grown = (m, times) => {
    for (let k = 0; k < times; k++) {
      const next = Uint8Array.from(m);
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        const p = y * W + x;
        if (m[p]) continue;
        if ((x > 0 && m[p - 1]) || (x < W - 1 && m[p + 1]) || (y > 0 && m[p - W]) || (y < H - 1 && m[p + W])) next[p] = 1;
      }
      m = next;
    }
    return m;
  };
  // Two outlines. `cut` is what leaves the scene and is replaced: the object
  // and a thin rim of blended pixels. The same pixels go to the foreground
  // layer, so seen from the front nothing of the smear shows. `avoid` is
  // wider, and only says which pixels may not be copied from.
  const cut = grown(objs.mask, 2), avoid = grown(cut, Math.max(1, Math.round(W / 128) - 2));
  const ch = [new Float32Array(N), new Float32Array(N), new Float32Array(N), new Float32Array(N)];
  const known = new Float32Array(N); // weight of each pixel that may be copied from; 0 = to be filled
  let covered = 0, lMin = Infinity;
  for (let p = 0; p < N; p++) if (L[p] < lMin) lMin = L[p];
  for (let p = 0, i = 0; p < N; p++, i += 4) {
    if (cut[p]) covered++;
    if (avoid[p] || L[p] !== L[p]) continue;
    known[p] = Math.exp(2 * Math.min(1.5, L[p] - lMin));
    ch[0][p] = col[i]; ch[1][p] = col[i + 1]; ch[2][p] = col[i + 2]; ch[3][p] = L[p];
  }
  fillHoles(ch, known, W, H);
  const color = new Uint8ClampedArray(col), Lbg = new Float32Array(N);
  for (let p = 0, i = 0; p < N; p++, i += 4) {
    if (!cut[p]) { Lbg[p] = L[p]; continue; }
    color[i] = ch[0][p]; color[i + 1] = ch[1][p]; color[i + 2] = ch[2][p];
    Lbg[p] = L[p] === L[p] && ch[3][p] < L[p] + 0.05 ? L[p] + 0.05 : ch[3][p]; // stay behind the object
  }
  return { Lbg, raw: cut, mask: cut, covered: covered / N, color };
}

// Fill the unknown pixels of several channels from the known ones around them:
// averaged down a pyramid until every hole is covered, then brought back up,
// smoothing the filled pixels at each size.
function fillHoles(ch, known, w, h) {
  if (w * h <= 1) return;
  let any = false, all = true;
  for (let p = 0; p < w * h; p++) { if (known[p]) any = true; else all = false; }
  if (all) return;
  const w2 = (w + 1) >> 1, h2 = (h + 1) >> 1;
  const sub = ch.map(() => new Float32Array(w2 * h2)), k2 = new Float32Array(w2 * h2);
  if (any) {
    const n = new Float32Array(w2 * h2);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const p = y * w + x, wt = known[p];
      if (!wt) continue;
      const q = (y >> 1) * w2 + (x >> 1);
      k2[q] += wt; n[q]++;
      for (let c = 0; c < ch.length; c++) sub[c][q] += wt * ch[c][p];
    }
    for (let q = 0; q < w2 * h2; q++) if (n[q]) { for (let c = 0; c < ch.length; c++) sub[c][q] /= k2[q]; k2[q] /= n[q]; }
    fillHoles(sub, k2, w2, h2);
  }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const p = y * w + x;
    if (known[p]) continue;
    const q = (y >> 1) * w2 + (x >> 1);
    for (let c = 0; c < ch.length; c++) ch[c][p] = sub[c][q];
  }
  for (let k = 0; k < 3; k++) for (let c = 0; c < ch.length; c++) {
    const a = ch[c];
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const p = y * w + x;
      if (known[p]) continue;
      let s = 0, m = 0;
      if (x > 0) { s += a[p - 1]; m++; }
      if (x < w - 1) { s += a[p + 1]; m++; }
      if (y > 0) { s += a[p - w]; m++; }
      if (y < h - 1) { s += a[p + w]; m++; }
      if (m) a[p] = s / m;
    }
  }
}

// ---- a hidden surface behind every depth break ----
// Where the depth jumps, moving the camera opens a gap between the near side
// and the far side: there is nothing in the picture for it. This makes a second
// surface for those gaps, lying behind the picture's own everywhere:
//   - the far side's colour and depth, carried on underneath the near side, as
//     wide as the gap gets for a sideways camera move of TRAVEL times the
//     middle depth (and no wider than WIDEST of the picture);
//   - where that stops, a wall back up to the underside of the near surface,
//     so the pocket behind the break is closed whatever the angle;
//   - on the far side, a few pixels of the far surface itself, a hair behind
//     it, so the two meet without a slit.
// It is one unbroken sheet: looked into from any side, a gap shows the sheet
// and not the empty space behind. Colour is only ever taken from the far side,
// from a few pixels back from the break, where the outline's blended pixels
// have ended. It is a smear of what is beside the gap, not a painting of what
// is really behind.
const TRAVEL = 0.6, WIDEST = 0.3;
export function fillBehind(L, col, W, H, f, T, wide = 1) {
  const N = W * H;
  const zs = [];
  for (let p = 0; p < N; p += 37) if (L[p] === L[p]) zs.push(Math.exp(L[p]));
  if (!zs.length) return null;
  zs.sort((a, b) => a - b);
  const travel = TRAVEL * wide * zs[zs.length >> 1];
  const cap = Math.max(4, Math.round(Math.max(W, H) * WIDEST * wide));
  const BACK = Math.max(3, Math.round(W / 128)), SHOWN = 3;
  const reach = new Int16Array(N); // near side: how many more pixels the sheet runs in under it
  const rim = new Uint8Array(N);   // far side: steps from the break, 1..BACK
  const edge = new Uint8Array(N);  // near side: 1 = at the break, 2 = one step in from it
  const buckets = Array.from({ length: cap + 1 }, () => []);
  const pair = (a, b) => {
    const d = L[b] - L[a];
    if (!(Math.abs(d) > T)) return; // same surface, or one of them missing
    const near = d > 0 ? a : b, far = d > 0 ? b : a;
    const px = Math.min(cap, Math.max(2, Math.ceil(f * travel * (Math.exp(-L[near]) - Math.exp(-L[far])))));
    if (px > reach[near]) { reach[near] = px; buckets[px].push(near); }
    rim[far] = 1; edge[near] = 1;
  };
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const p = y * W + x;
    if (x < W - 1) pair(p, p + 1);
    if (y < H - 1) pair(p, p + W);
  }
  const same = (a, b) => Math.abs(L[a] - L[b]) <= T;
  const around = (p, visit) => {
    const x = p % W;
    if (x > 0) visit(p - 1);
    if (x < W - 1) visit(p + 1);
    if (p >= W) visit(p - W);
    if (p < N - W) visit(p + W);
  };
  // The far side's band first: the sheet running under a surface stops at the
  // band along another break of that surface, which is what it joins on to.
  let cur = [];
  for (let p = 0; p < N; p++) if (rim[p]) { if (reach[p]) rim[p] = 0; else cur.push(p); }
  for (let d = 2; d <= BACK && cur.length; d++) {
    const next = [];
    for (const p of cur) around(p, n => { if (!rim[n] && !reach[n] && same(p, n)) { rim[n] = d; next.push(n); } });
    cur = next;
  }
  for (let r = cap; r > 1; r--) for (const p of buckets[r]) {
    if (reach[p] !== r) continue;
    around(p, n => { if (!rim[n] && reach[n] < r - 1 && same(p, n)) { reach[n] = r - 1; buckets[r - 1].push(n); } });
  }
  // Carry colour and depth in from the far side, one ring at a time. A pixel
  // of the band takes the picture's own values from beyond the band, on its own
  // surface; a pixel under the near side takes only what was carried, and only
  // what is farther than itself. level: 0 = waiting, k > 1 = filled in round k.
  const level = new Int32Array(N), stamp = new Int32Array(N);
  const fr = new Float32Array(N), fg = new Float32Array(N), fb = new Float32Array(N), fl = new Float32Array(N);
  const DX = [-1, 1, 0, 0, -1, 1, -1, 1], DY = [0, 0, -1, 1, -1, -1, 1, 1];
  cur = [];
  for (let p = 0; p < N; p++) {
    if (!rim[p]) continue;
    let open = false;
    around(p, n => { if (!rim[n] && L[n] === L[n] && same(p, n)) open = true; });
    if (open) { cur.push(p); stamp[p] = 2; }
  }
  let waiting = 0;
  for (let p = 0; p < N; p++) if (reach[p] || rim[p]) waiting++;
  for (let k = 2, last = cap + BACK + 8; cur.length && k <= last; k++) {
    const done = [];
    for (const p of cur) {
      if (level[p]) continue;
      const x = p % W, y = (p - x) / W, band = rim[p] > 0;
      const least = L[p] + (band ? -T : T * 0.5);
      let sr = 0, sg = 0, sb = 0, sl = 0, sw = 0;
      for (let j = 0; j < 8; j++) {
        const nx = x + DX[j], ny = y + DY[j];
        if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
        const n = ny * W + nx, lv = level[n], wt = j < 4 ? 1 : 0.7;
        if (lv && lv < k && fl[n] > least) { sr += wt * fr[n]; sg += wt * fg[n]; sb += wt * fb[n]; sl += wt * fl[n]; sw += wt; }
        if (band && !rim[n] && L[n] > least) { const i = n * 4; sr += wt * col[i]; sg += wt * col[i + 1]; sb += wt * col[i + 2]; sl += wt * L[n]; sw += wt; }
      }
      if (!sw) continue;
      fr[p] = sr / sw; fg[p] = sg / sw; fb[p] = sb / sw; fl[p] = sl / sw; level[p] = k;
      done.push(p);
    }
    waiting -= done.length;
    const next = [];
    for (const p of done) {
      const x = p % W, y = (p - x) / W;
      for (let j = 0; j < 8; j++) {
        const nx = x + DX[j], ny = y + DY[j];
        if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
        const n = ny * W + nx;
        if (level[n] || stamp[n] === k + 1 || !(reach[n] || rim[n])) continue;
        stamp[n] = k + 1; next.push(n);
      }
    }
    cur = next;
  }
  // What nothing farther could reach is filled from the rest of the sheet.
  if (waiting > 0) {
    const ch = [fr, fg, fb, fl], known = new Float32Array(N);
    let any = false;
    for (let p = 0; p < N; p++) if (level[p]) { known[p] = 1; any = true; }
    if (!any) return null;
    fillHoles(ch, known, W, H);
  }
  // Where the sheet stops under a surface, two more rings climb back to that
  // surface: the first just under it in the carried colour, the second on it in
  // its own colour. The wall between the sheet and the first ring closes the pocket.
  const wall = new Uint8Array(N);
  cur = [];
  for (let p = 0; p < N; p++) if (reach[p]) around(p, n => {
    if (!reach[n] && !wall[n] && !(rim[n] && rim[n] <= SHOWN) && same(p, n)) { wall[n] = 1; cur.push(n); }
  });
  const second = [];
  for (const p of cur) around(p, n => {
    if (!reach[n] && !wall[n] && !(rim[n] && rim[n] <= SHOWN) && same(p, n)) { wall[n] = 2; second.push(n); }
  });
  for (const p of cur) {
    let sr = 0, sg = 0, sb = 0, sw = 0;
    around(p, n => { if (reach[n]) { sr += fr[n]; sg += fg[n]; sb += fb[n]; sw++; } });
    fr[p] = sr / sw; fg[p] = sg / sw; fb[p] = sb / sw;
  }
  // deep: the part of the sheet that lies well in under a surface. The two
  // rings at the break itself span the gap the picture's surface has there.
  for (let p = 0; p < N; p++) if (edge[p] === 1) around(p, n => { if (reach[n] && !edge[n]) edge[n] = 2; });
  const Lf = new Float32Array(N).fill(NaN), color = new Uint8ClampedArray(N * 4), mask = new Uint8Array(N), deep = new Uint8Array(N);
  let covered = 0;
  const own = (p, i, behind) => {
    mask[p] = 1; Lf[p] = L[p] + behind;
    color[i] = col[i]; color[i + 1] = col[i + 1]; color[i + 2] = col[i + 2]; color[i + 3] = 255;
  };
  for (let p = 0, i = 0; p < N; p++, i += 4) {
    if (reach[p]) {
      mask[p] = 1; covered++;
      if (!edge[p]) deep[p] = 1;
      Lf[p] = Math.max(fl[p], L[p] + 0.05); // stay behind what is in front
      color[i] = fr[p]; color[i + 1] = fg[p]; color[i + 2] = fb[p]; color[i + 3] = 255;
    } else if (wall[p] === 1) {
      mask[p] = 1; Lf[p] = L[p] + 0.004;
      color[i] = fr[p]; color[i + 1] = fg[p]; color[i + 2] = fb[p]; color[i + 3] = 255;
    } else if (wall[p] === 2) own(p, i, 0.0005);
    else if (rim[p] && rim[p] <= SHOWN) own(p, i, rim[p] === 1 ? 0.004 : rim[p] === 2 ? 0.002 : 0.0005);
  }
  return { L: Lf, color, mask, deep, covered: covered / N };
}
