// Material maps guessed from the picture.
//
// A photo or a painting carries no roughness, metalness or relief. These maps
// are read off its brightness, the way texture tools derive them from an
// albedo, so that relighting has something to work with:
//
//   bump       brightness as height: brighter = raised. The slope of the fine
//              detail (a band between 1 px and a wider blur) tilts the normal.
//   roughness  a surface is glossy where it glints: where a few pixels are far
//              brighter than their surroundings (wet stone, polished wood),
//              and around a bright, colourless highlight. Even, matte areas
//              are rough.
//   metalness  only where a highlight says the surface is glossy. This is the
//              weakest guess: nothing in a picture tells polished metal from
//              wet stone.
//   AO         creases: pixels farther away than their surroundings in the
//              depth, and thin dark lines in the picture.
//
// They are guesses for the look, not measurements.

// Box blur with clamped edges; `passes` repeats it (two passes is close to a Gaussian).
function blur(src, W, H, r, passes = 1) {
  if (r < 1) return Float32Array.from(src);
  let a = src;
  const tmp = new Float32Array(W * H);
  for (let k = 0; k < passes; k++) {
    const out = new Float32Array(W * H), n = 2 * r + 1;
    for (let y = 0; y < H; y++) {
      const row = y * W;
      let s = 0;
      for (let i = -r; i <= r; i++) s += a[row + Math.min(W - 1, Math.max(0, i))];
      for (let x = 0; x < W; x++) {
        tmp[row + x] = s / n;
        s += a[row + Math.min(W - 1, x + r + 1)] - a[row + Math.max(0, x - r)];
      }
    }
    for (let x = 0; x < W; x++) {
      let s = 0;
      for (let i = -r; i <= r; i++) s += tmp[Math.min(H - 1, Math.max(0, i)) * W + x];
      for (let y = 0; y < H; y++) {
        out[y * W + x] = s / n;
        s += tmp[Math.min(H - 1, y + r + 1) * W + x] - tmp[Math.max(0, y - r) * W + x];
      }
    }
    a = out;
  }
  return a;
}

const clamp01 = v => (v < 0 ? 0 : v > 1 ? 1 : v);
const smooth = (a, b, v) => { const t = clamp01((v - a) / (b - a)); return t * t * (3 - 2 * t); };

// col: RGBA at W×H. Returns mat (3 bytes a pixel: roughness, metalness, AO)
// and bump (2 signed bytes a pixel: the slope along the picture's x and y,
// squashed into -1..1). This part depends on the picture alone, so it can be
// kept for as long as the picture stays; withCreases adds the depth's part.
export function materialFromPicture(col, W, H) {
  const N = W * H, k = Math.max(W, H) / 1024, R = v => Math.max(1, Math.round(v * k));
  const lum = new Float32Array(N), hl = new Float32Array(N);
  for (let p = 0, i = 0; p < N; p++, i += 4) {
    const r = col[i] / 255, g = col[i + 1] / 255, b = col[i + 2] / 255;
    const l = 0.299 * r + 0.587 * g + 0.114 * b, mx = Math.max(r, g, b), mn = Math.min(r, g, b);
    lum[p] = l;
    hl[p] = smooth(0.72, 0.95, l) * (1 - 0.7 * (mx > 0 ? (mx - mn) / mx : 0));
  }
  const fine = blur(lum, W, H, 1), wide = blur(lum, W, H, R(10), 2);
  const mean = blur(lum, W, H, R(8));
  // glints: the fourth-power mean sits well above the mean only where a few pixels are much brighter
  const q4 = new Float32Array(N);
  for (let p = 0; p < N; p++) { const l2 = lum[p] * lum[p]; q4[p] = l2 * l2; }
  const mean4 = blur(q4, W, H, R(8));
  const gloss = blur(hl, W, H, R(6), 2);

  const mat = new Uint8Array(N * 3), bump = new Int8Array(N * 2);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const p = y * W + x;
    const glint = Math.max(0, Math.sqrt(Math.sqrt(mean4[p])) - mean[p]);
    const gl = clamp01(gloss[p] * 3);
    const rough = Math.min(1, Math.max(0.15, 0.85 - 3 * glint - 0.4 * gl));
    const metal = clamp01((gl - 0.3) * 1.5) * 0.8;
    const ao = 1 - Math.min(0.4, Math.max(0, (mean[p] - fine[p]) * 2.5));
    mat[p * 3] = Math.round(rough * 255); mat[p * 3 + 1] = Math.round(metal * 255); mat[p * 3 + 2] = Math.round(ao * 255);
    // slope of the fine detail, squashed so that a hard edge does not flip the normal over
    const h = q => fine[q] - wide[q];
    const gx = (h(y * W + Math.min(W - 1, x + 1)) - h(y * W + Math.max(0, x - 1))) * 5;
    const gy = (h(Math.min(H - 1, y + 1) * W + x) - h(Math.max(0, y - 1) * W + x)) * 5;
    bump[p * 2] = Math.round(127 * gx / (1 + Math.abs(gx)));
    bump[p * 2 + 1] = Math.round(127 * gy / (1 + Math.abs(gy)));
  }
  let ar = 0, ag = 0, ab = 0;
  for (let i = 0; i < N * 4; i += 4 * 17) { ar += col[i]; ag += col[i + 1]; ab += col[i + 2]; }
  const m = Math.ceil(N / 17) * 255;
  return { mat, bump, ambient: [ar / m, ag / m, ab / m] };
}

// The same maps with the depth's creases darkening the AO: pixels farther away
// than their surroundings. L: log depth at W×H (NaN where there is none).
export function withCreases(base, L, W, H) {
  const N = W * H, k = Math.max(W, H) / 1024, r = Math.max(1, Math.round(9 * k));
  const v = new Float32Array(N), w = new Float32Array(N);
  for (let p = 0; p < N; p++) if (L[p] === L[p]) { v[p] = L[p]; w[p] = 1; }
  const vb = blur(v, W, H, r, 2), wb = blur(w, W, H, r, 2);
  const mat = Uint8Array.from(base.mat);
  for (let p = 0; p < N; p++) {
    if (!w[p] || wb[p] <= 0.05) continue;
    const c = L[p] - vb[p] / wb[p];
    if (c > 0) mat[p * 3 + 2] = Math.round(mat[p * 3 + 2] * (1 - Math.min(0.3, c * 4)));
  }
  return { mat, bump: base.bump, ambient: base.ambient };
}
