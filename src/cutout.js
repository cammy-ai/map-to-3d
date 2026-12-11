// An emptied background for a picture that came without one, made in the
// order: cut out who stands in front, paint the picture in behind them, and
// only then work out depth for the two pictures.
//
// Two models do it, both in the same worker as the depth model:
//   - MODNet finds a person (a photo or a drawn character) from the picture
//     alone. It answers "nobody" for a room or a landscape, and then the
//     objects picked out of the depth are cut instead.
//   - MI-GAN paints the cut shut. It is a small model that works at 512 px
//     inside: it continues walls, floors and blur convincingly, and makes soft
//     guesses for a hole that takes up most of the picture.
import { RUNTIME, runNow } from './depth.js';

const part = (dir, n) => Array.from({ length: n }, (_, i) => `models/${dir}/model.part${i + 1}.b64.txt`);
const PERSON = { ...RUNTIME, parts: part('modnet', 2), bytes: 31943368, size: 25888640 };
const PAINT = { ...RUNTIME, parts: part('migan', 2), bytes: 32720928, size: 28079181 };

const SHORT = 512;       // MODNet's working size: the picture's short side, in pixels
const PAINT_LONG = 1280; // long side of the background picture that is written out
const WIDER = 0.012;     // the painted-over area reaches this far past the outline, as a share of the long side
export const NOBODY = 0.015, CROWDED = 0.9; // a matte under or over these shares of the picture is not a subject

const canvas = document.createElement('canvas');
const ctx = canvas.getContext('2d', { willReadFrequently: true });
function pixels(img, w, h) {
  canvas.width = w; canvas.height = h;
  ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(img, 0, 0, w, h);
  return ctx.getImageData(0, 0, w, h).data;
}

// Who is in front: how much of each pixel is theirs (0..1), and the share of
// the picture they take up. Call inside a turn of the model queue.
export async function findPerson(img, say) {
  const iw = img.naturalWidth, ih = img.naturalHeight;
  const k = Math.min(SHORT / Math.min(iw, ih), 1024 / Math.max(iw, ih));
  const w = Math.max(64, Math.round(iw * k / 32) * 32), h = Math.max(64, Math.round(ih * k / 32) * 32);
  const r = await runNow({ task: 'matte', model: PERSON, rgba: pixels(img, w, h), w, h }, say);
  let inside = 0;
  for (let p = 0; p < w * h; p++) if (r.alpha[p] > 0.5) inside++;
  return { alpha: r.alpha, w, h, cover: inside / (w * h), ms: r.ms };
}

// A mask or a matte brought to another size.
export function resizeMask(src, w, h, W, H) {
  const out = new Uint8Array(W * H);
  for (let Y = 0; Y < H; Y++) {
    const fy = Math.min(h - 1, Math.max(0, (Y + 0.5) * h / H - 0.5)), y0 = Math.floor(fy), y1 = Math.min(h - 1, y0 + 1), ty = fy - y0;
    for (let X = 0; X < W; X++) {
      const fx = Math.min(w - 1, Math.max(0, (X + 0.5) * w / W - 0.5)), x0 = Math.floor(fx), x1 = Math.min(w - 1, x0 + 1), tx = fx - x0;
      const v = (src[y0 * w + x0] * (1 - tx) + src[y0 * w + x1] * tx) * (1 - ty) + (src[y1 * w + x0] * (1 - tx) + src[y1 * w + x1] * tx) * ty;
      if (v > 0.5) out[Y * W + X] = 1;
    }
  }
  return out;
}

// A mask grown by `r` pixels in every direction (a square, two passes).
export function grow(mask, W, H, r) {
  if (r < 1) return Uint8Array.from(mask);
  const tmp = new Uint8Array(W * H), out = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) {
    const row = y * W;
    let n = 0;
    for (let x = 0; x < Math.min(W, r); x++) n += mask[row + x];
    for (let x = 0; x < W; x++) {
      if (x + r < W) n += mask[row + x + r];
      if (x - r - 1 >= 0) n -= mask[row + x - r - 1];
      if (n) tmp[row + x] = 1;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < Math.min(H, r); y++) n += tmp[y * W + x];
    for (let y = 0; y < H; y++) {
      if (y + r < H) n += tmp[(y + r) * W + x];
      if (y - r - 1 >= 0) n -= tmp[(y - r - 1) * W + x];
      if (n) out[y * W + x] = 1;
    }
  }
  return out;
}

// The picture with what `mask` (w×h, any size) marks painted out. The area is
// widened first, so that the soft rim of the outline (loose hair, a glow) is
// painted over too and not copied into the hole. Returns the picture as a PNG
// and `cut`: the outline as it was given, at the size of that picture. Call
// inside a turn of the model queue.
export async function paintOut(img, mask, w, h, say) {
  const iw = img.naturalWidth, ih = img.naturalHeight, k = Math.min(1, PAINT_LONG / Math.max(iw, ih));
  const W = Math.max(2, Math.round(iw * k)), H = Math.max(2, Math.round(ih * k));
  const tight = resizeMask(mask, w, h, W, H);
  const hole = grow(tight, W, H, Math.round(Math.max(W, H) * WIDER) + 2);
  const r = await runNow({ task: 'inpaint', model: PAINT, rgba: pixels(img, W, H), hole, w: W, h: H }, say);
  canvas.width = W; canvas.height = H;
  ctx.putImageData(new ImageData(r.rgba, W, H), 0, 0);
  const blob = await new Promise((resolve, reject) => canvas.toBlob(b => (b ? resolve(b) : reject(new Error('could not write the background picture'))), 'image/png'));
  let inside = 0;
  for (let p = 0; p < W * H; p++) inside += tight[p];
  return { blob, cut: { mask: tight, w: W, h: H }, cover: inside / (W * H), ms: r.ms };
}
