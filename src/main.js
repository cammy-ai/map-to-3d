import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { TransformControls } from 'three/addons/controls/TransformControls.js';
import { createBalls } from './balls.js';
import { createPaint } from './paint.js';
import { estimateDepth, resample, inTurn } from './depth.js';
import { findPerson, paintOut, resizeMask, grow, NOBODY, CROWDED } from './cutout.js';
import { materialFromPicture, withCreases } from './pbr.js';
import { normalsFromDepth, alignBackground, findObjects, paintObjects, roughBackground, fillBehind, cutBackground, withHeld, partsOfSubject, settleSubject, settleRim, sharpenEdges, straightenThin } from './derive.js';
import { TYPES, loadImage, rasterize, classify, decodeDepth, smoothDepth, normalGradients, findBreaks, refineWithNormals, fitBackground, NORMAL_X, wToMetres, metresToW, estimateShift } from './maps.js';

const $ = id => document.getElementById(id);
const SAMPLES = {
  'Kyoto alley': 'alley', 'Library': 'library', 'Greenhouse': 'greenhouse', 'Spaceship': 'spaceship',
  'Souk': 'souk', 'Attic studio': 'attic',
  'Ice cave': 'icecave', 'Wine cellar': 'cellar', 'Yurt': 'yurt', 'Observatory': 'observatory', 'Round cottage': 'cottage', 'Basketball room': 'court',
};
const LABEL = { color: 'Color', depth: 'Depth', normals: 'Normals', segments: 'Segments',
  background: 'Background', bgdepth: 'Background depth' };
// samples that do not ship every map (the rest have all six)
const SAMPLE_MAPS = { spaceship: ['color', 'depth', 'normals'] };
const SAMPLE_FILES = { color: 'color.jpg', depth: 'depth.png', normals: 'normals.png', segments: 'segments.png',
  background: 'background.jpg', bgdepth: 'bgdepth.png' };

// ---------- state ----------
const maps = { color: null, depth: null, normals: null, segments: null, background: null, bgdepth: null }; // {img, url}
const P = {
  mode: 0, surface: 'mesh', detail: 1024, psize: 1.6, isolate: false, sway: true, swayAmt: 0.5, swaySpeed: 1, orbitLimit: 180, mouse: 1,
  pbr: false, bump: 1, rough: 1, metal: 1, ao: 1, // material maps guessed from the picture
  encoding: 'auto', range: 25, curve: 'log', fov: 60, edge: 0.08, smooth: 2, sky: 'backdrop',
  dark: 0, relight: 0, langle: 40, sun: 1, shadow: 0.7, spec: 0.35, refine: 0.7, showFg: true, shiftFix: true,
  fresh: true, // an uploaded picture starts a new scene instead of joining the maps already loaded
  autoDepth: true, depthSize: 518, depthTiles: 1, // a picture with no depth map gets one estimated in the browser
  autoNormals: true, // a scene with no normal map gets one worked out from its depth
  autoSeg: true,     // a scene with no segment map gets its objects picked out of the depth, roughly
  autoBg: true,      // a scene with no emptied background gets the space behind those objects filled in, roughly
  genBg: true,       // and then a generated one: the subject cut out, the picture painted in behind it
  crisp: true,       // an estimated depth map's soft edges are put on the picture's edges
};

// ---------- three ----------
const canvas = $('gl');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setClearColor(0x0d0f12);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(55, 1, 0.01, 5000);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.zoomToCursor = true;

const uniforms = {
  uMode: { value: 0 }, uPointScale: { value: 1.6 }, uPxPerUnit: { value: 500 },
  uLight: { value: new THREE.Vector3(0.5, 0.6, 0.6).normalize() }, uRelight: { value: 0 },
  uIsolate: { value: 0 }, uHasSeg: { value: 0 }, uSun: { value: 1 },
  uLCount: { value: 0 }, uLRange: { value: 1 },
  uLPos: { value: Array.from({ length: 8 }, () => new THREE.Vector3()) },
  uLCol: { value: Array.from({ length: 8 }, () => new THREE.Vector3()) },
  // shadows are ray-marched against the scene's own depth map, seen from the original camera
  uDepth: { value: null }, uDSize: { value: new THREE.Vector2(1, 1) }, uF: { value: 1 },
  uShadow: { value: 0.7 }, uSpec: { value: 0.35 }, uReach: { value: 5 },
  uBallCount: { value: 0 }, uBalls: { value: Array.from({ length: 32 }, () => new THREE.Vector4()) },
  // play: room darkness, glowing balls, flashlight, paint
  uDark: { value: 0 }, uTime: { value: 0 },
  uGlowCount: { value: 0 }, uGlowRange: { value: 1 },
  uGlowPos: { value: Array.from({ length: 16 }, () => new THREE.Vector3()) },
  uGlowCol: { value: Array.from({ length: 16 }, () => new THREE.Vector3()) },
  uFlashOn: { value: 0 }, uFlashPos: { value: new THREE.Vector3() }, uFlashDir: { value: new THREE.Vector3(0, 0, -1) },
  uFlashCos: { value: Math.cos(0.3) }, uFlashCol: { value: new THREE.Vector3(1.9, 1.78, 1.55) },
  uSplatCount: { value: 0 },
  uPbr: { value: 0 }, uBump: { value: 1 }, uRough: { value: 1 }, uMetal: { value: 1 }, uAO: { value: 1 },
  uAmb: { value: new THREE.Vector3(0.5, 0.5, 0.5) },
  uSplatPR: { value: Array.from({ length: 48 }, () => new THREE.Vector4()) },
  uSplatCS: { value: Array.from({ length: 48 }, () => new THREE.Vector4()) },
  uSplatNB: { value: Array.from({ length: 48 }, () => new THREE.Vector4()) },
};
const material = new THREE.ShaderMaterial({
  uniforms, side: THREE.DoubleSide,
  vertexShader: /* glsl */`
    attribute vec3 aColor; attribute vec3 aSeg; attribute vec3 aNormal;
    attribute float aU; attribute float aSize;
    attribute vec3 aMat; attribute vec2 aBump; attribute float aHid;
    uniform int uMode; uniform float uPointScale, uPxPerUnit, uIsolate, uHasSeg, uPbr, uBump;
    varying vec3 vBase; varying vec3 vN; varying vec3 vPos; varying float vHide; varying float vLit; varying vec3 vMat; varying float vHid;
    vec3 rainbow(float t) {
      float h = clamp(t, 0.0, 1.0) * 0.83;
      vec3 c = clamp(abs(mod(h * 6.0 + vec3(0.0, 4.0, 2.0), 6.0) - 3.0) - 1.0, 0.0, 1.0);
      return mix(c, vec3(1.0), clamp(t - 1.0, 0.0, 1.0) * 0.8);
    }
    void main() {
      float segOn = step(0.16, max(aSeg.r, max(aSeg.g, aSeg.b)));
      vec3 base = aColor;
      // with materials on, the picture's fine relief tilts the normal: brighter = raised,
      // sloping along the picture's x and y as they lie on the surface
      vec3 n = aNormal;
      if (uPbr > 0.5 && uBump > 0.0) {
        vec3 tx = vec3(1.0, 0.0, 0.0) - n * n.x, ty = vec3(0.0, -1.0, 0.0) + n * n.y;
        float lx = length(tx), ly = length(ty);
        if (lx > 0.05) n -= (uBump * 1.2 * aBump.x / lx) * tx;
        if (ly > 0.05) n -= (uBump * 1.2 * aBump.y / ly) * ty;
        n = normalize(n);
      }
      if (uMode == 1) base = rainbow(aU);
      else if (uMode == 2) base = n * 0.5 + 0.5;
      else if (uMode == 3) base = uHasSeg > 0.5 ? mix(aColor * 0.3, mix(aColor, aSeg, 0.7), segOn) : aColor;
      else if (uMode == 4) base = vec3(aMat.x);
      else if (uMode == 5) base = vec3(aMat.y);
      else if (uMode == 6) base = vec3(aMat.z);
      vBase = base; vN = n; vPos = position; vMat = aMat; vHid = aHid;
      vLit = (uMode == 0 || uMode == 3) ? 1.0 : 0.0;
      vHide = uIsolate * uHasSeg * (1.0 - segOn);
      vec4 mv = modelViewMatrix * vec4(position, 1.0);
      gl_Position = projectionMatrix * mv;
      gl_PointSize = max(1.0, aSize * uPointScale * uPxPerUnit / max(0.001, -mv.z));
    }`,
  fragmentShader: /* glsl */`
    uniform vec3 uLight; uniform float uSun, uRelight, uShadow, uSpec, uReach, uF, uLRange;
    uniform int uLCount; uniform vec3 uLPos[8]; uniform vec3 uLCol[8];
    uniform sampler2D uDepth; uniform vec2 uDSize;
    uniform int uBallCount; uniform vec4 uBalls[32];
    uniform float uDark, uTime, uGlowRange, uFlashOn, uFlashCos;
    uniform int uGlowCount; uniform vec3 uGlowPos[16]; uniform vec3 uGlowCol[16];
    uniform vec3 uFlashPos, uFlashDir, uFlashCol;
    uniform int uSplatCount; uniform vec4 uSplatPR[48]; uniform vec4 uSplatCS[48]; uniform vec4 uSplatNB[48];
    uniform float uPbr, uRough, uMetal, uAO; uniform vec3 uAmb;
    varying vec3 vBase; varying vec3 vN; varying vec3 vPos; varying float vHide; varying float vLit; varying vec3 vMat; varying float vHid;

    // Specular of one light on a rough surface (GGX, with the light's cosine in).
    // a2 = roughness to the fourth power. Capped, so a mirror-smooth pixel cannot flare.
    vec3 ggx(vec3 n, vec3 V, vec3 L, float a2, vec3 F0, float NL, float NV) {
      vec3 Hh = normalize(L + V);
      float NH = max(dot(n, Hh), 0.0), VH = max(dot(V, Hh), 0.0);
      float dd = NH * NH * (a2 - 1.0) + 1.0;
      float D = a2 / (3.14159265 * dd * dd);
      float vis = 0.5 / (NL * sqrt(NV * NV * (1.0 - a2) + a2) + NV * sqrt(NL * NL * (1.0 - a2) + a2) + 1e-4);
      vec3 F = F0 + (1.0 - F0) * pow(1.0 - VH, 5.0);
      return min(D * vis * NL, 6.0) * F;
    }

    // March from the surface towards the light. Each step is projected back into the
    // original photo; if the depth map says something sits in front of that step
    // (within a plausible thickness), the light is blocked.
    float shadow(vec3 P0, vec3 n, vec3 toLight, float jitter) {
      if (uShadow <= 0.0) return 1.0;
      float occ = 0.0;
      // start a little off the surface, so a flat wall does not shadow itself
      // through the small errors in its own depth
      vec3 P = P0 + n * (0.03 * max(-P0.z, 0.2));
      float prevBehind = 0.0, prevD = -1.0;
      for (int i = 0; i < 32; i++) {
        float t = (float(i) + 0.75 + 0.5 * jitter) / 32.0;
        vec3 S = P + toLight * t;
        float zs = -S.z;
        if (zs < 0.02) { prevD = -1.0; continue; }
        vec2 uv = (vec2(S.x, -S.y) / zs * uF + uDSize * 0.5) / uDSize;
        if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) { prevD = -1.0; continue; }
        float d = texture2D(uDepth, uv).r;
        if (d <= 0.0) { prevD = -1.0; continue; }
        float behind = zs - d;
        float lo = 0.04 * d, hi = 0.10 * d + 0.3;
        // Blocked if this step sits just behind the surface, or if the ray went
        // from in front of a surface to behind that same surface since the last
        // step (it passed through a wall, however far it has travelled since).
        bool crossed = prevD > 0.0 && prevBehind <= lo && behind > lo && abs(d - prevD) < 0.3 * d;
        if (crossed) occ = 1.0;
        else if (behind > lo && behind < hi) occ = max(occ, smoothstep(lo, lo * 3.0, behind));
        prevBehind = behind; prevD = d;
      }
      // basketballs: how close does the light ray pass to each ball? A wide
      // falloff around the ball's edge gives a soft-edged shadow.
      float len = length(toLight);
      vec3 dir = toLight / max(len, 1e-5);
      for (int i = 0; i < 32; i++) {
        if (i >= uBallCount) break;
        vec3 c = uBalls[i].xyz - P;
        float r = uBalls[i].w;
        float t = clamp(dot(c, dir), 0.0, len);
        if (t <= r * 0.2) continue;
        float miss = length(c - dir * t);
        occ = max(occ, 1.0 - smoothstep(r * 0.45, r * 1.35, miss));
      }
      return 1.0 - uShadow * occ;
    }

    float h11(float x) { return fract(sin(x * 91.3458) * 47453.5453); }

    // How much of a paint splat covers this point. The splat lives in the plane
    // it hit: a lumpy blob with spikes, a ring of thrown droplets around it and,
    // on walls, drips that run down as the splat ages.
    float splat(vec3 p, vec4 pr, vec4 nb, float seed) {
      vec3 d = p - pr.xyz; float R = pr.w;
      if (dot(d, d) > 12.0 * R * R) return 0.0;
      vec3 sn = nb.xyz;
      float h = dot(d, sn) / R;
      if (abs(h) > 0.9) return 0.0;
      vec3 gt = vec3(0.0, -1.0, 0.0) + sn * sn.y;          // gravity, along the surface
      float wall = length(gt);
      vec3 dn = wall > 0.05 ? gt / wall : normalize(cross(sn, vec3(1.0, 0.0, 0.0)));
      vec3 ax = cross(dn, sn);
      float age = uTime - nb.w;
      float grow = 0.3 + 0.7 * smoothstep(0.0, 0.14, age);
      vec2 q = vec2(dot(d, ax), -dot(d, dn)) / (R * grow);
      float r = length(q), a = atan(q.y, q.x), s1 = seed * 6.2831853;
      float edge = 0.6 + 0.15 * sin(3.0 * a + s1) + 0.09 * sin(5.0 * a + s1 * 2.3) + 0.06 * sin(8.0 * a + s1 * 3.7);
      float N = 6.0 + floor(h11(seed + 0.3) * 6.0);
      edge += 0.55 * pow(0.5 + 0.5 * sin(N * a + s1 * 5.1), 7.0) * (0.6 + 0.4 * sin(2.0 * a + s1));
      float cov = 1.0 - smoothstep(edge - 0.05, edge + 0.02, r);
      for (int k = 0; k < 2; k++) {
        float fk = float(k), K = k == 0 ? 9.0 : 13.0;
        float ci = floor((a / 6.2831853 + 0.5) * K);
        float hh = h11(ci * 1.7 + seed * 31.0 + fk * 7.0), h2 = h11(ci * 3.1 + seed * 17.0 + fk * 3.0);
        if (hh < 0.25) continue;
        float ca = (ci + 0.3 + 0.4 * h2) / K * 6.2831853 - 3.14159265;
        float cr = 1.25 + 1.5 * h2 * hh + fk * 0.3;
        float sz = 0.05 + 0.13 * hh * (1.0 - 0.3 * fk);
        cov = max(cov, 1.0 - smoothstep(sz * 0.75, sz, length(q - cr * vec2(cos(ca), sin(ca)))));
      }
      if (wall > 0.35) {
        float run = wall * (1.0 - exp(-age * 0.7));
        for (int k = 0; k < 4; k++) {
          float fk = float(k);
          float x = h11(seed * 13.0 + fk * 2.9) - 0.5;
          float L = (0.5 + 2.6 * h11(seed * 5.0 + fk * 1.3)) * run;
          float w = 0.05 + 0.06 * h11(seed * 7.0 + fk);
          vec2 e = q - vec2(x, clamp(q.y, -L, 0.0));
          float wd = w * (0.75 + 0.45 * smoothstep(-L + 0.25, -L, q.y)); // a fatter bead at the tip
          cov = max(cov, 1.0 - smoothstep(wd * 0.7, wd, length(e)));
        }
      }
      return cov * (1.0 - smoothstep(0.6, 0.9, abs(h)));
    }

    // The made-up surface lies behind the picture's own. Seen through a gap it
    // fills the gap. Seen past the picture's edge it would hang outside the
    // frame. The difference is in the sight line: one that reaches it through
    // a gap has been in the open, in front of what the picture shows; one that
    // comes in through the side of the picture's pyramid already behind the
    // picture's surface, and stays behind it all the way, has not.
    float inFront(vec3 S) {
      float z = -S.z;
      if (z <= 0.0) return 1.0;
      vec2 uv = (vec2(S.x, -S.y) / z * uF + uDSize * 0.5) / uDSize;
      float d = texture2D(uDepth, clamp(uv, 0.5 / uDSize, 1.0 - 0.5 / uDSize)).r;
      return d > 0.0 ? d / z : 1.0;
    }
    bool pastFrame(vec3 X) {
      vec3 C = cameraPosition;
      vec2 a = uDSize * 0.5 / uF;
      vec4 gc = vec4(-a.x * C.z - C.x, -a.x * C.z + C.x, -a.y * C.z - C.y, -a.y * C.z + C.y);
      vec4 gx = vec4(-a.x * X.z - X.x, -a.x * X.z + X.x, -a.y * X.z - X.y, -a.y * X.z + X.y);
      float t = 0.0;
      for (int i = 0; i < 4; i++) if (gc[i] < 0.0) t = max(t, gc[i] / min(gc[i] - gx[i], -1e-6));
      // where the sight line comes into the pyramid; the eye itself, when it is inside
      vec3 E = mix(C, X, min(t, 1.0));
      if (inFront(E) > 0.97) return false;
      for (int i = 1; i < 16; i++) if (inFront(mix(E, X, float(i) / 16.0)) > 1.03) return false;
      return true;
    }

    void main() {
      if (vHide > 0.01) discard;
      if (vHid > 0.25 && pastFrame(vPos)) discard;
      vec3 base = vBase;
      vec3 col = base;
      if (vLit > 0.5) {
        vec3 n = normalize(vN);
        vec3 V = normalize(cameraPosition - vPos);
        float jit = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
        float gloss = 0.0;
        for (int i = 0; i < 48; i++) {
          if (i >= uSplatCount) break;
          float c = splat(vPos, uSplatPR[i], uSplatNB[i], uSplatCS[i].w);
          if (c > 0.0) { base = mix(base, uSplatCS[i].rgb, c * 0.94); gloss = max(gloss, c); }
        }
        col = base;
        float shine = uSpec + 0.6 * gloss;
        // the material, when it is on: wet paint is smooth and not a metal
        bool pbr = uPbr > 0.5;
        float rough = clamp(mix(vMat.x * uRough, 0.2, gloss), 0.2, 1.0);
        float metal = clamp(vMat.y * uMetal, 0.0, 1.0) * (1.0 - gloss);
        float ao = clamp(1.0 - (1.0 - vMat.z) * uAO, 0.0, 1.0);
        float a2 = rough * rough * rough * rough, NV = max(dot(n, V), 1e-3);
        vec3 F0 = mix(vec3(0.04), base, metal);
        vec3 pspec = vec3(0.0);
        if (uRelight > 0.0) {
          float amb = 0.3 - 0.18 * (1.0 - min(uSun, 1.0));
          vec3 diff = vec3(amb);
          vec3 spec = vec3(0.0);
          if (uSun > 0.0) {
            float nd = max(dot(n, uLight), 0.0);
            float sh = nd > 0.0 ? shadow(vPos, n, uLight * uReach, jit) : 1.0;
            diff += 1.25 * uSun * nd * sh;
            spec += uSun * sh * step(0.001, nd) * pow(max(dot(n, normalize(uLight + V)), 0.0), 40.0);
            if (pbr && nd > 0.0) pspec += 1.25 * uSun * sh * ggx(n, V, uLight, a2, F0, nd, NV);
          }
          for (int i = 0; i < 8; i++) {
            if (i >= uLCount) break;
            vec3 d = uLPos[i] - vPos;
            float dist = length(d), r = dist / uLRange;
            vec3 L = d / max(dist, 1e-5);
            float nd = max(dot(n, L), 0.0);
            if (nd <= 0.0) continue;
            float att = 1.0 / (1.0 + r * r);
            float sh = shadow(vPos, n, d, jit);
            diff += uLCol[i] * nd * att * sh;
            spec += uLCol[i] * att * sh * pow(max(dot(n, normalize(L + V)), 0.0), 40.0);
            if (pbr) pspec += uLCol[i] * att * sh * ggx(n, V, L, a2, F0, nd, NV);
          }
          if (pbr) {
            // creases take all of the ambient light and half of the direct light;
            // a metal has no diffuse colour, and reflects its surroundings instead
            vec3 lit = (diff - amb) * mix(1.0, ao, 0.5) + amb * ao;
            vec3 Fa = F0 + (max(vec3(1.0 - rough), F0) - F0) * pow(1.0 - NV, 5.0);
            vec3 around = Fa * (uAmb * 0.6 + 0.25) * ao;
            col = mix(base, base * (1.0 - metal) * lit + pspec * (shine / 0.35) + around, uRelight);
          } else col = mix(base, base * diff + spec * shine, uRelight);
        }
        col *= 1.0 - 0.96 * uDark;
        // light that works whether or not Relight is on: glowing balls and the flashlight
        vec3 extra = vec3(0.0), espec = vec3(0.0);
        for (int i = 0; i < 16; i++) {
          if (i >= uGlowCount) break;
          vec3 d = uGlowPos[i] - vPos;
          float dist = length(d), r = dist / uGlowRange;
          vec3 L = d / max(dist, 1e-5);
          float nd = 0.25 + 0.75 * max(dot(n, L), 0.0);
          float att = 1.0 / (1.0 + r * r * r);
          extra += uGlowCol[i] * nd * att * 1.7;
          espec += uGlowCol[i] * att * pow(max(dot(n, normalize(L + V)), 0.0), 40.0);
        }
        if (uFlashOn > 0.0) {
          vec3 d = uFlashPos - vPos;
          float dist = length(d);
          vec3 L = d / max(dist, 1e-5);
          float ca = dot(-L, uFlashDir);
          float cone = smoothstep(uFlashCos, mix(uFlashCos, 1.0, 0.45), ca);
          if (cone > 0.0) {
            float hot = 0.75 + 0.6 * smoothstep(mix(uFlashCos, 1.0, 0.7), 1.0, ca);
            float nd = 0.12 + 0.88 * max(dot(n, L), 0.0);
            float r = dist / uReach;
            float att = 1.0 / (1.0 + 1.2 * r * r);
            float sh = shadow(vPos, n, d, jit);
            vec3 f = uFlashCol * (uFlashOn * cone * hot * att * sh);
            extra += f * nd * 2.0;
            espec += f * pow(max(dot(n, normalize(L + V)), 0.0), 40.0);
          }
        }
        col += base * extra + espec * shine;
      }
      gl_FragColor = vec4(col, 1.0);
    }`,
});

let sceneScale = 5, home = null, swayTame = 1;

function resize() {
  const r = canvas.parentElement.getBoundingClientRect();
  renderer.setSize(r.width, r.height, false);
  camera.aspect = r.width / Math.max(1, r.height);
  camera.updateProjectionMatrix();
  uniforms.uPxPerUnit.value = (r.height * renderer.getPixelRatio()) / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2));
}
new ResizeObserver(resize).observe(canvas.parentElement);

// ---------- geometry ----------
// Turn one depth layer into a point set and a triangle surface.
function makeLayer(o) {
  const { W, H, L, f, logR, include, breaks, metric } = o, N = W * H;
  const { bR, bD } = breaks;
  // a pixel cut off from both neighbours along an axis is a stray blend of near and far
  const index = new Int32Array(N).fill(-1);
  let count = 0;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const p = y * W + x;
    if (L[p] !== L[p] || (include && !include[p])) continue;
    const cutX = bR[p] && (x === 0 || bR[p - 1]), cutY = bD[p] && (y === 0 || bD[p - W]);
    if ((cutX && x > 0 && x < W - 1) || (cutY && y > 0 && y < H - 1)) continue;
    index[p] = count++;
  }
  const pos = new Float32Array(count * 3), nrm = new Float32Array(count * 3);
  const cA = new Uint8Array(count * 3), sA = new Uint8Array(count * 3);
  const uA = new Float32Array(count), size = new Float32Array(count);
  const derive = new Uint8Array(count);
  // material: neutral (rough, not a metal, no crease, flat) unless the layer brings maps
  const mA = new Uint8Array(count * 3), bA = new Int8Array(count * 2);
  const hA = new Uint8Array(count); // made up, behind the picture's own surface: 128 = at a break, 255 = well in under it
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const p = y * W + x, i = index[p];
    if (i < 0) continue;
    const d = Math.exp(L[p]), i3 = i * 3, p4 = p * 4;
    if (o.hidden) hA[i] = o.hidden[p] ? 255 : 128;
    pos[i3] = (x + 0.5 - W / 2) / f * d;
    pos[i3 + 1] = -(y + 0.5 - H / 2) / f * d;
    pos[i3 + 2] = -d;
    size[i] = d / f;
    uA[i] = metric ? metresToW(d) * 1.17 : L[p] / logR;
    const alt = o.altMask && o.altMask[p];
    const c = alt ? o.altColor : o.color;
    if (c) { cA[i3] = c[p4]; cA[i3 + 1] = c[p4 + 1]; cA[i3 + 2] = c[p4 + 2]; }
    if (o.seg && !alt) { sA[i3] = o.seg[p4]; sA[i3 + 1] = o.seg[p4 + 1]; sA[i3 + 2] = o.seg[p4 + 2]; }
    if (o.pbr && !alt) {
      const p3 = p * 3;
      mA[i3] = o.pbr.mat[p3]; mA[i3 + 1] = o.pbr.mat[p3 + 1]; mA[i3 + 2] = o.pbr.mat[p3 + 2];
      bA[i * 2] = o.pbr.bump[p * 2]; bA[i * 2 + 1] = o.pbr.bump[p * 2 + 1];
    } else { mA[i3] = 178; mA[i3 + 2] = 255; }
    if (o.nor && !alt) {
      const nx = NORMAL_X * (o.nor[p4] / 127.5 - 1), ny = o.nor[p4 + 1] / 127.5 - 1, nz = o.nor[p4 + 2] / 127.5 - 1;
      const l = Math.hypot(nx, ny, nz) || 1;
      nrm[i3] = nx / l; nrm[i3 + 1] = ny / l; nrm[i3 + 2] = nz / l;
    } else derive[i] = 1;
  }
  const idx = new Uint32Array((W - 1) * (H - 1) * 6);
  let t = 0;
  for (let y = 0; y < H - 1; y++) for (let x = 0; x < W - 1; x++) {
    const a = y * W + x, b = a + 1, c = a + W, d = c + 1;
    const ia = index[a], ib = index[b], ic = index[c], id = index[d];
    if (ia >= 0 && ib >= 0 && ic >= 0 && !bR[a] && !bD[a]) { idx[t++] = ia; idx[t++] = ic; idx[t++] = ib; }
    if (ib >= 0 && ic >= 0 && id >= 0 && !bR[c] && !bD[b]) { idx[t++] = ib; idx[t++] = ic; idx[t++] = id; }
  }
  const tri = idx.subarray(0, t);
  if (derive.some(v => v)) {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setIndex(new THREE.BufferAttribute(tri, 1));
    g.computeVertexNormals();
    const n = g.attributes.normal.array;
    for (let i = 0; i < count; i++) {
      if (!derive[i]) continue;
      const i3 = i * 3, s = n[i3 + 2] < 0 ? -1 : 1; // face the original camera
      nrm[i3] = n[i3] * s; nrm[i3 + 1] = n[i3 + 1] * s; nrm[i3 + 2] = n[i3 + 2] * s;
    }
    g.dispose();
  }
  const attrs = {
    position: new THREE.BufferAttribute(pos, 3), aNormal: new THREE.BufferAttribute(nrm, 3),
    aColor: new THREE.BufferAttribute(cA, 3, true), aSeg: new THREE.BufferAttribute(sA, 3, true),
    aU: new THREE.BufferAttribute(uA, 1), aSize: new THREE.BufferAttribute(size, 1),
    aMat: new THREE.BufferAttribute(mA, 3, true), aBump: new THREE.BufferAttribute(bA, 2, true),
    aHid: new THREE.BufferAttribute(hA, 1, true),
  };
  const gp = new THREE.BufferGeometry(), gm = new THREE.BufferGeometry();
  for (const key in attrs) { gp.setAttribute(key, attrs[key]); gm.setAttribute(key, attrs[key]); }
  gm.setIndex(new THREE.BufferAttribute(tri, 1));
  const points = new THREE.Points(gp, material), surface = new THREE.Mesh(gm, material);
  points.frustumCulled = surface.frustumCulled = false;
  return { points, surface, count, tris: t / 3 };
}

let layers = []; // [{points, surface, role}]
let matKept = { of: null }; // the picture's material maps, kept while the picture stays

function build(keepView) {
  const ref = maps.color || maps.depth || maps.normals || maps.segments || maps.background;
  $('empty').style.display = ref ? 'none' : 'grid';
  drawNote();
  for (const l of layers) { scene.remove(l.points, l.surface); l.points.geometry.dispose(); l.surface.geometry.dispose(); }
  layers = [];
  if (!ref) { $('stats').textContent = ''; home = null; SCENE = null; for (const t in WORKED) showWorked(t, null); return; }

  const t0 = performance.now();
  const iw = ref.img.naturalWidth, ih = ref.img.naturalHeight, k = P.detail / Math.max(iw, ih);
  const W = Math.max(2, Math.round(iw * k)), H = Math.max(2, Math.round(ih * k)), N = W * H;
  const ras = (m, smooth) => m ? rasterize(m.img, W, H, smooth) : null;
  const col = ras(maps.color, true), dep = ras(maps.depth, false), nor = ras(maps.normals, false);
  const seg = ras(maps.segments, false), bcol = ras(maps.background, true), bdep = ras(maps.bgdepth, false);
  // decode a depth map to u (0 near .. 1 far end of the scale, NaN unusable, Infinity sky)
  const decode = (data) => {
    const d = decodeDepth(data, N, P.encoding);
    return { u: P.smooth > 0 ? smoothDepth(d.u, W, H, P.smooth) : d.u, mode: d.mode };
  };
  // A map estimated here is built from the model's own numbers (larger = nearer),
  // not from the 8-bit picture of them in the slot, which would terrace the surface.
  const field = (fd, flip) => {
    const v = resample(fd.t, fd.w, fd.h, W, H);
    for (let p = 0; p < N; p++) v[p] = 1 - v[p];
    const u = P.smooth > 0 ? smoothDepth(v, W, H, P.smooth) : v;
    if (flip) for (let p = 0; p < N; p++) u[p] = 1 - u[p];
    return u; // 0 near … 1 far, or the model's own larger = nearer with `flip`
  };
  const D = dep ? (maps.depth.field ? { u: field(maps.depth.field), mode: 'gray-near' } : decode(dep)) : null;
  const encoding = D ? D.mode : 'none';

  const f = (W / 2) / Math.tan(THREE.MathUtils.degToRad(P.fov) / 2);
  const g = nor && dep ? normalGradients(nor, W, H, f) : null;

  let fitNote = '';
  // rainbow maps decode straight to metres; gray maps have no scale, so the
  // depth range and curve controls apply to those only
  const metric = encoding === 'rainbow';
  const logR = Math.log(P.range), T = Math.log(1 + P.edge) * (metric ? 1 : logR / Math.log(25));

  const toLog = ({ u }) => {
    let uMax = 0;
    for (let p = 0; p < N; p++) if (isFinite(u[p]) && u[p] > uMax) uMax = u[p];
    const L = new Float32Array(N);
    const skyL = metric ? Math.log(Math.max(0.05, wToMetres(uMax)) * 1.4) : 0;
    for (let p = 0; p < N; p++) {
      let v = u[p];
      if (metric) {
        L[p] = v === Infinity ? (P.sky === 'backdrop' ? skyL : NaN) : v !== v ? NaN : Math.log(Math.max(0.05, wToMetres(v)));
        continue;
      }
      if (v === Infinity) v = P.sky === 'backdrop' ? uMax + 0.12 : NaN;
      // "inverse" is for maps that store inverse depth (disparity), which is what
      // depth models such as Depth Anything and MiDaS produce: depth = 1 / (near − v·(near − far))
      L[p] = v !== v ? NaN : P.curve === 'log' ? logR * v
        : P.curve === 'inverse' ? -Math.log(Math.max(1e-6, 1 - v + v / P.range)) : Math.log(1 + v * (P.range - 1));
    }
    return L;
  };
  let L = D ? toLog(D) : new Float32Array(N).fill(logR * 0.5);
  // an estimated depth is soft at the edges of things: put its steps on the picture's edges
  if (D && maps.depth.field && col && P.crisp) L = sharpenEdges(L, col, W, H, T).L;

  // correct the depth map's offset so its slopes agree with the normals
  let shift = 0;
  if (metric && g && P.shiftFix) {
    const c = estimateShift(L, g, W, H);
    if (c) {
      let zMin = Infinity;
      for (let p = 0; p < N; p++) if (L[p] === L[p] && L[p] < zMin) zMin = L[p];
      shift = Math.max(0.1 - Math.exp(zMin), Math.min(10, c.shift)); // never push anything behind the camera
      for (let p = 0; p < N; p++) if (L[p] === L[p]) L[p] = Math.log(Math.exp(L[p]) + shift);
      fitNote = ` · depth offset ${shift >= 0 ? '+' : ''}${shift.toFixed(1)} m from normals`;
    }
  }

  // normals sharpen the depth and tell real breaks from steep but continuous surfaces
  const refined = g && P.refine > 0;
  if (refined) L = refineWithNormals(L, W, H, g, P.refine, T);

  // With no normal map, one is worked out from the finished depth. It only
  // shades the scene: it must not correct the depth it came from.
  // how long each part of the build takes, for the record in window.__cloud
  const times = {};
  let lapAt = performance.now();
  const lap = name => { const now = performance.now(); times[name] = Math.round(now - lapAt); lapAt = now; };
  const autoNor = P.autoNormals && !nor && !!D;
  const shade = autoNor ? normalsFromDepth(L, W, H, f, T) : nor;
  showWorked('normals', autoNor ? shade : null, W, H);
  lap('normals');

  // With no segment map, or no emptied background, the objects are picked out
  // of the depth: roughly, as whatever stands in front of its surroundings.
  // A background generated here from this picture brings its cut along: the
  // subject's outline, found in the picture. Until that background's depth has
  // arrived, the rough fill stands in for it.
  const made = maps.background && maps.background.gen && maps.background.gen.of === maps.color ? maps.background.gen : null;
  const waitBg = !!made && !bdep;
  const autoSeg = P.autoSeg && !seg && !!D, autoBg = P.autoBg && (!bcol || waitBg) && !bdep && !!D && !!col;
  const objs = autoSeg || autoBg || (P.genBg && !!D && !!col && !bcol) ? findObjects(L, W, H, T) : null;
  let cut = null, Lfg = L;
  if (made && bcol && bdep && dep) {
    const raw = resizeMask(made.cut.mask, made.cut.w, made.cut.h, W, H);
    cut = { raw, mask: grow(raw, W, H, Math.max(3, Math.round(Math.max(W, H) * 0.016))) };
  }
  lap('objects');

  // material maps for relighting, guessed from the picture
  let pbr = null;
  if (col) {
    if (matKept.of !== maps.color || matKept.W !== W || matKept.H !== H) matKept = { of: maps.color, W, H, base: materialFromPicture(col, W, H) };
    pbr = withCreases(matKept.base, L, W, H);
  }
  lap('material');
  if (pbr) uniforms.uAmb.value.set(pbr.ambient[0], pbr.ambient[1], pbr.ambient[2]);

  const shown = col || dep || nor || seg || bcol;
  let note = '', Lb = null, bgFit = null, B = null, back = bcol;
  if (bcol && bdep && dep) {
    if (maps.bgdepth.field) {
      // an estimated background depth has its own scale: match it to this scene
      // with the same model's estimate for the scene picture to compare against
      const bd = maps.bgdepth, sf = maps.depth.field || (bd.scene && bd.scene.of === maps.color ? bd.scene.field : null);
      const sky = new Uint8Array(N);
      for (let p = 0; p < N; p++) if (D.u[p] === Infinity) sky[p] = 1;
      bgFit = alignBackground(sf ? field(sf, true) : null, field(bd.field, true), L, sky, col, bcol, W, H);
      if (bgFit) Lb = bgFit.Lb; else note = ' · background depth could not be matched to this scene';
    } else Lb = toLog(decode(bdep)).map(v => v === v ? Math.log(Math.max(0.05, Math.exp(v) + shift)) : v);
  }
  if (bgFit && cut) {
    // the cut-out subject's own depth, where the depth model put it on the background
    // thin cut pieces (a pole, a ladder) are laid flat, each on its own plane
    Lfg = straightenThin(L, cut.raw, W, H, T).L;
    Lfg = settleSubject(Lfg, Lb, cut.raw, W, H).L;
    Lfg = settleRim(Lfg, cut.raw, W, H, Math.max(2, Math.round(Math.max(W, H) / 100)), T).L;
  } else cut = null;
  if (Lb) B = cut ? cutBackground(L, Lb, cut, W, H) : fitBackground(L, Lb, col, bcol, W, H);
  const segs = autoSeg ? paintObjects(cut ? partsOfSubject(objs.parts, objs.partCount, cut.raw, Lfg, W, H, T) : { label: objs.parts, count: objs.partCount }, N) : seg;
  showWorked('segments', autoSeg ? segs : null, W, H);
  // no emptied background at all: cut the objects out and smear the hole shut
  const rough = autoBg && objs.count > 0;
  if (rough) { B = roughBackground(L, col, objs, W, H); back = B.color; }
  showWorked('background', rough ? back : null, W, H);
  showWorked('bgdepth', rough ? depthPicture(B.Lbg, N) : null, W, H);
  if (B) {
    // background: the scene itself where nothing is in front, the filled-in layer elsewhere
    const gb = g ? { gx: Float32Array.from(g.gx), gy: Float32Array.from(g.gy) } : null;
    if (gb) for (let p = 0; p < N; p++) if (B.mask[p]) { gb.gx[p] = 0; gb.gy[p] = 0; }
    const bg = makeLayer({ W, H, L: B.Lbg, f, logR, metric, color: shown, altColor: back, altMask: B.mask, nor: shade, seg: segs, pbr,
      breaks: findBreaks(B.Lbg, W, H, gb, T) });
    const fg = makeLayer({ W, H, L: Lfg, f, logR, metric, include: B.raw, color: shown, nor: shade, seg: segs, pbr, breaks: findBreaks(Lfg, W, H, g, T) });
    layers.push({ ...bg, role: 'bg' }, { ...fg, role: 'fg' });
    note = ` · ${rough ? 'rough background' : cut ? 'generated background' : 'background'} fills ${Math.round(B.covered * 100)}% behind objects`;
  } else {
    layers.push({ ...makeLayer({ W, H, L, f, logR, metric, color: shown, nor: shade, seg: segs, pbr, breaks: findBreaks(L, W, H, g, T) }), role: 'all' });
    if ((bcol || bdep) && !note && !waitBg) note = ' · background needs both its picture and its depth';
  }
  lap('layers');
  // and behind every remaining depth break, a hidden sheet: the far side carried
  // on underneath the near side and closed off, for the gaps that open when the
  // camera moves. It has no breaks of its own.
  let edgeFill = 0;
  if (autoBg || made && bcol && bdep && dep) {
    // (The cut-out subject gets no sheet of its own: behind its outline is the
    // background layer, and a sheet carried out from inside it shows beside it.)
    const F = fillBehind(B ? B.Lbg : L, B ? back : col, W, H, f, T);
    if (F && F.covered > 0) {
      layers.push({ ...makeLayer({ W, H, L: F.L, f, logR, metric, include: F.mask, color: F.color, hidden: F.deep, breaks: { bR: new Uint8Array(N), bD: new Uint8Array(N) } }), role: 'fill' });
      edgeFill = F.covered;
      note += ` · fill behind edges ${Math.round(F.covered * 100)}%`;
    }
  }
  lap('strips');
  for (const l of layers) scene.add(l.points, l.surface);

  const zs = [];
  for (let p = 0; p < N; p += 37) if (L[p] === L[p]) zs.push(Math.exp(L[p]));
  zs.sort((a, b) => a - b);
  const zMed = zs.length ? zs[zs.length >> 1] : 5;
  sceneScale = zMed;
  // The camera sways and orbits about the middle depth. When something sits far
  // nearer than that (usual with an estimated depth map), the same sideways
  // move slides right past it and the surface tears. So the sway shrinks with
  // how near the nearest part is; scenes with real maps stay at full size.
  const zNear = zs.length ? zs[Math.floor(zs.length * 0.02)] : zMed;
  swayTame = Math.min(1, 2 * zNear / zMed);
  // start where the picture was taken, with a matching lens, so the first view is the photo itself
  home = { pos: new THREE.Vector3(0, 0, 0), target: new THREE.Vector3(0, 0, -zMed) };
  const vfov = 2 * Math.atan(Math.tan(THREE.MathUtils.degToRad(P.fov) / 2) * H / W);
  const fit = 2 * Math.atan(Math.tan(THREE.MathUtils.degToRad(P.fov) / 2) / camera.aspect);
  camera.fov = THREE.MathUtils.radToDeg(Math.max(vfov, fit)) * 1.04;
  resize();
  camera.near = Math.max(0.005, zMed / 400);
  camera.far = (zs.length ? zs[zs.length - 1] : 50) * 40 + 100;
  camera.updateProjectionMatrix();
  if (!keepView) resetView();

  uniforms.uHasSeg.value = segs ? 1 : 0;
  // depth as seen from the original camera, for shadow marching
  const zTex = new Float32Array(N);
  for (let p = 0; p < N; p++) zTex[p] = L[p] === L[p] ? Math.exp(L[p]) : 0;
  if (uniforms.uDepth.value) uniforms.uDepth.value.dispose();
  const tex = new THREE.DataTexture(zTex, W, H, THREE.RedFormat, THREE.FloatType);
  tex.minFilter = tex.magFilter = THREE.NearestFilter; tex.needsUpdate = true;
  uniforms.uDepth.value = tex; uniforms.uDSize.value.set(W, H); uniforms.uF.value = f;
  uniforms.uReach.value = zMed * 1.5;
  // the same depth surface is what the basketballs bounce off
  if (!keepView) { balls.clear(); paint.clear(); }
  balls.setSurface({ z: zTex, W, H, f, unit: metric ? 1 : zMed / 4 });
  uniforms.uGlowRange.value = 1.1 * balls.unit;
  applyView();
  const count = layers.reduce((a, l) => a + l.count, 0), tris = layers.reduce((a, l) => a + l.tris, 0);
  const ms = Math.round(performance.now() - t0);
  $('stats').textContent =
    `${count.toLocaleString()} points · ${tris.toLocaleString()} triangles · ${W}×${H} · ` +
    `${encoding === 'none' ? 'no depth map yet, flat sheet' : metric ? 'metric depth ' + zs[0].toFixed(1) + '–' + zs[zs.length - 1].toFixed(0) + ' m' : encoding + ' depth'} · ` +
    `${nor ? (refined ? 'refined with normals' : 'map normals') : 'derived normals'}${fitNote}${note} · ${ms} ms`;
  window.__cloud = { count, triangles: tris, W, H, encoding, zMed, layers: layers.map(l => l.role), refined,
    autoNormals: autoNor, bgMatched: bgFit ? bgFit.used : null, note, objects: objs ? objs.count : null, parts: objs ? objs.partCount : null, autoSeg, rough, times,
    generated: cut ? made.kind : null };
  // the generated background may be waiting for this scene's depth and objects
  SCENE = { of: maps.color, has: !!D, W, H, objs, L, T };
  if (GEN.wake) GEN.wake();
}

// Maps worked out from the depth, shown in the slots no map was given for.
// They are redrawn by every build, because they follow the depth range, the
// lens and the smoothing. `opt` is the setting that turns each one off.
const WORKED = {};
for (const [t, opt] of [['normals', 'autoNormals'], ['segments', 'autoSeg'], ['background', 'autoBg'], ['bgdepth', 'autoBg']]) {
  WORKED[t] = { opt, on: false, thumb: document.createElement('canvas') };
}
const workFull = document.createElement('canvas');
function showWorked(t, data, W, H) {
  const k = WORKED[t];
  if (data) {
    workFull.width = W; workFull.height = H;
    workFull.getContext('2d').putImageData(new ImageData(data, W, H), 0, 0);
    k.thumb.width = 240; k.thumb.height = Math.max(1, Math.round(240 * H / W));
    const c = k.thumb.getContext('2d');
    c.imageSmoothingQuality = 'high';
    c.drawImage(workFull, 0, 0, k.thumb.width, k.thumb.height);
  }
  if (k.on !== !!data) { k.on = !!data; drawSlots(); }
}
// A log-depth layer as a gray picture, white = near, for its slot.
function depthPicture(L, N) {
  let lo = Infinity, hi = -Infinity;
  for (let p = 0; p < N; p++) if (L[p] === L[p]) { if (L[p] < lo) lo = L[p]; if (L[p] > hi) hi = L[p]; }
  const out = new Uint8ClampedArray(N * 4), span = hi - lo > 1e-6 ? hi - lo : 1;
  for (let p = 0, j = 0; p < N; p++, j += 4) {
    const v = L[p] === L[p] ? 255 * (1 - (L[p] - lo) / span) : 0;
    out[j] = out[j + 1] = out[j + 2] = v; out[j + 3] = 255;
  }
  return out;
}

function applyView() {
  for (const l of layers) {
    const on = l.role !== 'fg' || P.showFg;
    l.points.visible = on && P.surface === 'points';
    l.surface.visible = on && P.surface === 'mesh';
  }
  uniforms.uMode.value = P.mode;
  uniforms.uPointScale.value = P.psize;
  uniforms.uRelight.value = P.relight;
  uniforms.uSun.value = P.sun;
  uniforms.uShadow.value = P.shadow;
  uniforms.uSpec.value = P.spec;
  uniforms.uPbr.value = P.pbr ? 1 : 0;
  uniforms.uBump.value = P.bump; uniforms.uRough.value = P.rough; uniforms.uMetal.value = P.metal; uniforms.uAO.value = P.ao;
  syncLights();
  uniforms.uIsolate.value = P.isolate ? 1 : 0;
  const a = THREE.MathUtils.degToRad(P.langle);
  uniforms.uLight.value.set(Math.sin(a), 0.55, Math.cos(a)).normalize();
  applyCamera();
}

// How far the view may be turned away from the picture's own viewpoint (which
// is straight ahead: azimuth 0, polar 90 degrees), and how fast the mouse moves it.
function applyCamera() {
  controls.rotateSpeed = controls.panSpeed = controls.zoomSpeed = P.mouse;
  const free = P.orbitLimit >= 180, a = THREE.MathUtils.degToRad(P.orbitLimit);
  controls.minAzimuthAngle = free ? -Infinity : -a;
  controls.maxAzimuthAngle = free ? Infinity : a;
  controls.minPolarAngle = free ? 0 : Math.max(0.01, Math.PI / 2 - a);
  controls.maxPolarAngle = free ? Math.PI : Math.min(Math.PI - 0.01, Math.PI / 2 + a);
}

function resetView() {
  if (!home) return;
  camera.position.copy(home.pos);
  controls.target.copy(home.target);
  controls.update();
  swayT = 0; swayOff.set(0, 0, 0);
}

// ---------- lights ----------
// Coloured point lights you can add, recolour, delete and drag around the scene.
const LIGHT_COLORS = ['#ffb347', '#6ec6ff', '#ff6b9d', '#9dff8a', '#c79bff', '#fff2cc', '#ff7043', '#40e0d0'];
const lights = []; // {color, strength, gizmo}
const gizmoGeo = new THREE.SphereGeometry(1, 20, 14);
let selected = -1;

function syncLights() {
  uniforms.uLCount.value = lights.length;
  uniforms.uLRange.value = sceneScale * 0.55;
  const c = new THREE.Color();
  lights.forEach((l, i) => {
    uniforms.uLPos.value[i].copy(l.gizmo.position);
    c.set(l.color);
    uniforms.uLCol.value[i].set(c.r, c.g, c.b).multiplyScalar(l.strength * 3);
    l.gizmo.material.color.set(l.color);
    l.gizmo.scale.setScalar(sceneScale * (i === selected ? 0.022 : 0.017));
    l.gizmo.children[0].visible = i === selected;
  });
}

function addLight() {
  if (lights.length >= 8) return;
  const color = LIGHT_COLORS[lights.length % LIGHT_COLORS.length];
  const gizmo = new THREE.Mesh(gizmoGeo, new THREE.MeshBasicMaterial({ color, depthTest: false, transparent: true }));
  const ring = new THREE.Mesh(new THREE.SphereGeometry(1.6, 20, 14),
    new THREE.MeshBasicMaterial({ color: 0xffffff, wireframe: true, depthTest: false, transparent: true, opacity: 0.35 }));
  ring.renderOrder = 10; gizmo.add(ring);
  gizmo.renderOrder = 11;
  // drop it a little in front of the viewer, each new one offset so they do not stack
  const dir = new THREE.Vector3(); camera.getWorldDirection(dir);
  const side = new THREE.Vector3().crossVectors(dir, camera.up).normalize();
  gizmo.position.copy(camera.position).addScaledVector(dir, sceneScale * 0.75)
    .addScaledVector(side, sceneScale * 0.18 * ((lights.length % 3) - 1)).addScaledVector(camera.up, sceneScale * 0.12);
  scene.add(gizmo);
  lights.push({ color, strength: 1, gizmo });
  selected = lights.length - 1;
  if (P.relight < 0.05) { P.relight = 0.85; $('relight').value = 0.85; } // otherwise the new light would do nothing
  swaying = false;
  drawLights(); applyView();
}

function removeLight(i) {
  const [l] = lights.splice(i, 1);
  scene.remove(l.gizmo); l.gizmo.material.dispose();
  selected = Math.min(selected, lights.length - 1);
  drawLights(); applyView();
}

function drawLights() {
  const root = $('lights');
  root.innerHTML = '';
  lights.forEach((l, i) => {
    const row = document.createElement('div');
    row.className = 'light' + (i === selected ? ' sel' : '');
    row.innerHTML = `<input type="color" value="${l.color}" title="Colour">
      <input type="range" min="0" max="3" step="0.05" value="${l.strength}" title="Strength">
      <button title="Delete light">×</button>`;
    const [col, str, del] = row.children;
    col.addEventListener('input', () => { l.color = col.value; syncLights(); });
    str.addEventListener('input', () => { l.strength = +str.value; syncLights(); });
    del.addEventListener('click', e => { e.stopPropagation(); removeLight(i); });
    row.addEventListener('pointerdown', () => { if (selected !== i) { selected = i; syncLights(); attachGizmo();
      root.querySelectorAll('.light').forEach((r, j) => r.classList.toggle('sel', j === i)); } });
    root.append(row);
  });
  attachGizmo();
  $('addLight').disabled = lights.length >= 8;
  $('lightHint').style.display = lights.length ? 'block' : 'none';
}
$('addLight').addEventListener('click', addLight);

// Move gizmo: red/green/blue arrows slide the selected light along one axis,
// the small squares slide it on a plane, the centre moves it freely.
const gizmo3d = new TransformControls(camera, canvas);
gizmo3d.setMode('translate');
gizmo3d.setSize(0.8);
scene.add(gizmo3d.getHelper());
// keep one arrowhead per axis: drop the mirrored ones on the opposite side
{
  const t = gizmo3d._gizmo.gizmo.translate, drop = [];
  for (const m of t.children) {
    if (!m.isMesh || !['X', 'Y', 'Z'].includes(m.name)) continue;
    m.geometry.computeBoundingBox();
    const c = m.geometry.boundingBox.getCenter(new THREE.Vector3());
    if (c[m.name.toLowerCase()] < -0.01) drop.push(m);
  }
  drop.forEach(m => t.remove(m));
}
gizmo3d.addEventListener('dragging-changed', e => { controls.enabled = !e.value; interacting = e.value; });
gizmo3d.addEventListener('change', () => { if (gizmo3d.object) syncLights(); });
function attachGizmo() {
  if (selected >= 0 && lights[selected]) gizmo3d.attach(lights[selected].gizmo); else gizmo3d.detach();
}

// clicking a light's dot in the view selects it and moves the gizmo onto it
const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
function pick(e) {
  const r = canvas.getBoundingClientRect();
  ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
  ray.setFromCamera(ndc, camera);
  let best = -1, bestD = Infinity;
  lights.forEach((l, i) => {
    const d = ray.ray.distanceToPoint(l.gizmo.position), reach = l.gizmo.scale.x * 2.2;
    if (d < reach && d < bestD) { best = i; bestD = d; }
  });
  return best;
}
canvas.addEventListener('pointerdown', e => {
  if (e.button !== 0) return;
  const i = pick(e);
  if (i < 0 || i === selected) return; // the selected light is handled by its gizmo
  e.stopImmediatePropagation(); e.preventDefault();
  selected = i; swaying = false;
  drawLights(); syncLights();
}, true);

// ---------- play: basketballs, glowing balls, paintballs, flashlight ----------
// B / G / P throw one where the pointer is aiming (or straight ahead). The buttons
// arm the mouse instead: click, or hold, in the scene to throw along that ray.
let clock = 0;
const paint = createPaint(scene, uniforms);
const balls = createBalls(scene, { onPaint: (p, n, rgb, vIn, unit) => paint.add(p, n, rgb, vIn, unit, clock) });
window.__balls = balls; window.__u = uniforms; window.__paint = paint;
const KINDS = { basket: ['throwBasket', 'Basketballs', 'B'], glow: ['throwGlow', 'Glow balls', 'G'], paint: ['throwPaint', 'Paintballs', 'P'] };
let aimKind = null, fireTimer = 0, flashOn = false, darkBefore = null;
const pointerNdc = new THREE.Vector2(0, 0);
let pointerOver = false;
const setPointer = e => {
  const r = canvas.getBoundingClientRect();
  pointerNdc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
  pointerOver = true;
};
canvas.addEventListener('pointermove', setPointer);
canvas.addEventListener('pointerleave', () => { pointerOver = false; });

function setDark(v) {
  P.dark = v; $('dark').value = v;
  uniforms.uDark.value = v;
  balls.setAmbient(1 - 0.93 * v);
  renderer.setClearColor(new THREE.Color(0x0d0f12).multiplyScalar(1 - 0.9 * v));
}
// glowing balls and the flashlight only read well in a dim room: dim it for
// them, and put it back when they are gone
function autoDark(v) { if (P.dark < v - 0.2) { if (darkBefore === null) darkBefore = P.dark; setDark(v); } }
function restoreDark() { if (darkBefore !== null && !flashOn && !balls.glowCount) { setDark(darkBefore); darkBefore = null; } }
$('dark').addEventListener('input', e => { darkBefore = null; setDark(+e.target.value); });

const throwRay = new THREE.Raycaster();
function throwBall(kind) {
  if (!home) return;
  throwRay.setFromCamera(pointerOver ? pointerNdc : new THREE.Vector2(0, 0), camera);
  balls.throwBall(camera.position, throwRay.ray.direction, kind);
  if (kind === 'glow') autoDark(0.75);
}
function setAim(kind) {
  aimKind = kind; clearInterval(fireTimer);
  for (const k in KINDS) {
    const [id, label, key] = KINDS[k];
    $(id).classList.toggle('on', k === kind);
    $(id).textContent = `${label} · ${key}`;
  }
  $('playHint').textContent = kind
    ? 'Click or hold in the scene to throw. Esc to stop.'
    : 'Press the key to throw one where the pointer is aiming, or pick a button and click in the scene.';
  canvas.style.cursor = kind ? 'crosshair' : '';
}
for (const k in KINDS) $(KINDS[k][0]).addEventListener('click', () => setAim(aimKind === k ? null : k));
function setFlash(on) {
  flashOn = on;
  $('flash').classList.toggle('on', on);
  if (on) autoDark(0.9); else restoreDark();
}
$('flash').addEventListener('click', () => setFlash(!flashOn));
$('clearBalls').addEventListener('click', () => { balls.clear(); restoreDark(); });
$('clearPaint').addEventListener('click', () => paint.clear());
canvas.addEventListener('pointerdown', e => {
  if (!aimKind || e.button !== 0) return;
  e.stopImmediatePropagation(); e.preventDefault();
  setPointer(e);
  const kind = aimKind;
  throwBall(kind);
  clearInterval(fireTimer);
  fireTimer = setInterval(() => throwBall(kind), kind === 'paint' ? 90 : 170);
}, true);
addEventListener('pointerup', () => clearInterval(fireTimer));
addEventListener('blur', () => clearInterval(fireTimer));
addEventListener('keydown', e => {
  if (/INPUT|SELECT|TEXTAREA/.test(e.target.tagName) || e.metaKey || e.ctrlKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k === 'b') throwBall('basket');
  else if (k === 'g') throwBall('glow');
  else if (k === 'p') throwBall('paint');
  else if (k === 'f' && !e.repeat) setFlash(!flashOn);
  else if (k === 'escape' && aimKind) setAim(null);
});
// the flashlight is held a little to the right of and below the camera, so the
// shadows it throws are visible, and it points where the pointer is
const flashSpot = new THREE.SpotLight(0xfff0d2, 0, 0, 0.3, 0.5, 0); // lights the balls; the scene shader does its own
scene.add(flashSpot, flashSpot.target);
const flashDir = new THREE.Vector3(0, 0, -1), flashRay = new THREE.Raycaster();
let flashAmt = 0;
function updateFlash(dt) {
  flashAmt += ((flashOn ? 1 : 0) - flashAmt) * Math.min(1, dt * 10);
  uniforms.uFlashOn.value = flashAmt < 0.003 ? 0 : flashAmt * (0.97 + 0.03 * Math.sin(clock * 37));
  flashSpot.intensity = 6 * flashAmt;
  if (!uniforms.uFlashOn.value) return;
  const u = balls.unit;
  flashRay.setFromCamera(pointerOver ? pointerNdc : new THREE.Vector2(0, 0), camera);
  flashDir.lerp(flashRay.ray.direction, Math.min(1, dt * 14)).normalize();
  camera.getWorldDirection(fwd);
  right.crossVectors(fwd, camera.up).normalize();
  const pos = uniforms.uFlashPos.value.copy(camera.position).addScaledVector(right, 0.22 * u).addScaledVector(camera.up, -0.16 * u);
  uniforms.uFlashDir.value.copy(flashDir);
  flashSpot.position.copy(pos);
  flashSpot.target.position.copy(pos).add(flashDir);
}

// ---------- animation ----------
let swaying = true, swayT = 0, last = performance.now(), shownCount = 0;
let interacting = false, swayAmt = 0;
const swayOff = new THREE.Vector3(), swayUp = new THREE.Vector3();
controls.addEventListener('start', () => { interacting = true; });
controls.addEventListener('end', () => { interacting = false; });
const keys = new Set();
addEventListener('keydown', e => { if (!/INPUT|SELECT/.test(e.target.tagName)) keys.add(e.key.toLowerCase()); });
addEventListener('keyup', e => keys.delete(e.key.toLowerCase()));
const fwd = new THREE.Vector3(), right = new THREE.Vector3(), move = new THREE.Vector3();

function frame(now) {
  const dt = Math.min(0.05, (now - last) / 1000); last = now;
  if (!window.__manual) tick(dt);
  requestAnimationFrame(frame);
}
function tick(dt) {
  if (keys.size && home) {
    camera.getWorldDirection(fwd);
    right.crossVectors(fwd, camera.up).normalize();
    move.set(0, 0, 0);
    if (keys.has('w')) move.add(fwd);
    if (keys.has('s')) move.sub(fwd);
    if (keys.has('d')) move.add(right);
    if (keys.has('a')) move.sub(right);
    if (keys.has('e')) move.y += 1;
    if (keys.has('q')) move.y -= 1;
    if (move.lengthSq()) {
      move.normalize().multiplyScalar(sceneScale * 0.6 * dt);
      camera.position.add(move); controls.target.add(move); swaying = false;
    }
  }
  // Sway is a small offset laid on top of wherever the user has put the camera,
  // so it carries on after orbiting, panning, zooming or flying. It eases out
  // while the mouse is held and back in on release.
  camera.position.sub(swayOff);
  controls.update();
  swayAmt += ((P.sway && !interacting ? 1 : 0) - swayAmt) * Math.min(1, dt * 3);
  if (swayAmt > 0.001 && home) {
    swayT += dt * P.swaySpeed;
    const r = camera.position.distanceTo(controls.target) * P.swayAmt * swayTame;
    camera.getWorldDirection(fwd);
    right.crossVectors(fwd, camera.up).normalize();
    swayUp.crossVectors(right, fwd);
    swayOff.copy(right).multiplyScalar(Math.sin(swayT * 0.7) * 0.16 * r * swayAmt)
      .addScaledVector(swayUp, Math.sin(swayT * 0.45) * 0.05 * r * swayAmt);
  } else swayOff.set(0, 0, 0);
  camera.position.add(swayOff);
  camera.lookAt(controls.target);
  clock += dt; uniforms.uTime.value = clock;
  balls.step(dt);
  paint.step(dt, balls.unit);
  uniforms.uBallCount.value = balls.fill(uniforms.uBalls.value);
  uniforms.uGlowCount.value = balls.fillGlow(uniforms.uGlowPos.value, uniforms.uGlowCol.value);
  updateFlash(dt);
  const inPlay = balls.count;
  if (inPlay !== shownCount) { shownCount = inPlay; $('ballCount').textContent = inPlay ? `${inPlay} in play` : ''; if (!inPlay) restoreDark(); }
  renderer.render(scene, camera);
}
// Hooks for scripted recording: set window.__manual and call tick(dt) to render
// one frame at a time at any size, independent of the display.
window.__demo = {
  THREE, P, uniforms, camera, controls, lights, renderer, canvas, balls, paint,
  tick, applyView, addLight, get sway() { return { off: swayOff.length(), tame: swayTame, t: swayT }; }, removeLight, syncLights, setDark, setFlash, loadSample, resetView, maps, addFiles,
  get est() { return EST; }, get gen() { return GEN; }, get layers() { return layers; },
  select(i) { selected = i; drawLights(); syncLights(); },
  point(x, y) { pointerNdc.set(x, y); pointerOver = true; },
  setCam(pos, target) { camera.position.copy(pos).add(swayOff); controls.target.copy(target); },
  size(w, h) {
    renderer.setPixelRatio(1); renderer.setSize(w, h, false);
    camera.aspect = w / h; camera.updateProjectionMatrix();
    uniforms.uPxPerUnit.value = h / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2));
  },
  get scale() { return sceneScale; }, get home() { return home; },
};

// ---------- maps in and out ----------
function setMap(type, img, url, extra) {
  if (maps[type] && maps[type].url.startsWith('blob:')) URL.revokeObjectURL(maps[type].url);
  maps[type] = img ? { img, url, ...extra } : null;
  drawSlots();
}

// Name used for the exported file: the sample's folder, or "scene" for uploads.
let sceneName = 'scene';
// Bumped whenever the set of maps is replaced, so a sample that is still
// downloading cannot land on top of pictures uploaded in the meantime.
let loadToken = 0;
// What the last upload was sorted into, shown under the slots.
let uploadNote = '';

// Uploads apply at once: every file is read, sorted into its slot and the
// scene rebuilt. `forced` is the slot it was dropped on or picked for.
async function addFiles(files, forced) {
  const imgs = [...files].filter(f => f.type.startsWith('image/'));
  if (!imgs.length) return;
  const token = ++loadToken;
  const read = [];
  let failed = 0;
  for (const file of imgs) {
    const url = URL.createObjectURL(file);
    try {
      const img = await loadImage(url);
      read.push({ img, url, name: file.name || 'image', type: forced || sortFile(img, file.name) });
    } catch { URL.revokeObjectURL(url); failed++; }
  }
  if (token !== loadToken) { read.forEach(r => URL.revokeObjectURL(r.url)); return; }
  if (!read.length) { uploadNote = `이미지 ${failed}개를 읽지 못했습니다.`; drawNote(); return; }
  // A file called "background…" or "bg…" is sorted by its name as the emptied
  // background. That only holds next to the picture it was emptied from; a
  // background picture of some other view is a scene of its own, so it goes
  // in as the picture (and a depth map named after it as the scene's depth).
  if (!forced && !read.some(r => r.type === 'color')) {
    const bg = read.find(r => r.type === 'background');
    if (bg && !(maps.color && sameView(bg.img, maps.color.img))) {
      const hasDepth = read.some(r => r.type === 'depth');
      for (const r of read) {
        if (r === bg) r.type = 'color';
        else if (r.type === 'bgdepth' && !hasDepth) r.type = 'depth';
      }
    }
  }
  const hadAny = TYPES.some(t => maps[t]);
  // A new picture that was not aimed at one slot starts a new scene: maps left
  // over from the scene before it would bend the new picture into the old shape.
  const fresh = !forced && P.fresh && hadAny && read.some(r => r.type === 'color');
  const taken = new Set();
  for (const r of read) {
    // two files guessed as the same kind in one drop: put the second in a free slot
    if (!forced && taken.has(r.type)) {
      if (r.type === 'color') r.type = 'background';        // second picture: the emptied scene
      else if (r.type === 'depth') r.type = 'bgdepth';      // second depth map: depth of the emptied scene
      else r.type = TYPES.find(t => !taken.has(t) && (fresh || !maps[t])) || r.type;
    }
    taken.add(r.type);
  }
  if (fresh) { dropDepthJob(); for (const t of TYPES) if (!taken.has(t)) setMap(t, null); }
  // a depth map estimated from the picture being replaced says nothing about the new one
  for (const s in EST) {
    const from = EST[s].from;
    if (taken.has(from) || taken.has(s)) dropDepthJob(s);
    if (taken.has(from) && !taken.has(s) && maps[s] && maps[s].auto) setMap(s, null);
  }
  // nor does a background generated from it; and one brought along replaces it
  if (taken.has('color') || taken.has('background')) {
    dropGen(); GEN.made = null;
    if (taken.has('color') && !taken.has('background')) dropMade(taken.has('bgdepth'));
  }
  for (const r of read) setMap(r.type, r.img, r.url);
  document.querySelectorAll('#samples button').forEach(x => x.classList.remove('on'));
  if (fresh || !hadAny) sceneName = 'scene';
  uploadNote = read.map(r => `${r.name} → ${LABEL[r.type]}`).join(' · ')
    + (fresh ? ' · 새 장면으로 시작' : '') + (failed ? ` · ${failed}개는 읽지 못함` : '');
  // a new picture or depth map is a new scene: go back to the starting view
  build(hadAny && !taken.has('color') && !taken.has('depth'));
  // No depth map came with the picture or with the emptied background: estimate it.
  fillMissing();
}

// ---------- depth for a picture that has none ----------
// Runs the depth model on the picture in the Color slot and puts the result in
// the Depth slot; the same for the emptied background and its depth. The scene
// shows as a flat sheet until its depth arrives.
// pending: the picture being worked on, so the same one is not queued twice.
// job: counts requests, so that only the latest one may show progress or deliver.
const EST = {
  depth: { from: 'color', what: 'Depth', pending: null, job: 0, note: '', text: '' },
  bgdepth: { from: 'background', what: 'Background depth', pending: null, job: 0, note: '', text: '' },
};
async function makeDepth(slot = 'depth') {
  const e = EST[slot], src = maps[e.from];
  if (!src) return;
  const job = ++e.job;
  const live = () => job === e.job && maps[e.from] === src;
  e.pending = src; e.note = '';
  const busy = text => { if (!live()) return; e.text = text; drawNote(); };
  busy(`${e.what} 생성 준비 중…`);
  try {
    const r = await estimateDepth(src.img, P.depthSize, (stage, v, made, runs) => busy(
      stage === 'load' ? `깊이 모델 불러오는 중… ${Math.round(v * 100)}%`
        : stage === 'start' ? '깊이 모델 준비 중…'
          : `${e.what} 생성 중…` + (runs > 1 ? ` ${Math.min(runs, made + 1)}/${runs}` : '')), live, P.depthTiles);
    if (!live()) return; // the picture changed, or a newer request replaced this one
    const extra = { auto: true, field: r.field };
    // The background's estimate is matched to the scene through the model's
    // estimate for the scene picture. A scene whose depth map was brought
    // along has none yet, so it is made here.
    const pic = maps.color;
    if (slot === 'bgdepth' && pic && !(maps.depth && maps.depth.field) && EST.depth.pending !== pic) {
      const sr = await estimateDepth(pic.img, P.depthSize, () => {}, live, P.depthTiles);
      if (!live()) return;
      extra.scene = { of: pic, field: sr.field };
    }
    const url = URL.createObjectURL(r.blob);
    const img = await loadImage(url);
    if (!live()) { URL.revokeObjectURL(url); return; }
    setMap(slot, img, url, extra);
    // the estimate is inverse depth, so it is read with the matching gray curve
    if (slot === 'depth') { P.curve = 'inverse'; $('curve').value = 'inverse'; }
    e.note = `${e.what} 자동 생성 · ${r.modelW}×${r.modelH} 추정${r.tiles > 1 ? ` (타일 ${r.tiles}×${r.tiles})` : ''} · ${(r.ms / 1000).toFixed(1)}초`;
    e.pending = null;
    build(slot !== 'depth'); // a new scene depth starts from the photo's view; a background keeps the view
    startGen();
  } catch (err) {
    if ((err && err.cancelled) || !live()) return;
    console.error(err);
    e.note = `${e.what} 자동 생성 실패: ` + (err && err.message ? err.message : err);
    e.pending = null;
    drawNote();
  }
}
// Called whenever maps are replaced: drop the estimate in flight, for one slot or both.
function dropDepthJob(slot) {
  for (const s of slot ? [slot] : Object.keys(EST)) { const e = EST[s]; e.job++; e.pending = null; e.note = ''; }
  if (!slot) dropGen();
  showBusy();
}

// ---------- an emptied background for a picture that has none ----------
// In this order: who stands in front is cut out of the picture alone; the
// scene's depth adds what they hold; the picture is painted in behind them;
// and the result goes in the Background slot, where its depth is estimated
// like any other background's. A picture with nobody in it gets the objects
// picked out of its depth cut instead.
// pending: the picture being worked on. made: the picture that is dealt with
// (a background was made for it, or there was nothing to cut, or the made one
// was removed by hand), so it is not made again unasked.
const GEN = { job: 0, pending: null, made: null, text: '', note: '', wake: null };
let SCENE = null; // what the last build was made from, for the step that waits for the depth
function dropGen() {
  GEN.job++; GEN.pending = null; GEN.text = ''; GEN.note = '';
  if (GEN.wake) GEN.wake();
}
// Take a generated background out again, with the depth estimated for it.
function dropMade(keepDepth) {
  if (!(maps.background && maps.background.gen)) return false;
  setMap('background', null);
  dropDepthJob('bgdepth');
  if (!keepDepth && maps.bgdepth && maps.bgdepth.auto) setMap('bgdepth', null);
  return true;
}
function startGen() {
  const src = maps.color;
  if (!P.genBg || !src || maps.background || GEN.pending === src || GEN.made === src) return;
  makeBackground();
}
// Resolves with the scene once it has been built from a depth map; with null
// when this job is no longer wanted, or no depth is there or on its way.
function sceneWithDepth(src, live) {
  return new Promise(resolve => {
    const check = () => {
      if (!live()) resolve(null);
      else if (SCENE && SCENE.of === src && SCENE.has) resolve(SCENE);
      else if (!maps.depth && EST.depth.pending !== src) resolve(null);
      else return false;
      return true;
    };
    if (!check()) GEN.wake = () => { if (check()) GEN.wake = null; };
  });
}
// What the depth says is standing in front, as a mask to cut along: the loose
// reading (things that run off the picture's edge too). When that takes in too
// much of the picture, the largest patches are left out (they are the room
// itself, more likely than a thing in it) until the rest fits; the thin things
// stay. `reduced` says that happened.
const MOST_CUT = 0.4;
function standing(sc) {
  const o = sc && sc.objs;
  if (!o || !o.looseCount) return null;
  const n = o.loose.length, order = [];
  for (let k = 1; k <= o.looseCount; k++) order.push(k);
  order.sort((x, y) => o.looseSizes[x] - o.looseSizes[y]);
  const keep = new Uint8Array(o.looseCount + 1);
  let total = 0, kept = 0;
  for (const k of order) {
    if (total + o.looseSizes[k] > n * MOST_CUT) break;
    total += o.looseSizes[k]; keep[k] = 1; kept++;
  }
  if (!kept) return null;
  const mask = new Uint8Array(n);
  for (let p = 0; p < n; p++) if (keep[o.loose[p]]) mask[p] = 1;
  return { mask, reduced: kept < o.looseCount };
}

async function makeBackground() {
  const src = maps.color;
  if (!src || (maps.background && !maps.background.gen)) return;
  const job = ++GEN.job;
  const live = () => job === GEN.job && maps.color === src;
  GEN.pending = src; GEN.note = '';
  const busy = text => { if (!live()) return; GEN.text = text; drawNote(); };
  const say = what => (stage, v) => busy(stage === 'load' ? `${what} 모델 불러오는 중… ${Math.round(v * 100)}%`
    : stage === 'start' ? `${what} 모델 준비 중…` : `${what} 중…`);
  busy('피사체 분리 준비 중…');
  try {
    // 1: the person, from the picture alone (ahead of the depth estimate)
    const m = await inTurn(live, async () => src.person || (src.person = await findPerson(src.img, say('피사체 분리'))));
    if (!live()) return;
    const person = m.cover >= NOBODY && m.cover <= CROWDED;
    let ms = m.ms;
    // 2: the scene's depth, if there is one or one is on its way
    busy('');
    const sc = await sceneWithDepth(src, live);
    if (!live()) return;
    let mask, mw, mh, held = 0;
    const stood = standing(sc);
    if (person && sc && sc.objs) {
      const w = withHeld(resizeMask(m.alpha, m.w, m.h, sc.W, sc.H), sc.objs.parts, sc.L, sc.W, sc.H, sc.T);
      mask = w.mask; mw = sc.W; mh = sc.H; held = w.added;
      // and the things standing about, picked out of the depth, are cut along with the person
      if (stood) { const things = grow(stood.mask, sc.W, sc.H, 2); for (let p = 0; p < mask.length; p++) if (things[p]) mask[p] = 1; }
    } else if (person) { mask = m.alpha; mw = m.w; mh = m.h; }
    else if (!sc) { GEN.pending = null; drawNote(); return; } // nobody, and no depth to go by yet
    else if (!stood) {
      GEN.made = src; GEN.pending = null;
      GEN.note = 'Background 생성: 앞에 선 인물이나 물체를 찾지 못해 건너뜀';
      drawNote(); return;
    } else { mask = grow(stood.mask, sc.W, sc.H, 2); mw = sc.W; mh = sc.H; }
    // 3: the picture painted in behind them
    const made = await inTurn(live, () => paintOut(src.img, mask, mw, mh, say('배경 생성')));
    if (!live()) return;
    made.kind = person ? 'person' : 'depth';
    ms += made.ms;
    const url = URL.createObjectURL(made.blob);
    const img = await loadImage(url);
    if (!live() || (maps.background && !maps.background.gen)) { URL.revokeObjectURL(url); return; }
    dropDepthJob('bgdepth');
    if (maps.bgdepth && maps.bgdepth.auto) setMap('bgdepth', null);
    setMap('background', img, url, { auto: true, gen: { of: src, cut: made.cut, kind: made.kind } });
    GEN.made = src; GEN.pending = null; GEN.text = '';
    GEN.note = `Background 자동 생성 · ${made.kind === 'person' ? '인물·물체' : 'Depth로 고른 물체'} 분리 ${Math.round(made.cover * 100)}%${held > 0.0005 ? ` (들고 있는 것 ${(held * 100).toFixed(1)}% 포함)` : ''}${stood && stood.reduced ? ' · 너무 넓어 큰 덩어리는 제외' : ''} · ${(ms / 1000).toFixed(1)}초`;
    build(true);
    fillMissing();
  } catch (err) {
    if ((err && err.cancelled) || !live()) return;
    console.error(err);
    GEN.note = 'Background 자동 생성 실패: ' + (err && err.message ? err.message : err);
    GEN.made = src; GEN.pending = null;
    drawNote();
  }
}

// Estimate whatever is missing and not already on its way.
function fillMissing() {
  startGen();
  if (!P.autoDepth) return;
  for (const s in EST) {
    const src = maps[EST[s].from];
    if (src && !maps[s] && EST[s].pending !== src) makeDepth(s);
  }
  // An estimated background depth is matched to the scene through the model's
  // estimate for the scene picture. When the scene's depth map or picture has
  // been replaced since, that estimate is gone or is of another picture: redo it.
  const bd = maps.bgdepth;
  if (bd && bd.auto && maps.background && maps.color && maps.depth && !maps.depth.field
    && !(bd.scene && bd.scene.of === maps.color) && EST.bgdepth.pending !== maps.background) makeDepth('bgdepth');
}
// The pill over the view: what is being estimated right now.
function showBusy() {
  let text = GEN.pending && GEN.pending === maps.color ? GEN.text : '';
  for (const s in EST) { const e = EST[s]; if (!text && e.pending && e.pending === maps[e.from]) text = e.text; }
  $('busy').textContent = text; $('busy').style.display = text ? 'block' : 'none';
}

// classify() believes a file name before it looks at the pixels, and guesses
// "segments" for anything mostly black. Pictures break both: a render called
// "…depth_of_field…" or "…mask…" is not a map, and neither is a night scene.
// A picture gives itself away by not being flat: next-door pixels are almost
// never exactly equal, while a segment map is made of flat patches.
const PICTURE_FLATNESS = 0.46; // measured on the samples: pictures, even darkened to 10%, ≤ 0.39; segment maps ≥ 0.53
function flatness(img) {
  const n = 64, d = rasterize(img, n, n, false);
  let same = 0;
  for (let y = 0; y < n; y++) for (let x = 0; x < n - 1; x++) {
    const i = (y * n + x) * 4;
    if (d[i] === d[i + 4] && d[i + 1] === d[i + 5] && d[i + 2] === d[i + 6]) same++;
  }
  return same / (n * (n - 1));
}
function sortFile(img, name) {
  const byName = classify(img, name);
  if (byName === 'color' || byName === 'background') return byName;
  const byPixels = classify(img, '');
  const picture = (byPixels === 'color' || byPixels === 'segments') && flatness(img) < PICTURE_FLATNESS;
  if (!picture) return byName;
  return byName === 'bgdepth' ? 'background' : 'color';
}

// Do two pictures show the same view? The emptied background matches its scene
// everywhere except behind the foreground objects; an unrelated picture does not.
function sameView(a, b) {
  const ra = a.naturalWidth / a.naturalHeight, rb = b.naturalWidth / b.naturalHeight;
  if (Math.abs(ra / rb - 1) > 0.03) return false;
  const n = 48, da = rasterize(a, n, n, true), db = rasterize(b, n, n, true);
  let close = 0;
  for (let i = 0; i < da.length; i += 4) {
    if (Math.abs(da[i] - db[i]) + Math.abs(da[i + 1] - db[i + 1]) + Math.abs(da[i + 2] - db[i + 2]) < 30) close++;
  }
  // measured on the twelve samples: a scene and its emptied background agree on
  // 41–95% of these pixels, two different scenes on at most 15%
  return close / (n * n) > 0.28;
}

function clearMaps() {
  loadToken++; dropDepthJob();
  for (const t of TYPES) setMap(t, null);
  document.querySelectorAll('#samples button').forEach(x => x.classList.remove('on'));
  sceneName = 'scene'; uploadNote = '';
  build(false);
}

// Samples are fetched as blobs and shown through object URLs, so reading
// their pixels back never depends on how the host serves the files.
async function loadSample(dir) {
  const token = ++loadToken;
  $('stats').textContent = 'Loading sample…';
  const loaded = await Promise.all((SAMPLE_MAPS[dir] || TYPES).map(async t => {
    let url = '';
    try {
      const res = await fetch(`samples/${dir}/${SAMPLE_FILES[t]}`);
      if (!res.ok) return null;
      url = URL.createObjectURL(await res.blob());
      return { t, img: await loadImage(url), url };
    } catch { if (url) URL.revokeObjectURL(url); return null; }
  }));
  if (token !== loadToken) { loaded.forEach(m => m && URL.revokeObjectURL(m.url)); return; }
  dropDepthJob();
  for (const t of TYPES) setMap(t, null);
  for (const m of loaded) if (m) setMap(m.t, m.img, m.url);
  sceneName = dir; uploadNote = '';
  if (!loaded.some(m => m)) { build(false); $('stats').textContent = 'Could not load this sample.'; return; }
  build(false);
}

// One line under the slots: what the last upload became, and what is missing.
function drawNote() {
  const lines = [];
  if (uploadNote) lines.push(uploadNote);
  for (const s in EST) if (EST[s].note) lines.push(EST[s].note);
  if (GEN.note) lines.push(GEN.note);
  if (maps.color && !maps.depth) lines.push(EST.depth.pending === maps.color
    ? 'Depth 맵을 만드는 중입니다. 끝나면 바로 입체가 됩니다.'
    : 'Depth 맵이 없어 평면으로 보입니다. Depth 맵을 올리거나 아래 "Depth 자동 생성"을 누르세요.');
  else if (maps.depth && !maps.color) lines.push('Color 그림이 없어 Depth 맵 색으로 칠했습니다.');
  if (maps.background && !maps.bgdepth) lines.push(EST.bgdepth.pending === maps.background
    ? 'Background depth를 만드는 중입니다. 끝나면 물체 뒤가 채워집니다.'
    : 'Background depth가 없어 배경 채움을 쓰지 않습니다. 맵을 올리거나 아래 "Depth 자동 생성"을 누르세요.');
  $('mapNote').textContent = lines.join('\n');
  showBusy();
}

function drawSlots() {
  const root = $('slots');
  root.innerHTML = '';
  for (const t of TYPES) {
    const el = document.createElement('div');
    // a slot no map was given for shows the one worked out from the depth, if there is one
    const worked = !maps[t] && !!WORKED[t] && WORKED[t].on;
    const auto = worked || (maps[t] && maps[t].auto);
    el.className = 'slot' + (maps[t] || worked ? ' filled' : '');
    el.innerHTML = (maps[t] ? `<img src="${maps[t].url}" alt="">` : worked ? '' : '<span class="hint">Drop or click</span>')
      + `<span class="name">${LABEL[t]}</span>`
      + (auto ? '<span class="tag" title="이 앱이 만든 맵">auto</span>' : '')
      + (maps[t] || worked ? '<button class="x" title="Remove">×</button>' : '');
    if (worked) el.prepend(WORKED[t].thumb);
    el.addEventListener('click', e => {
      if (e.target.classList.contains('x')) {
        if (worked) { P[WORKED[t].opt] = false; $(WORKED[t].opt).checked = false; build(true); return; }
        if (t === 'color') { dropDepthJob('depth'); dropGen(); dropMade(); }
        if (t === 'background') { dropDepthJob('bgdepth'); if (maps.bgdepth && maps.bgdepth.auto) setMap('bgdepth', null); }
        if (EST[t]) EST[t].note = '';
        setMap(t, null); build(true);
        if (t === 'background') startGen(); // one brought along is gone: make one, unless the made one was just removed
        return;
      }
      pickFor = t; $('file').click();
    });
    el.addEventListener('dragover', e => { e.preventDefault(); el.classList.add('over'); });
    el.addEventListener('dragleave', () => el.classList.remove('over'));
    el.addEventListener('drop', e => {
      e.preventDefault(); e.stopPropagation(); document.body.classList.remove('dragging');
      addFiles(e.dataTransfer.files, t);
    });
    root.append(el);
  }
}
let pickFor = null;
$('file').addEventListener('change', e => { addFiles([...e.target.files], pickFor); e.target.value = ''; });
// The upload button takes any number of pictures and sorts them, like a drop.
$('upload').addEventListener('click', () => { pickFor = null; $('file').click(); });
$('clearMaps').addEventListener('click', clearMaps);
$('fresh').addEventListener('change', e => { P.fresh = e.target.checked; });
$('autoDepth').addEventListener('change', e => { P.autoDepth = e.target.checked; fillMissing(); });
for (const opt of ['autoNormals', 'autoSeg', 'autoBg']) $(opt).addEventListener('change', e => { P[opt] = e.target.checked; build(true); });
// Generating the background: off takes the generated one out again, on (and
// the button) makes one even for a picture whose generated one was removed.
function remake() {
  if (maps.background && !maps.background.gen) { GEN.note = '직접 넣은 Background 가 있어 생성하지 않습니다.'; drawNote(); return; }
  dropGen(); GEN.made = null;
  if (dropMade()) build(true);
  if (maps.color) makeBackground();
}
$('genBg').addEventListener('change', e => {
  P.genBg = e.target.checked;
  if (P.genBg) { if (!maps.background) { GEN.made = null; startGen(); } return; }
  dropGen();
  if (dropMade()) build(true);
});
$('makeBg').addEventListener('click', remake);
$('depthSize').addEventListener('change', e => {
  const [size, tiles] = e.target.value.split(':');
  P.depthSize = +size; P.depthTiles = +(tiles || 1);
  // redo the estimates at the new size, whether they are finished or still running
  for (const s in EST) {
    const src = maps[EST[s].from];
    if (src && ((maps[s] && maps[s].auto) || EST[s].pending === src)) makeDepth(s);
  }
});
// The button estimates the scene's depth again, and the background's too
// unless a background depth map was brought along.
$('makeDepth').addEventListener('click', () => {
  if (maps.color) makeDepth('depth');
  if (maps.background && (!maps.bgdepth || maps.bgdepth.auto)) makeDepth('bgdepth');
});
// Ctrl+V: a copied picture or screenshot goes through the same sorting.
addEventListener('paste', e => {
  const files = [...(e.clipboardData ? e.clipboardData.files : [])].filter(f => f.type.startsWith('image/'));
  if (!files.length) return;
  e.preventDefault();
  addFiles(files, null);
});

let dragDepth = 0;
addEventListener('dragenter', e => { e.preventDefault(); dragDepth++; document.body.classList.add('dragging'); });
addEventListener('dragleave', () => { if (--dragDepth <= 0) { dragDepth = 0; document.body.classList.remove('dragging'); } });
addEventListener('dragover', e => e.preventDefault());
addEventListener('drop', e => {
  e.preventDefault(); dragDepth = 0; document.body.classList.remove('dragging');
  addFiles(e.dataTransfer.files, null);
});

// ---------- controls ----------
for (const [name, dir] of Object.entries(SAMPLES)) {
  const b = document.createElement('button');
  b.textContent = name;
  b.addEventListener('click', () => {
    document.querySelectorAll('#samples button').forEach(x => x.classList.toggle('on', x === b));
    loadSample(dir);
  });
  $('samples').append(b);
}

function segmented(id, key, parse, rebuild) {
  $(id).addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    $(id).querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b));
    P[key] = parse(b.dataset.v);
    rebuild ? build(true) : applyView();
  });
}
// the view buttons sit in two rows (the scene's maps, then the material's) but are one choice
for (const id of ['mode', 'modeMat']) $(id).addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return;
  document.querySelectorAll('#mode button, #modeMat button').forEach(x => x.classList.toggle('on', x === b));
  P.mode = Number(b.dataset.v);
  applyView();
});
segmented('surface', 'surface', String, false);

let timer = 0;
function bind(id, key, parse, rebuild, label) {
  const el = $(id);
  const show = () => { if (label) $(label[0]).textContent = label[1](P[key]); };
  el.addEventListener(el.type === 'range' ? 'input' : 'change', () => {
    P[key] = el.type === 'checkbox' ? el.checked : parse(el.value);
    show();
    if (!rebuild) return applyView();
    clearTimeout(timer); timer = setTimeout(() => build(true), 60);
  });
  show();
}
bind('detail', 'detail', Number, true);
bind('psize', 'psize', Number, false);
bind('isolate', 'isolate', null, false);
bind('encoding', 'encoding', String, true);
bind('range', 'range', Number, true, ['rangeV', v => `1 : ${v}`]);
bind('curve', 'curve', String, true);
bind('fov', 'fov', Number, true, ['fovV', v => `${v}°`]);
bind('edge', 'edge', Number, true, ['edgeV', v => `${Math.round(v * 100)}%`]);
bind('smooth', 'smooth', Number, true);
bind('sky', 'sky', String, true);
bind('refine', 'refine', Number, true);
bind('showFg', 'showFg', null, false);
bind('shiftFix', 'shiftFix', null, true);
bind('relight', 'relight', Number, false);
bind('langle', 'langle', Number, false);
bind('sun', 'sun', Number, false);
bind('shadow', 'shadow', Number, false);
bind('spec', 'spec', Number, false);
$('sway').addEventListener('change', e => { P.sway = e.target.checked; });
const pct = v => `${Math.round(v * 100)}%`;
bind('swayAmt', 'swayAmt', Number, false, ['swayAmtV', pct]);
bind('swaySpeed', 'swaySpeed', Number, false, ['swaySpeedV', pct]);
bind('orbitLimit', 'orbitLimit', Number, false, ['orbitLimitV', v => v >= 180 ? '제한 없음' : `±${v}°`]);
bind('mouse', 'mouse', Number, false, ['mouseV', pct]);
bind('bump', 'bump', Number, false, ['bumpV', pct]);
bind('rough', 'rough', Number, false, ['roughV', pct]);
bind('metal', 'metal', Number, false, ['metalV', pct]);
bind('ao', 'ao', Number, false, ['aoV', pct]);
// The material only shows in relit light: turning it on with Relight at zero raises Relight.
$('pbr').addEventListener('change', e => {
  P.pbr = e.target.checked;
  if (P.pbr && P.relight < 0.05) { P.relight = 0.7; $('relight').value = 0.7; }
  applyView();
});
$('reset').addEventListener('click', resetView);

// ---------- GLB export ----------
// Writes the surfaces currently shown as one binary glTF: positions in the
// scene's own units (metres for Nano Banana 3 depth), normals, and the picture
// as vertex colours on an unlit material, so it opens looking like the photo.
// Lights, balls and paint are not part of it.
async function exportGlb() {
  const shown = layers.filter(l => l.role !== 'fg' || P.showFg);
  if (!shown.length) return;
  findSaver();
  const btn = $('exportGlb'), label = btn.textContent;
  btn.disabled = true; btn.textContent = 'Exporting…';
  try {
    const { GLTFExporter } = await import('three/addons/exporters/GLTFExporter.js');
    const root = new THREE.Group(); root.name = 'scene';
    const mat = new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide });
    const toLinear = new Float32Array(256);
    for (let i = 0; i < 256; i++) { const c = i / 255; toLinear[i] = c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; }
    for (const l of shown) {
      const src = l.surface.geometry, g = new THREE.BufferGeometry();
      g.setAttribute('position', src.attributes.position);
      g.setAttribute('normal', src.attributes.aNormal);
      const c8 = src.attributes.aColor.array, col = new Float32Array(c8.length); // glTF vertex colours are linear
      for (let i = 0; i < c8.length; i++) col[i] = toLinear[c8[i]];
      g.setAttribute('color', new THREE.BufferAttribute(col, 3));
      g.setIndex(src.index);
      const mesh = new THREE.Mesh(g, mat);
      mesh.name = l.role === 'bg' ? 'background' : l.role === 'fg' ? 'foreground' : l.role === 'fill' ? 'edge fill' : 'surface';
      root.add(mesh);
    }
    const glb = await new GLTFExporter().parseAsync(root, { binary: true });
    $('exportNote').textContent = await saveGlb(glb, sceneName);
  } catch (e) {
    console.error(e); $('exportNote').textContent = 'Export failed: ' + (e && e.message ? e.message : e);
  }
  btn.disabled = false; btn.textContent = label;
}
$('exportGlb').addEventListener('click', exportGlb);

// Inside a Claude artifact the page cannot start a download itself: files go
// through the platform's `downloads` capability, whose list of file types has
// no .glb, so the model is handed over inside a .zip. Anywhere else it is an
// ordinary .glb download.
const hostUse = () => (typeof window.claude === 'object' && window.claude && typeof window.claude.use === 'function' ? window.claude.use : null);
let saver = null; // resolves to the downloads namespace, or null when this view cannot save
// The host's script may arrive after this one: look again whenever asked.
function findSaver() {
  if (saver || !hostUse()) return saver;
  $('exportGlb').textContent = 'Export GLB (.zip)';
  saver = Promise.resolve().then(() => window.claude.use('downloads')).catch(() => null);
  saver.then(d => {
    if (d) return;
    $('exportGlb').disabled = true;
    $('exportNote').textContent = '이 보기에서는 파일 저장을 쓸 수 없습니다.';
  });
  return saver;
}
findSaver();
addEventListener('load', findSaver);
async function saveGlb(glb, name) {
  if (!findSaver()) {
    const url = URL.createObjectURL(new Blob([glb], { type: 'model/gltf-binary' }));
    const a = document.createElement('a');
    a.href = url; a.download = `${name}.glb`;
    document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
    return '';
  }
  const downloads = await saver;
  if (!downloads) return '이 보기에서는 파일 저장을 쓸 수 없습니다.';
  try {
    await downloads.save({ filename: `${name}.zip`, data: zipOne(`${name}.glb`, new Uint8Array(glb)) });
    return `${name}.zip 안에 ${name}.glb 가 들어 있습니다.`;
  } catch (e) {
    if (e && e.code === 'declined') return '';
    if (e && e.code === 'rate_limited') return '저장 창이 이미 열려 있습니다. 잠시 뒤 다시 눌러 주세요.';
    return '저장하지 못했습니다' + (e && e.code ? ` (${e.code})` : '') + '.';
  }
}

// A zip archive holding one file, stored without compression.
let crcTable = null;
function crc32(bytes) {
  if (!crcTable) {
    crcTable = new Uint32Array(256);
    for (let n = 0; n < 256; n++) {
      let c = n;
      for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
      crcTable[n] = c >>> 0;
    }
  }
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) c = crcTable[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}
function zipOne(name, bytes) {
  const nm = new TextEncoder().encode(name), crc = crc32(bytes), n = bytes.length;
  const d = new Date();
  const time = (d.getHours() << 11) | (d.getMinutes() << 5) | (d.getSeconds() >> 1);
  const date = ((d.getFullYear() - 1980) << 9) | ((d.getMonth() + 1) << 5) | d.getDate();
  const local = new DataView(new ArrayBuffer(30)), central = new DataView(new ArrayBuffer(46)), end = new DataView(new ArrayBuffer(22));
  local.setUint32(0, 0x04034b50, true); local.setUint16(4, 20, true); local.setUint16(6, 0x0800, true); // UTF-8 name
  local.setUint16(8, 0, true); local.setUint16(10, time, true); local.setUint16(12, date, true);
  local.setUint32(14, crc, true); local.setUint32(18, n, true); local.setUint32(22, n, true);
  local.setUint16(26, nm.length, true); local.setUint16(28, 0, true);
  central.setUint32(0, 0x02014b50, true); central.setUint16(4, 20, true); central.setUint16(6, 20, true);
  central.setUint16(8, 0x0800, true); central.setUint16(10, 0, true); central.setUint16(12, time, true); central.setUint16(14, date, true);
  central.setUint32(16, crc, true); central.setUint32(20, n, true); central.setUint32(24, n, true);
  central.setUint16(28, nm.length, true); central.setUint32(42, 0, true); // offset of the local header
  end.setUint32(0, 0x06054b50, true); end.setUint16(8, 1, true); end.setUint16(10, 1, true);
  end.setUint32(12, 46 + nm.length, true); end.setUint32(16, 30 + nm.length + n, true);
  return new Blob([local, nm, bytes, central, nm, end], { type: 'application/zip' });
}

drawSlots();
drawLights();
resize();
requestAnimationFrame(frame);
document.querySelector('#samples button').click();
