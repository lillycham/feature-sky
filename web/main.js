import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

// ---------- constants ----------
const R = 40;            // galaxy radius (world units)
const DZ = 60;           // distance between layers along the flight axis
const FLAT = 0.35;       // squash the UMAP's third axis so each layer is a thick disc
// Stellar spectral sequence (O/B blue-ice -> A/F celadon-ivory -> G/K solar gold -> M coral)
const SPECTRUM = [
  [214, 78, 72],
  [195, 68, 75],
  [160, 45, 73],
  [45, 76, 75],
  [28, 82, 69],
  [10, 74, 67],
];

const $ = id => document.getElementById(id);
const esc = s => s.replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const show = s => esc(s).replace(/\n/g, '↵');

// ---------- data ----------
const [layout, rawTraces, rawThreads] = await Promise.all([
  fetch('data/layout.json').then(r => r.json()),
  fetch('data/traces.json').then(r => r.ok ? r.json() : []).catch(() => []),
  fetch('data/threads.json').then(r => r.ok ? r.json() : []).catch(() => []),
]);
const traces = Array.isArray(rawTraces) ? rawTraces : [];
const threadRows = Array.isArray(rawThreads) ? rawThreads : [];
const hasTraces = traces.length > 0;
const itkMeta = layout.interptoolkit || null;
const NL = layout.layers.length;
const layerIndices = layout.layer_indices || layout.layers.map((L, i) => L.layer ?? i);
const layerNum = l => layerIndices[l];

if (layout.sae_summary) {
  const sub = document.querySelector('.brand-sub');
  if (sub) sub.textContent = layout.sae_summary;
}
if (layout.model) {
  const brand = document.querySelector('.brand');
  if (brand) brand.title = `${layout.model}: ${layout.sae_summary || 'SAE'} (layers ${layerIndices.join(', ')})`;
}
if (itkMeta?.back_url) {
  const grp = document.createElement('div');
  grp.className = 'ctl-group';
  grp.innerHTML = `<a href="${esc(itkMeta.back_url)}" style="color:var(--accent);text-decoration:none;font:500 11px/1 var(--mono);padding:4px 6px">← InterpToolkit</a>`;
  $('title')?.appendChild(grp);
}

function spectrumHSL(l) {
  const u = NL > 1 ? l / (NL - 1) : 0.5;
  const pos = u * (SPECTRUM.length - 1);
  const i0 = Math.floor(pos), i1 = Math.min(SPECTRUM.length - 1, Math.ceil(pos));
  const t = pos - i0;
  const a = SPECTRUM[i0], b = SPECTRUM[i1];
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}
const layerColor = l => {
  const [h, s, v] = spectrumHSL(l);
  return new THREE.Color().setHSL(h / 360, s / 100, v / 100);
};
const layerCss = (l, a = 1) => {
  const [h, s, v] = spectrumHSL(l);
  return `hsla(${h.toFixed(1)}, ${s.toFixed(1)}%, ${v.toFixed(1)}%, ${a})`;
};
const layerZ = l => -l * DZ;

const featCache = {};
async function examples(l) {
  if (!featCache[l]) featCache[l] = fetch(`data/features_L${layerNum(l)}.json`).then(r => r.json());
  return featCache[l];
}

// ---------- renderer / scene ----------
const renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
document.body.prepend(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x030509);
const midZ = -0.5 * (NL - 1) * DZ;
const spanScale = Math.sqrt(Math.max(1, (NL - 1) / 5));
const camera = new THREE.PerspectiveCamera(55, innerWidth / innerHeight, 0.1, Math.max(4000, NL * DZ * 6));
const HOME = { pos: new THREE.Vector3(150 * spanScale, 70 * spanScale, 80), target: new THREE.Vector3(0, 0, midZ) };
camera.position.copy(HOME.pos);

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.copy(HOME.target);
controls.enableDamping = true;
controls.dampingFactor = 0.06;

const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));
const bloom = new UnrealBloomPass(new THREE.Vector2(innerWidth, innerHeight), 0.72, 0.45, 0.22);
composer.addPass(bloom);
composer.addPass(new OutputPass());

// ---------- background dust & axial spine ----------
{
  const n = 4000, p = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const v = new THREE.Vector3().randomDirection().multiplyScalar(700 + Math.random() * 900);
    v.z += midZ;
    p.set([v.x, v.y, v.z], i * 3);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(p, 3));
  scene.add(new THREE.Points(g, new THREE.PointsMaterial({ color: 0x566480, size: 1.0, sizeAttenuation: false, transparent: true, opacity: 0.42 })));

  // Optical axis spine running through the center of all 6 layer planes
  const z0 = 24, z1 = layerZ(NL - 1) - 24;
  const spinePts = [new THREE.Vector3(0, 0, z0), new THREE.Vector3(0, 0, z1)];
  for (let z = 0; z >= layerZ(NL - 1); z -= 15) {
    const s = (z % DZ === 0) ? 2.2 : 0.8;
    spinePts.push(new THREE.Vector3(-s, 0, z), new THREE.Vector3(s, 0, z));
    spinePts.push(new THREE.Vector3(0, -s, z), new THREE.Vector3(0, s, z));
  }
  scene.add(new THREE.LineSegments(
    new THREE.BufferGeometry().setFromPoints(spinePts),
    new THREE.LineBasicMaterial({ color: 0x6c7d9c, transparent: true, opacity: 0.14, blending: THREE.AdditiveBlending, depthWrite: false })
  ));
}

// ---------- the galaxies: one Points object per layer ----------
const starVert = /* glsl */`
  attribute float aBase; attribute float aGlow; attribute float aLabel;
  uniform float uScale; uniform float uLabelOnly;
  varying float vGlow; varying float vLabel; varying float vBase;
  void main() {
    vGlow = aGlow; vLabel = aLabel; vBase = aBase;
    if (uLabelOnly > 0.5 && aLabel < 0.5) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      gl_PointSize = 0.0;
      return;
    }
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mv;
    float s = aBase * 1.75 + aGlow * 8.0 + aLabel * 0.65;
    gl_PointSize = clamp(s * uScale / -mv.z, 1.0, 96.0);
  }`;
const starFrag = /* glsl */`
  uniform vec3 uColor; uniform float uDim; uniform float uLabelOnly;
  varying float vGlow; varying float vLabel; varying float vBase;
  void main() {
    if (uLabelOnly > 0.5 && vLabel < 0.5) discard;
    float d = length(gl_PointCoord - 0.5) * 2.0;
    if (d > 1.0) discard;
    float core = exp(-d * d * 9.5);
    float halo = exp(-d * d * 2.6) * 0.28;
    float g = clamp(vGlow, 0.0, 1.5);
    vec3 col = mix(uColor, vec3(1.0, 0.98, 0.92), clamp(g * 0.85, 0.0, 1.0));
    float a = (core + halo) * (uDim * (0.40 + 0.22 * vLabel) * vBase + g * 1.25);
    gl_FragColor = vec4(col, a);
  }`;

const layers = layout.layers.map((L, l) => {
  const M = L.rate.length;
  const pos = new Float32Array(M * 3), base = new Float32Array(M), glow = new Float32Array(M), lab = new Float32Array(M);
  for (let i = 0; i < M; i++) {
    pos[i * 3] = L.pos[i * 3] * R;
    pos[i * 3 + 1] = L.pos[i * 3 + 1] * R;
    pos[i * 3 + 2] = L.pos[i * 3 + 2] * R * FLAT + layerZ(l);
    const r = L.rate[i];
    base[i] = r > 0 ? 0.55 + 0.32 * Math.log10(1 + r * 1e4) : 0.3;
    lab[i] = L.labels[i] ? 1 : 0;
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('aBase', new THREE.BufferAttribute(base, 1));
  geo.setAttribute('aLabel', new THREE.BufferAttribute(lab, 1));
  const glowAttr = new THREE.BufferAttribute(glow, 1).setUsage(THREE.DynamicDrawUsage);
  geo.setAttribute('aGlow', glowAttr);
  const mat = new THREE.ShaderMaterial({
    vertexShader: starVert, fragmentShader: starFrag,
    uniforms: { uColor: { value: layerColor(l) }, uScale: { value: 300 }, uDim: { value: 1 }, uLabelOnly: { value: 0 } },
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  });
  const points = new THREE.Points(geo, mat);
  points.userData.layer = l;
  scene.add(points);

  // Outer cartographic dial + inner reference ring + graduated ticks
  const z = layerZ(l);
  const ringRadius = R * 1.24;
  const innerRadius = R * 0.58;
  const ring = new THREE.LineLoop(
    new THREE.BufferGeometry().setFromPoints(Array.from({ length: 128 }, (_, k) => {
      const t = k / 128 * Math.PI * 2;
      return new THREE.Vector3(Math.cos(t) * ringRadius, Math.sin(t) * ringRadius, z);
    })),
    new THREE.LineBasicMaterial({ color: layerColor(l), transparent: true, opacity: 0.12, blending: THREE.AdditiveBlending, depthWrite: false })
  );
  scene.add(ring);

  const innerPts = [];
  for (let k = 0; k < 64; k += 2) {
    const t0 = k / 64 * Math.PI * 2, t1 = (k + 1) / 64 * Math.PI * 2;
    innerPts.push(
      new THREE.Vector3(Math.cos(t0) * innerRadius, Math.sin(t0) * innerRadius, z),
      new THREE.Vector3(Math.cos(t1) * innerRadius, Math.sin(t1) * innerRadius, z)
    );
  }
  for (let k = 0; k < 24; k++) {
    const t = k / 24 * Math.PI * 2;
    const maj = k % 6 === 0, med = k % 2 === 0;
    const r0 = maj ? ringRadius - 2.6 : (med ? ringRadius - 1.3 : ringRadius - 0.6);
    const r1 = maj ? ringRadius + 2.6 : (med ? ringRadius + 1.3 : ringRadius + 0.6);
    innerPts.push(
      new THREE.Vector3(Math.cos(t) * r0, Math.sin(t) * r0, z),
      new THREE.Vector3(Math.cos(t) * r1, Math.sin(t) * r1, z)
    );
  }
  scene.add(new THREE.LineSegments(
    new THREE.BufferGeometry().setFromPoints(innerPts),
    new THREE.LineBasicMaterial({ color: layerColor(l), transparent: true, opacity: 0.16, blending: THREE.AdditiveBlending, depthWrite: false })
  ));

  const tag = document.createElement('div');
  tag.className = 'layer-tag';
  tag.style.color = layerCss(l);
  tag.innerHTML = `<span class="lt-sub num"></span><span>L${layerNum(l)}</span>`;
  $('tags').append(tag);

  return { l, M, points, pos, glow, glowAttr, target: new Float32Array(M), peak: L.peak, labels: L.labels, rate: L.rate, tag, tagSub: tag.firstElementChild, mat };
});

const starPos = (l, i, out = new THREE.Vector3()) => out.fromArray(layers[l].pos, i * 3);

// ---------- the residual-stream path ----------
const PATH_N = 240;
const pathVert = /* glsl */`
  attribute float aU; attribute vec3 color;
  varying float vU; varying vec3 vColor;
  void main() { vU = aU; vColor = color; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;
const pathFrag = /* glsl */`
  uniform float uTime; uniform float uOpacity; uniform float uPulse;
  varying float vU; varying vec3 vColor;
  void main() {
    float ph = fract(uTime * 0.45);
    float pulse = exp(-pow(vU - ph, 2.0) * 500.0) * uPulse;
    gl_FragColor = vec4(mix(vColor, vec3(1.0), pulse), uOpacity * (0.55 + pulse * 3.0));
  }`;
function makePath(opacity, pulse, nPts = PATH_N) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(nPts * 3), 3).setUsage(THREE.DynamicDrawUsage));
  const u = new Float32Array(nPts), c = new Float32Array(nPts * 3);
  for (let k = 0; k < nPts; k++) {
    u[k] = k / (nPts - 1);
    const l = Math.min(NL - 1, Math.max(0, u[k] * (NL + 1) - 1));
    const col = layerColor(Math.floor(l)).lerp(layerColor(Math.min(NL - 1, Math.ceil(l))), l % 1);
    c.set([col.r, col.g, col.b], k * 3);
  }
  g.setAttribute('aU', new THREE.BufferAttribute(u, 1));
  g.setAttribute('color', new THREE.BufferAttribute(c, 3).setUsage(THREE.DynamicDrawUsage));
  const m = new THREE.ShaderMaterial({
    vertexShader: pathVert, fragmentShader: pathFrag,
    uniforms: { uTime: { value: 0 }, uOpacity: { value: opacity }, uPulse: { value: pulse } },
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  });
  const line = new THREE.Line(g, m);
  line.frustumCulled = false;
  scene.add(line);
  return line;
}
const path = makePath(0.9, 1);
const TRAILS = 8;
const trails = Array.from({ length: TRAILS }, () => { const t = makePath(0, 0); t.userData.age = TRAILS; return t; });
let trailHead = 0;

// Dedicated high-resolution glowing fiber tract for the selected feature's cross-layer chain
const SEL_CHAIN_N = 120;
const selChainLine = makePath(0.95, 0.85, SEL_CHAIN_N);
selChainLine.visible = false;

// smoothed node per layer (where the token "is" in each galaxy) and its target
const nodes = Array.from({ length: NL }, (_, l) => new THREE.Vector3(0, 0, layerZ(l)));
const nodeTargets = nodes.map(v => v.clone());
let curve = null;
function rebuildCurve() {
  const pts = [
    nodes[0].clone().add(new THREE.Vector3(0, 0, DZ * 0.9)),
    ...nodes,
    nodes[NL - 1].clone().add(new THREE.Vector3(0, 0, -DZ * 0.9)),
  ];
  curve = new THREE.CatmullRomCurve3(pts, false, 'centripetal');
  const arr = path.geometry.attributes.position.array;
  curve.getPoints(PATH_N - 1).forEach((p, k) => p.toArray(arr, k * 3));
  path.geometry.attributes.position.needsUpdate = true;
}

// node glints + geometric target rings in each layer plane
const nodeSprites = nodes.map((_, l) => {
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: glintTexture(), color: layerColor(l).lerp(new THREE.Color(1, 1, 1), 0.5), blending: THREE.AdditiveBlending, depthWrite: false, transparent: true }));
  s.scale.setScalar(4.8);
  scene.add(s);
  return s;
});
const nodeRings = nodes.map((_, l) => {
  const ringGeo = new THREE.BufferGeometry().setFromPoints(Array.from({ length: 32 }, (__, k) => {
    const t = k / 32 * Math.PI * 2;
    return new THREE.Vector3(Math.cos(t), Math.sin(t), 0);
  }));
  const r = new THREE.LineLoop(ringGeo, new THREE.LineBasicMaterial({ color: layerColor(l), transparent: true, opacity: 0.45, blending: THREE.AdditiveBlending, depthWrite: false }));
  r.scale.setScalar(2.2);
  scene.add(r);
  return r;
});

// ---------- Curved dendritic filaments from each node to that layer's brightest stars ----------
const FIL_PER_LAYER = 6;
const FIL_SEGS = 10;
const filGeo = new THREE.BufferGeometry();
filGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(NL * FIL_PER_LAYER * FIL_SEGS * 6), 3).setUsage(THREE.DynamicDrawUsage));
filGeo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(NL * FIL_PER_LAYER * FIL_SEGS * 6), 3).setUsage(THREE.DynamicDrawUsage));
const filaments = new THREE.LineSegments(filGeo, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.65, blending: THREE.AdditiveBlending, depthWrite: false }));
filaments.frustumCulled = false;
scene.add(filaments);
let filList = [];   // [layer, feature, strength]

// Cubic Bezier evaluation helper for organic tractography S-curves
function evalCubic(p0, p1, p2, p3, t, out) {
  const u = 1 - t, uu = u * u, tt = t * t;
  const b0 = uu * u, b1 = 3 * uu * t, b2 = 3 * u * tt, b3 = tt * t;
  out.set(
    b0 * p0.x + b1 * p1.x + b2 * p2.x + b3 * p3.x,
    b0 * p0.y + b1 * p1.y + b2 * p2.y + b3 * p3.y,
    b0 * p0.z + b1 * p1.z + b2 * p2.z + b3 * p3.z
  );
  return out;
}

// ---------- Static decoder-cosine fiber tracts ----------
const MIN_RATE = 1e-4;
const T_SEGS = 5;   // subdivisions per cross-layer fiber arc
const links = [];   // {l, i, j, cos, co, n}
const nextOf = Array.from({ length: NL }, () => new Map());
const prevOf = Array.from({ length: NL }, () => new Map());
threadRows.forEach((rows, l) => rows.forEach(([i, j, cos, co]) => {
  if (Math.min(layout.layers[l].rate[i], layout.layers[l + 1].rate[j]) < MIN_RATE) return;
  const k = { l, i, j, cos, co, n: links.length };
  links.push(k);
  nextOf[l].set(i, k);
  prevOf[l + 1].set(j, k);
}));

const threadGeo = new THREE.BufferGeometry();
{
  const vCount = links.length * T_SEGS * 2;
  const p = new Float32Array(vCount * 3), c = new Float32Array(vCount * 3), co = new Float32Array(vCount), lb = new Float32Array(vCount);
  const a = new THREE.Vector3(), b = new THREE.Vector3();
  const c1 = new THREE.Vector3(), c2 = new THREE.Vector3();
  const q0 = new THREE.Vector3(), q1 = new THREE.Vector3();
  const col0 = new THREE.Color(), col1 = new THREE.Color();

  links.forEach((k, n) => {
    starPos(k.l, k.i, a);
    starPos(k.l + 1, k.j, b);
    c1.set(a.x * 0.82, a.y * 0.82, a.z - DZ * 0.42);
    c2.set(b.x * 0.82, b.y * 0.82, b.z + DZ * 0.42);
    const ca = layerColor(k.l), cb = layerColor(k.l + 1);
    const bothLab = (layers[k.l].labels[k.i] && layers[k.l + 1].labels[k.j]) ? 1 : 0;
    const baseIdx = n * T_SEGS * 2;

    for (let s = 0; s < T_SEGS; s++) {
      const t0 = s / T_SEGS, t1 = (s + 1) / T_SEGS;
      evalCubic(a, c1, c2, b, t0, q0);
      evalCubic(a, c1, c2, b, t1, q1);
      const vi = baseIdx + s * 2;
      q0.toArray(p, vi * 3);
      q1.toArray(p, (vi + 1) * 3);
      col0.copy(ca).lerp(cb, t0);
      col1.copy(ca).lerp(cb, t1);
      c.set([col0.r, col0.g, col0.b, col1.r, col1.g, col1.b], vi * 3);
      co[vi] = co[vi + 1] = k.co;
      lb[vi] = lb[vi + 1] = bothLab;
    }
  });
  threadGeo.setAttribute('position', new THREE.BufferAttribute(p, 3));
  threadGeo.setAttribute('color', new THREE.BufferAttribute(c, 3));
  threadGeo.setAttribute('aCo', new THREE.BufferAttribute(co, 1));
  threadGeo.setAttribute('aLab', new THREE.BufferAttribute(lb, 1));
  threadGeo.setAttribute('aGlow', new THREE.BufferAttribute(new Float32Array(vCount), 1).setUsage(THREE.DynamicDrawUsage));
}
const threadMat = new THREE.ShaderMaterial({
  vertexShader: /* glsl */`
    attribute vec3 color; attribute float aCo; attribute float aGlow; attribute float aLab;
    varying vec3 vColor; varying float vCo; varying float vGlow; varying float vLab;
    void main() { vColor = color; vCo = aCo; vGlow = aGlow; vLab = aLab;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
  fragmentShader: /* glsl */`
    uniform float uAll; uniform float uLabelOnly;
    varying vec3 vColor; varying float vCo; varying float vGlow; varying float vLab;
    void main() {
      if (uLabelOnly > 0.5 && vLab < 0.5) discard;
      float a = uAll * 0.065 * vCo * vCo + vGlow * 0.82;
      gl_FragColor = vec4(mix(vColor, vec3(1.0), vGlow * 0.3), a);
    }`,
  uniforms: { uAll: { value: 0 }, uLabelOnly: { value: 0 } },
  transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
});
const threadLines = new THREE.LineSegments(threadGeo, threadMat);
threadLines.frustumCulled = false;
scene.add(threadLines);

// ---------- Dynamic block-mediated Jacobian causal tracts ----------
const MAX_JAC_EDGES = Math.max(1, (NL - 1) * 16);
const JAC_SEGS = 8;
const jacGeo = new THREE.BufferGeometry();
jacGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(MAX_JAC_EDGES * JAC_SEGS * 6), 3).setUsage(THREE.DynamicDrawUsage));
jacGeo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(MAX_JAC_EDGES * JAC_SEGS * 6), 3).setUsage(THREE.DynamicDrawUsage));
const jacLines = new THREE.LineSegments(
  jacGeo,
  new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.85, blending: THREE.AdditiveBlending, depthWrite: false })
);
jacLines.frustumCulled = false;
jacLines.visible = false;
scene.add(jacLines);

/** The whole thread through feature i of layer l: [{l, i, link to previous}] from first to last layer. */
function chain(l, i) {
  let start = { l, i };
  while (prevOf[start.l].has(start.i)) { const k = prevOf[start.l].get(start.i); start = { l: k.l, i: k.i }; }
  const out = [{ ...start, link: null }];
  let cur = start;
  while (nextOf[cur.l].has(cur.i)) { const k = nextOf[cur.l].get(cur.i); cur = { l: k.l + 1, i: k.j }; out.push({ ...cur, link: k }); }
  return out;
}

function setThreadMode(m) {
  S.threads = m;
  for (const id of ['off', 'active', 'jacobian', 'all']) $(`threads-${id}`).classList.toggle('on', id === m);
  threadLines.visible = m === 'active' || m === 'all';
  jacLines.visible = m === 'jacobian';
  threadMat.uniforms.uAll.value = m === 'all' ? 1 : 0;
  if (m === 'jacobian') rebuildJacTracts(trace().tokens[S.tok]);
}

function rebuildJacTracts(tk) {
  const posArr = jacGeo.attributes.position.array;
  const colArr = jacGeo.attributes.color.array;
  posArr.fill(0);
  colArr.fill(0);
  if (!tk.jac) {
    jacGeo.attributes.position.needsUpdate = true;
    jacGeo.attributes.color.needsUpdate = true;
    return;
  }
  const a = new THREE.Vector3(), b = new THREE.Vector3();
  const c1 = new THREE.Vector3(), c2 = new THREE.Vector3();
  const q0 = new THREE.Vector3(), q1 = new THREE.Vector3();
  const col0 = new THREE.Color(), col1 = new THREE.Color();
  const negCol = new THREE.Color(0xe05263);
  let edgeIdx = 0;

  tk.jac.forEach((edges, l) => {
    const ca = layerColor(l), cb = layerColor(l + 1);
    edges.forEach(([i, j, raw]) => {
      if (edgeIdx >= MAX_JAC_EDGES) return;
      if (S.labelledOnly && (!layers[l].labels[i] || !layers[l + 1].labels[j])) return;
      starPos(l, i, a);
      starPos(l + 1, j, b);
      c1.set(a.x * 0.78, a.y * 0.78, a.z - DZ * 0.44);
      c2.set(b.x * 0.78, b.y * 0.78, b.z + DZ * 0.44);

      const peakNext = layers[l + 1].peak[j] || 1;
      const isIncident = S.sel && ((S.sel.l === l && S.sel.i === i) || (S.sel.l === l + 1 && S.sel.i === j));
      const strength = Math.min(1.15, Math.abs(raw) / (peakNext * 0.35)) * (isIncident ? 1.45 : 0.85);
      const baseIdx = edgeIdx * JAC_SEGS * 6;

      for (let s = 0; s < JAC_SEGS; s++) {
        const t0 = s / JAC_SEGS, t1 = (s + 1) / JAC_SEGS;
        evalCubic(a, c1, c2, b, t0, q0);
        evalCubic(a, c1, c2, b, t1, q1);
        const vi = baseIdx + s * 6;
        q0.toArray(posArr, vi);
        q1.toArray(posArr, vi + 3);
        if (raw >= 0) {
          col0.copy(ca).lerp(cb, t0).multiplyScalar(strength);
          col1.copy(ca).lerp(cb, t1).multiplyScalar(strength);
        } else {
          col0.copy(ca).lerp(negCol, 0.7).multiplyScalar(strength * 0.85);
          col1.copy(cb).lerp(negCol, 0.7).multiplyScalar(strength * 0.85);
        }
        colArr.set([col0.r, col0.g, col0.b, col1.r, col1.g, col1.b], vi);
      }
      edgeIdx++;
    });
  });
  jacGeo.attributes.position.needsUpdate = true;
  jacGeo.attributes.color.needsUpdate = true;
}

function markChain(sel) {
  if (!sel) { selChainLine.visible = false; return; }
  const ch = chain(sel.l, sel.i);
  if (ch.length < 2) { selChainLine.visible = false; return; }
  selChainLine.visible = true;
  const pts = ch.map(s => starPos(s.l, s.i));
  const crv = new THREE.CatmullRomCurve3(pts, false, 'centripetal');
  const posArr = selChainLine.geometry.attributes.position.array;
  const colArr = selChainLine.geometry.attributes.color.array;
  const l0 = ch[0].l, l1 = ch[ch.length - 1].l;
  crv.getPoints(SEL_CHAIN_N - 1).forEach((p, k) => {
    p.toArray(posArr, k * 3);
    const u = k / (SEL_CHAIN_N - 1);
    const l = l0 + u * (l1 - l0);
    const col = layerColor(Math.floor(l)).lerp(layerColor(Math.min(NL - 1, Math.ceil(l))), l % 1).lerp(new THREE.Color(1, 1, 1), 0.25);
    colArr.set([col.r, col.g, col.b], k * 3);
  });
  selChainLine.geometry.attributes.position.needsUpdate = true;
  selChainLine.geometry.attributes.color.needsUpdate = true;
}

function glintTexture() {
  const c = document.createElement('canvas'); c.width = c.height = 64;
  const g = c.getContext('2d');
  const grd = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  grd.addColorStop(0, 'rgba(255,255,255,1)'); grd.addColorStop(0.2, 'rgba(255,255,255,.5)'); grd.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = grd; g.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(c);
}
function ringTexture() {
  const c = document.createElement('canvas'); c.width = c.height = 128;
  const g = c.getContext('2d');
  g.strokeStyle = 'white'; g.lineWidth = 3.5;
  g.beginPath(); g.arc(64, 64, 46, 0, Math.PI * 2); g.stroke();
  for (let k = 0; k < 4; k++) {
    const a = k * Math.PI / 2;
    g.beginPath();
    g.moveTo(64 + Math.cos(a) * 34, 64 + Math.sin(a) * 34);
    g.lineTo(64 + Math.cos(a) * 58, 64 + Math.sin(a) * 58);
    g.stroke();
  }
  return new THREE.CanvasTexture(c);
}
const marker = new THREE.Sprite(new THREE.SpriteMaterial({ map: ringTexture(), blending: THREE.AdditiveBlending, depthWrite: false, transparent: true }));
marker.visible = false;
scene.add(marker);

// ---------- playback state ----------
const S = { prompt: 0, tok: 0, playing: hasTraces, speed: 1, fly: false, sel: null, hover: null, clock: 0, hold: 0, threads: hasTraces ? 'active' : (links.length ? 'all' : 'off'), lensTok: null, labelledOnly: false, shadeMode: 'act' };
const trace = () => (hasTraces ? traces[S.prompt] : null);
const curTok = () => (hasTraces ? trace()?.tokens?.[S.tok] ?? null : null);

function norm(l, i, v) { return Math.min(1.5, v / (layers[l].peak[i] || v || 1)); }
function actOf(tk, l, i) {
  if (!tk) return 0;
  const [idx, val] = tk.acts[l];
  const j = idx.indexOf(i);
  return j < 0 ? 0 : val[j];
}
function jLogitsOf(tk, l, i) {
  if (!tk) return null;
  const [idx, , jLog] = tk.acts[l];
  if (!jLog) return null;
  const j = idx.indexOf(i);
  return j < 0 ? null : jLog[j];
}
function crossSrcOf(tk, l, i) {
  if (!tk) return null;
  const [idx, , , src] = tk.acts[l];
  if (!src) return null;
  const j = idx.indexOf(i);
  return j < 0 ? null : src[j];
}

function setToken(t, pushTrail = true) {
  if (!hasTraces) {
    updateSelCalloutText();
    if (S.sel) renderCard();
    return;
  }
  const tr = trace();
  t = Math.max(0, Math.min(tr.tokens.length - 1, t));
  if (pushTrail && curve && t !== S.tok) {
    const tl = trails[trailHead];
    tl.geometry.attributes.position.array.set(path.geometry.attributes.position.array);
    tl.geometry.attributes.position.needsUpdate = true;
    tl.userData.age = 0;
    trailHead = (trailHead + 1) % TRAILS;
  }
  S.tok = t;
  $('tok-pos').textContent = `${String(t + 1).padStart(2, '0')} / ${tr.tokens.length}`;
  const tk = tr.tokens[t];
  filList = [];
  for (let l = 0; l < NL; l++) {
    const L = layers[l], [idx, val, jLog] = tk.acts[l];
    L.target.fill(0);
    const c = new THREE.Vector3(); let w = 0, sumNorm = 0;
    const ranked = [];
    for (let j = 0; j < idx.length; j++) {
      const fid = idx[j];
      if (S.labelledOnly && !L.labels[fid]) continue;
      const aNorm = norm(l, fid, val[j]);
      // When a next-token Jacobian lens is active, glow reflects positive Jacobian push toward that token
      const a = (S.lensTok !== null && jLog)
        ? Math.min(1.5, Math.max(0, jLog[j][S.lensTok]) * 0.85)
        : aNorm;
      L.target[fid] = a;
      sumNorm += aNorm;
      const ww = aNorm * aNorm;
      c.add(starPos(l, fid).multiplyScalar(ww)); w += ww;
      if (a > 0.02) ranked.push([fid, a]);
    }
    if (w > 0) nodeTargets[l].copy(c.divideScalar(w));
    L.tagSub.textContent = `Σ${sumNorm.toFixed(1)}`;
    nodeRings[l].scale.setScalar(1.6 + Math.min(2.2, sumNorm * 0.12));
    ranked.sort((x, y) => y[1] - x[1]);
    ranked.slice(0, FIL_PER_LAYER).forEach(([i, a]) => filList.push([l, i, a]));
  }
  if (S.threads === 'jacobian') rebuildJacTracts(tk);
  renderTranscript();
  renderNow(tk);
  updateSelCalloutText();
  if (S.sel) renderCard();
}

// ---------- HUD ----------
function setShadeMode(mode) {
  S.shadeMode = mode;
  $('shade-act').classList.toggle('on', mode === 'act');
  $('shade-causal').classList.toggle('on', mode === 'causal');
  renderTranscript();
  if (S.sel) renderCard();
}

function renderTranscript() {
  if (!hasTraces) return;
  const tr = trace(), el = $('transcript');
  if (el.dataset.prompt !== String(S.prompt)) {
    el.dataset.prompt = S.prompt;
    el.innerHTML = tr.tokens.map((tk, t) => `<span data-t="${t}" class="${t >= tr.n_prompt ? 'gen' : ''}">${esc(tk.text)}</span>`).join('');
  }
  const hasCross = !!S.sel && !!crossSrcOf(tr.tokens[S.tok], S.sel.l, S.sel.i);
  $('shade-ctl').classList.toggle('show', !!S.sel);
  $('shade-causal').style.opacity = hasCross ? '' : '0.45';

  let srcMap = null, srcMax = 0.5;
  if (S.sel && S.shadeMode === 'causal') {
    const src = crossSrcOf(tr.tokens[S.tok], S.sel.l, S.sel.i);
    if (src && src.length) {
      srcMap = new Map(src);
      srcMax = Math.max(0.5, ...src.map(([, v]) => Math.abs(v)));
    }
  }

  const spans = el.children;
  for (let t = 0; t < spans.length; t++) {
    const s = spans[t];
    s.classList.toggle('past', t < S.tok);
    s.classList.toggle('cur', t === S.tok);
    if (S.sel && S.shadeMode === 'causal') {
      if (t > S.tok) {
        s.style.background = '';
        s.style.color = '';
        s.style.opacity = '0.42';
        s.title = '';
      } else {
        s.style.opacity = '';
        const v = srcMap ? (srcMap.get(t) ?? 0) : 0;
        if (Math.abs(v) > 0.02) {
          const alpha = Math.min(0.68, 0.14 + (Math.abs(v) / srcMax) * 0.54);
          s.style.background = v > 0 ? `rgba(120, 217, 166, ${alpha.toFixed(3)})` : `rgba(224, 108, 117, ${alpha.toFixed(3)})`;
          s.style.color = '#fff';
          s.title = `Causal push into L${layerNum(S.sel.l)} #${S.sel.i} at tok ${S.tok + 1}: ${v > 0 ? '+' : ''}${v.toFixed(2)}`;
        } else {
          s.style.background = '';
          s.style.color = '';
          s.title = '';
        }
      }
    } else if (S.sel) {
      s.style.opacity = '';
      s.title = '';
      const a = norm(S.sel.l, S.sel.i, actOf(tr.tokens[t], S.sel.l, S.sel.i));
      s.style.background = a > 0 ? layerCss(S.sel.l, Math.min(0.65, 0.14 + a * 0.45)) : '';
      s.style.color = a > 0 ? '#fff' : '';
    } else {
      s.style.background = '';
      s.style.color = '';
      s.style.opacity = '';
      s.title = '';
    }
  }
  spans[S.tok]?.scrollIntoView({ block: 'nearest' });
}

function featName(l, i) {
  const lab = layers[l].labels[i];
  return lab ? esc(lab) : '';
}

function renderNow(tk) {
  if (!tk) return;
  const lensTokStr = S.lensTok !== null && tk.next[S.lensTok] ? show(JSON.stringify(tk.next[S.lensTok][0]).slice(1, -1)) : null;
  $('lens-status').innerHTML = S.lensTok !== null
    ? `<span class="lens-badge" title="Clear Jacobian logit lens">J-LENS [×]</span>`
    : `click for J-lens`;
  $('now-title').innerHTML = lensTokStr
    ? `J-lens → <span style="color:var(--accent)">"${lensTokStr}"</span>`
    : `Active features`;
  $('now-unit').textContent = S.lensTok !== null ? 'Δ logit' : 'norm';

  $('next').innerHTML = tk.next.map(([s, p], r) => {
    const pct = (p * 100).toFixed(1);
    const on = S.lensTok === r ? ' lens-on' : '';
    return `<div class="next-row${on}" data-r="${r}" title="Toggle Jacobian attribution lens for this token">
      <div class="next-fill" style="width:${pct}%"></div>
      <span class="tok">${show(JSON.stringify(s).slice(1, -1))}</span>
      <span class="p num">${pct}%</span>
    </div>`;
  }).join('');

  let html = '';
  for (let l = NL - 1; l >= 0; l--) {
    const [idx, val, jLog] = tk.acts[l];
    const pairs = idx.map((i, j) => [i, j]).filter(([i]) => !S.labelledOnly || layers[l].labels[i]);
    let top;
    if (S.lensTok !== null && jLog) {
      top = pairs.map(([i, j]) => [i, jLog[j][S.lensTok], true])
        .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
        .slice(0, 3);
    } else {
      top = pairs.map(([i, j]) => [i, norm(l, i, val[j]), false])
        .sort((a, b) => b[1] - a[1])
        .slice(0, 3);
    }
    html += `<div class="layer-group">
      <div class="layer-gutter" style="color:${layerCss(l)}">L${layerNum(l)}</div>
      <div class="layer-rows">` + top.map(([i, v, isJ]) => {
        const isSel = S.sel && S.sel.l === l && S.sel.i === i;
        const label = featName(l, i) || `<span style="color:var(--muted)">—</span>`;
        let valHtml;
        if (isJ) {
          const sign = v > 0 ? '+' : '';
          const col = v > 0.02 ? 'var(--pos)' : (v < -0.02 ? 'var(--neg)' : 'var(--muted)');
          valHtml = `<span class="val num" style="color:${col}">${sign}${v.toFixed(2)}</span>`;
        } else {
          valHtml = `<span class="val num" style="color:${layerCss(l, Math.min(1, 0.5 + v * 0.5))}">${v.toFixed(2)}</span>`;
        }
        return `<div class="row${isSel ? ' selected' : ''}" data-l="${l}" data-i="${i}">
          <span class="fid num">#${i}</span>
          <span class="name">${label}</span>
          ${valHtml}
        </div>`;
      }).join('') + `</div></div>`;
  }
  $('now').innerHTML = html;
}

function updateSelCalloutText() {
  const el = $('sel-callout');
  if (!S.sel) { el.style.display = 'none'; return; }
  const { l, i } = S.sel, L = layers[l];
  const tk = curTok();
  const now = actOf(tk, l, i);
  const jLog = jLogitsOf(tk, l, i);
  const topPush = jLog ? ` · ΔL ${jLog[0] >= 0 ? '+' : ''}${jLog[0].toFixed(2)}` : '';
  el.style.color = layerCss(l);
  $('sel-box').innerHTML = `
    <div class="callout-head"><span>L${layerNum(l)} · #${i}</span><span class="num" style="color:var(--text-dim)">${hasTraces ? (now > 0 ? `ACT ${now.toFixed(2)}${topPush}` : 'IDLE') : 'STATIC'}</span></div>
    ${L.labels[i] ? `<div class="callout-lab">${esc(L.labels[i])}</div>` : ''}
    <div class="callout-meta num">PK ${L.peak[i].toFixed(2)} · RATE ${(L.rate[i] * 100).toFixed(2)}%</div>`;
}

function jacobianCardSections(tk, l, i) {
  if (!tk) return '';
  let out = '';
  // 1. Per-feature suffix Jacobian logit push on the top-5 next tokens
  const jLog = jLogitsOf(tk, l, i);
  if (jLog) {
    const maxAbs = Math.max(0.4, ...jLog.map(Math.abs));
    out += `<h2 class="sec-label"><span>Jacobian logit push (now)</span><span>Δ logit</span></h2>
      <div class="j-logit-grid num">` +
      tk.next.map(([s, ], r) => {
        const v = jLog[r];
        const w = Math.min(50, Math.abs(v) / maxAbs * 50).toFixed(1);
        const left = v >= 0 ? '50%' : `${(50 - w).toFixed(1)}%`;
        const col = v >= 0 ? 'var(--pos)' : 'var(--neg)';
        const sign = v > 0 ? '+' : '';
        return `<div class="j-logit-row">
          <span class="tok">"${show(JSON.stringify(s).slice(1, -1))}"</span>
          <div class="j-bar-track"><div class="j-bar-zero"></div><div class="j-bar-fill" style="left:${left};width:${w}%;background:${col}"></div></div>
          <span class="j-logit-val" style="color:${Math.abs(v) > 0.02 ? col : 'var(--muted)'}">${sign}${v.toFixed(2)}</span>
        </div>`;
      }).join('') + `</div>`;
  }

  // 2. Cross-token causal source attribution (which earlier tokens s <= t drive this feature)
  const src = crossSrcOf(tk, l, i);
  if (src && src.length) {
    const trToks = trace().tokens;
    const maxAbs = Math.max(0.4, ...src.map(([, v]) => Math.abs(v)));
    const onCls = S.shadeMode === 'causal' ? ' on' : '';
    out += `<h2 class="sec-label">
        <span>Causal source tokens (now)</span>
        <span class="sec-toggle${onCls}" data-toggle-shade="1" title="Toggle causal transcript shading (C)">${S.shadeMode === 'causal' ? 'SHADING ON' : 'SHADE'}</span>
      </h2>
      <div class="j-logit-grid num">` +
      src.map(([sPos, v]) => {
        const w = Math.min(50, Math.abs(v) / maxAbs * 50).toFixed(1);
        const left = v >= 0 ? '50%' : `${(50 - w).toFixed(1)}%`;
        const col = v >= 0 ? 'var(--pos)' : 'var(--neg)';
        const sign = v > 0 ? '+' : '';
        const tokText = trToks[sPos] ? show(JSON.stringify(trToks[sPos].text).slice(1, -1)) : '?';
        const tag = sPos === S.tok ? 'self' : `@${String(sPos + 1).padStart(2, '0')}`;
        return `<div class="j-logit-row clickable" data-src-t="${sPos}" title="Jump to token ${sPos + 1}">
          <span class="tok"><span class="j-src-pos">${tag}</span>"${tokText}"</span>
          <div class="j-bar-track"><div class="j-bar-zero"></div><div class="j-bar-fill" style="left:${left};width:${w}%;background:${col}"></div></div>
          <span class="j-logit-val" style="color:${Math.abs(v) > 0.02 ? col : 'var(--muted)'}">${sign}${v.toFixed(2)}</span>
        </div>`;
      }).join('') + `</div>`;
  }

  // 3. Block-mediated Jacobian causal edges connected to (l, i) on the current token
  if (tk.jac) {
    const incoming = l > 0 ? tk.jac[l - 1].filter(([, j]) => j === i).map(([u, , raw]) => ({ dir: '←', l: l - 1, i: u, raw })) : [];
    const outgoing = l < NL - 1 ? tk.jac[l].filter(([u]) => u === i).map(([, v, raw]) => ({ dir: '→', l: l + 1, i: v, raw })) : [];
    const edges = [...incoming, ...outgoing];
    if (edges.length) {
      out += `<h2 class="sec-label"><span>Block Jacobian circuit (now)</span><span>Δ act</span></h2>
        <table class="thread num">
          <tr><th>Edge</th><th>Feature</th><th>Δ act</th></tr>` +
        edges.map(e => {
          const sign = e.raw > 0 ? '+' : '';
          const col = e.raw >= 0 ? 'var(--pos)' : 'var(--neg)';
          return `<tr data-l="${e.l}" data-i="${e.i}">
            <td style="color:${layerCss(e.l)}">${e.dir} L${layerNum(e.l)} #${e.i}</td>
            <td class="j-label">${featName(e.l, e.i) || '—'}</td>
            <td style="color:${col}">${sign}${e.raw.toFixed(2)}</td>
          </tr>`;
        }).join('') + `</table>`;
    }
  }
  return out;
}

async function renderCard() {
  const card = $('card');
  if (!S.sel) { card.classList.remove('show'); return; }
  const { l, i } = S.sel, L = layers[l];
  card.classList.add('show');
  $('card-coord').style.color = layerCss(l);
  $('card-coord').textContent = `Layer ${layerNum(l)} · Feature #${i}`;
  $('card-title').textContent = L.labels[i] || `Unlabeled #${i}`;

  const tk = curTok();
  const now = actOf(tk, l, i);
  const labelEditor = itkMeta?.label_endpoint
    ? `<div style="display:flex;gap:6px;margin:0 0 10px 0">
        <input id="sky-lbl-in" type="text" value="${esc(L.labels[i] || '')}" placeholder="Edit label..." style="flex:1;background:rgba(255,255,255,0.05);color:var(--text);border:1px solid var(--line-strong);padding:4px 7px;font:400 12px/1.2 var(--sans);outline:none" />
        <button id="sky-lbl-save" style="background:rgba(229,192,123,0.16);color:var(--accent);border:1px solid var(--line-strong);padding:4px 8px;cursor:pointer;font:500 11px/1 var(--mono)">Save</button>
      </div>`
    : '';
  const head = `${labelEditor}<dl class="stat-strip num">
      <div class="stat-cell"><dt>Firing rate</dt><dd>${(L.rate[i] * 100).toFixed(3)}%</dd></div>
      <div class="stat-cell"><dt>Peak act</dt><dd>${L.peak[i].toFixed(2)}</dd></div>
      <div class="stat-cell"><dt>Current</dt><dd>${hasTraces ? now.toFixed(2) : '—'}</dd></div>
    </dl>${jacobianCardSections(tk, l, i)}${threadTable(l, i)}<h2 class="sec-label"><span>Top contexts</span><span>act</span></h2>`;
  $('card-body').innerHTML = head + `<div class="ex"><span class="act">…</span><span>Loading…</span></div>`;
  const ex = (await examples(l))[i] || [];
  if (S.sel?.l !== l || S.sel?.i !== i) return;
  $('card-body').innerHTML = head + `<div class="ex-list">` + (ex.length ? ex.map(([a, left, tok, right]) =>
    `<div class="ex"><span class="act num">${a.toFixed(2)}</span><span>…${show(left)}<mark style="color:${layerCss(l)}">${show(tok)}</mark>${show(right)}…</span></div>`).join('')
    : `<div class="ex"><span class="act">—</span><span>No activating contexts recorded.</span></div>`) + `</div>`;

  const saveBtn = $('sky-lbl-save');
  if (saveBtn) {
    saveBtn.onclick = async () => {
      const val = ($('sky-lbl-in')?.value || '').trim();
      await fetch(itkMeta.label_endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ layer: layerNum(l), unit_id: i, label: val, status: 'verified', source: 'human' }),
      });
      if (val) L.labels[i] = val;
      else delete L.labels[i];
      const aLab = L.points.geometry.attributes.aLabel;
      aLab.array[i] = val ? 1 : 0;
      aLab.needsUpdate = true;
      rebuildLabelIndex();
      updateSelCalloutText();
      renderCard();
    };
  }
}

function threadTable(l, i) {
  const c = chain(l, i);
  if (c.length < 2) return '';
  const tk = curTok();
  return `<h2 class="sec-label"><span>Static cosine tract</span></h2><table class="thread num">
    <tr><th>Coord</th><th title="Decoder cosine with the previous layer's match">Cos</th><th title="Of tokens where either fires, the share where both do (8k held-out tokens)">Co-fire</th><th>Now</th></tr>` +
    c.map(s => `<tr data-l="${s.l}" data-i="${s.i}" class="${s.l === l ? 'self' : ''}">
      <td style="color:${layerCss(s.l)}">L${layerNum(s.l)} #${s.i}</td>
      <td>${s.link ? s.link.cos.toFixed(2) : '—'}</td>
      <td>${s.link ? Math.round(s.link.co * 100) + '%' : '—'}</td>
      <td>${actOf(tk, s.l, s.i) ? actOf(tk, s.l, s.i).toFixed(2) : '·'}</td></tr>`).join('') + `</table>`;
}

function select(sel) {
  S.sel = sel;
  markChain(sel);
  marker.visible = !!sel;
  if (sel) {
    starPos(sel.l, sel.i, marker.position);
    marker.material.color = layerColor(sel.l).lerp(new THREE.Color(1, 1, 1), 0.35);
  }
  const tk = curTok();
  if (tk && S.threads === 'jacobian') rebuildJacTracts(tk);
  updateSelCalloutText();
  renderTranscript();
  renderNow(tk);
  renderCard();
}

function resetCamera() {
  setFly(false);
  S.anim = {
    u: 0,
    p0: camera.position.clone(), p1: HOME.pos.clone(),
    t0: controls.target.clone(), t1: HOME.target.clone(),
  };
}

// prompt picker
$('prompt').innerHTML = traces.map((t, k) => `<option value="${k}">${esc(t.prompt.slice(0, 48))}…</option>`).join('');
$('prompt').onchange = e => { S.prompt = +e.target.value; S.tok = 0; setToken(0, false); };
$('play').onclick = () => setPlaying(!S.playing);
$('prev').onclick = () => { setPlaying(false); setToken(S.tok - 1); };
$('nextbtn').onclick = () => { setPlaying(false); setToken(S.tok + 1); };
$('speed').oninput = e => { S.speed = +e.target.value; $('speed-out').textContent = `${S.speed.toFixed(2).replace(/\.00$/, '.0').replace(/0$/, '')}×`; };
$('clear').onclick = () => select(null);
$('reset-cam').onclick = resetCamera;
for (const m of ['off', 'active', 'jacobian', 'all']) $(`threads-${m}`).onclick = () => setThreadMode(m);
$('card-body').onclick = e => {
  const tog = e.target.closest('[data-toggle-shade]');
  if (tog) { setShadeMode(S.shadeMode === 'causal' ? 'act' : 'causal'); return; }
  const srcRow = e.target.closest('[data-src-t]');
  if (srcRow) { setPlaying(false); setToken(+srcRow.dataset.srcT); return; }
  const r = e.target.closest('tr[data-l]');
  if (r) select({ l: +r.dataset.l, i: +r.dataset.i });
};
$('shade-act').onclick = () => setShadeMode('act');
$('shade-causal').onclick = () => setShadeMode('causal');
$('transcript').onclick = e => { const t = e.target.dataset?.t; if (t != null) { setPlaying(false); setToken(+t); } };
$('now').onclick = e => { const r = e.target.closest('.row'); if (r) select({ l: +r.dataset.l, i: +r.dataset.i }); };
$('next').onclick = e => {
  const r = e.target.closest('.next-row');
  if (!r) return;
  const idx = +r.dataset.r;
  S.lensTok = S.lensTok === idx ? null : idx;
  setToken(S.tok, false);
};
$('lens-status').onclick = () => {
  if (S.lensTok !== null) {
    S.lensTok = null;
    setToken(S.tok, false);
  }
};
$('mode-orbit').onclick = () => setFly(false);
$('mode-fly').onclick = () => setFly(true);
$('labelled-only').onclick = () => setLabelledOnly(!S.labelledOnly);
function setLabelledOnly(v) {
  S.labelledOnly = v;
  $('labelled-only').classList.toggle('on', v);
  const u = v ? 1 : 0;
  for (const L of layers) L.mat.uniforms.uLabelOnly.value = u;
  threadMat.uniforms.uLabelOnly.value = u;
  if (v && S.sel && !layers[S.sel.l].labels[S.sel.i]) select(null);
  setToken(S.tok, false);
}
function setPlaying(p) {
  S.playing = p;
  $('play').textContent = p ? 'Pause' : 'Play';
  $('play').title = `${p ? 'Pause' : 'Play'} (Space)`;
}
function setFly(f) {
  const was = S.fly;
  S.fly = f;
  $('mode-fly').classList.toggle('on', f);
  $('mode-orbit').classList.toggle('on', !f);
  controls.enabled = !f;
  if (!f && was) controls.target.copy(HOME.target);
  if (f) S.anim = null;
}
addEventListener('keydown', e => {
  if (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
  if (e.key === '/' || ((e.metaKey || e.ctrlKey) && e.key === 'k')) { e.preventDefault(); openCmd(); return; }
  if (e.code === 'Space' && hasTraces) { e.preventDefault(); setPlaying(!S.playing); }
  else if (e.code === 'ArrowRight' && hasTraces) { setPlaying(false); setToken(S.tok + 1); }
  else if (e.code === 'ArrowLeft' && hasTraces) { setPlaying(false); setToken(S.tok - 1); }
  else if (e.code === 'KeyF' && hasTraces) setFly(!S.fly);
  else if (e.code === 'KeyH') resetCamera();
  else if (e.code === 'KeyL') setLabelledOnly(!S.labelledOnly);
  else if (e.code === 'KeyC' && hasTraces) { if (S.sel) setShadeMode(S.shadeMode === 'causal' ? 'act' : 'causal'); }
  else if (e.code === 'KeyT') setThreadMode({ off: 'active', active: 'jacobian', jacobian: 'all', all: 'off' }[S.threads]);
  else if (e.code === 'Escape') {
    if (S.sel) select(null);
    else if (S.lensTok !== null) { S.lensTok = null; setToken(S.tok, false); }
  }
});

// ---------- command bar ----------
let labelIndex = [];
function rebuildLabelIndex() {
  labelIndex = layers.flatMap(L => Object.entries(L.labels).map(([i, lab]) => ({ l: L.l, i: +i, lab, low: lab.toLowerCase() })));
}
rebuildLabelIndex();
const cmd = { results: [], active: 0 };

function search(q) {
  q = q.trim();
  if (!q) return [];
  let m;
  if ((m = q.match(/^l\s*(\d+)\s*#?\s*(\d+)$/i))) {
    const slot = layerIndices.indexOf(+m[1]);
    return (slot >= 0 && +m[2] < layers[slot].M) ? [{ l: slot, i: +m[2] }] : [];
  }
  if ((m = q.match(/^l\s*(\d+)$/i))) {
    const slot = layerIndices.indexOf(+m[1]);
    return slot >= 0 ? [{ l: slot, layer: true }] : [];
  }
  if ((m = q.match(/^#?(\d+)$/))) {
    const fid = +m[1];
    return layers.filter(L => fid < L.M).map(L => ({ l: L.l, i: fid }));
  }
  const words = q.toLowerCase().split(/\s+/);
  return labelIndex
    .filter(f => words.every(w => f.low.includes(w)))
    .map(f => ({ ...f, score: (f.low.startsWith(words[0]) ? 2 : 0) + layers[f.l].rate[f.i] }))
    .sort((a, b) => b.score - a.score)
    .slice(0, 8);
}

function renderCmd() {
  const el = $('cmd-results');
  if (!$('cmd-input').value.trim()) { el.innerHTML = ''; return; }
  if (!cmd.results.length) { el.innerHTML = `<div class="cmd-empty">No matching coordinates or labels</div>`; return; }
  el.innerHTML = cmd.results.map((r, k) => {
    const L = layers[r.l];
    const id = r.layer ? `L${layerNum(r.l)}` : `L${layerNum(r.l)} #${r.i}`;
    const lab = r.layer ? `Layer ${layerNum(r.l)} · residual stream after block ${layerNum(r.l)}` : (L.labels[r.i] ? esc(L.labels[r.i]) : '');
    const rate = r.layer ? '' : `${(L.rate[r.i] * 100).toFixed(2)}%`;
    return `<div class="cmd-row${k === cmd.active ? ' active' : ''}" data-k="${k}">
      <span class="id" style="color:${layerCss(r.l)}">${id}</span><span class="lab">${lab}</span><span class="rate num" title="Firing rate">${rate}</span></div>`;
  }).join('');
}

function openCmd() {
  $('cmd').hidden = false;
  $('cmd-input').select();
  $('cmd-input').focus();
}
function closeCmd() {
  $('cmd').hidden = true;
  $('cmd-input').blur();
}
function choose(r) {
  closeCmd();
  if (!r) return;
  if (r.layer) flyTo(new THREE.Vector3(0, 0, layerZ(r.l)), 110);
  else {
    select({ l: r.l, i: r.i });
    flyTo(starPos(r.l, r.i), 24);
  }
}

$('find').onclick = openCmd;
$('cmd-input').oninput = e => { cmd.results = search(e.target.value); cmd.active = 0; renderCmd(); };
$('cmd-input').onkeydown = e => {
  if (e.key === 'Escape') { e.preventDefault(); closeCmd(); }
  else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
    e.preventDefault();
    const n = cmd.results.length;
    if (n) { cmd.active = (cmd.active + (e.key === 'ArrowDown' ? 1 : n - 1)) % n; renderCmd(); }
  } else if (e.key === 'Enter') { e.preventDefault(); choose(cmd.results[cmd.active]); }
};
$('cmd-input').onblur = () => setTimeout(() => { if (document.activeElement !== $('cmd-input')) $('cmd').hidden = true; }, 150);
$('cmd-results').onmousemove = e => {
  const r = e.target.closest('.cmd-row');
  if (r && +r.dataset.k !== cmd.active) { cmd.active = +r.dataset.k; renderCmd(); }
};
$('cmd-results').onmousedown = e => {
  const r = e.target.closest('.cmd-row');
  if (r) { e.preventDefault(); choose(cmd.results[+r.dataset.k]); }
};

// camera flight: keep the current viewing direction, end `dist` away from the point
function flyTo(point, dist) {
  setFly(false);
  const dir = camera.position.clone().sub(controls.target).normalize();
  S.anim = {
    u: 0,
    p0: camera.position.clone(), p1: point.clone().addScaledVector(dir, dist),
    t0: controls.target.clone(), t1: point.clone(),
  };
}

// ---------- picking ----------
const ray = new THREE.Raycaster();
const mouse = new THREE.Vector2(-9, -9);
let mouseMoved = false, down = null;
renderer.domElement.addEventListener('pointermove', e => {
  mouse.set(e.clientX / innerWidth * 2 - 1, -(e.clientY / innerHeight) * 2 + 1);
  mouseMoved = true;
});
renderer.domElement.addEventListener('pointerleave', () => { mouse.set(-9, -9); mouseMoved = true; });
renderer.domElement.addEventListener('pointerdown', e => { down = [e.clientX, e.clientY]; S.anim = null; });
renderer.domElement.addEventListener('pointerup', e => {
  if (down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < 4) select(S.hover);
  down = null;
});
function pick() {
  ray.setFromCamera(mouse, camera);
  ray.params.Points.threshold = 0.9;
  const hits = ray.intersectObjects(layers.map(L => L.points), false);
  let best = null, score = Infinity, checked = 0, d0 = null;
  for (const h of hits) {
    const l = h.object.userData.layer;
    if (S.labelledOnly && !layers[l].labels[h.index]) continue;
    if (d0 === null) d0 = h.distance;
    const g = layers[l].glow[h.index];
    const s = h.distanceToRay - g * 2 + (h.distance - d0) * 0.01;
    if (s < score) { score = s; best = { l, i: h.index }; }
    if (++checked >= 12) break;
  }
  S.hover = best;
  const tip = $('tip');
  if (best && !(S.sel && S.sel.l === best.l && S.sel.i === best.i)) {
    const L = layers[best.l];
    const tk = curTok();
    const now = actOf(tk, best.l, best.i);
    const jLog = jLogitsOf(tk, best.l, best.i);
    const jIdx = S.lensTok ?? 0;
    const jStr = jLog ? ` · ΔL ${jLog[jIdx] >= 0 ? '+' : ''}${jLog[jIdx].toFixed(2)}` : '';
    tip.style.color = layerCss(best.l);
    $('tip-box').innerHTML = `
      <div class="callout-head"><span>L${layerNum(best.l)} · #${best.i}</span>${now > 0 ? `<span class="num" style="color:var(--text-dim)">${now.toFixed(2)}${jStr}</span>` : ''}</div>
      ${L.labels[best.i] ? `<div class="callout-lab">${esc(L.labels[best.i])}</div>` : ''}`;
    renderer.domElement.style.cursor = 'pointer';
  } else {
    tip.style.display = 'none';
    renderer.domElement.style.cursor = best ? 'pointer' : '';
  }
}

function placeCallout(el, worldPos) {
  tmp.copy(worldPos).project(camera);
  const vis = tmp.z < 1 && Math.abs(tmp.x) < 1.05 && Math.abs(tmp.y) < 1.05;
  el.style.display = vis ? 'block' : 'none';
  if (vis) {
    const x = (tmp.x + 1) / 2 * innerWidth;
    const y = (1 - tmp.y) / 2 * innerHeight;
    el.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px)`;
  }
}

// ---------- loop ----------
addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight); composer.setSize(innerWidth, innerHeight);
});

const tmp = new THREE.Vector3(), look = new THREE.Vector3();
const pA = new THREE.Vector3(), pB = new THREE.Vector3(), pC1 = new THREE.Vector3(), pC2 = new THREE.Vector3(), q0 = new THREE.Vector3(), q1 = new THREE.Vector3();
let flyU = 0;
const clock = new THREE.Clock();
if (!hasTraces) {
  $('dock').style.display = 'none';
  $('panel').style.display = 'none';
  $('mode-fly').style.display = 'none';
  $('threads-active').style.display = 'none';
  $('threads-jacobian').style.display = 'none';
  path.visible = false;
  trails.forEach(tl => { tl.visible = false; });
  nodeSprites.forEach(ns => { ns.visible = false; });
  nodeRings.forEach(nr => { nr.visible = false; });
  filaments.visible = false;
  setThreadMode(links.length ? 'all' : 'off');
} else {
  setToken(0, false);
}
nodes.forEach((n, l) => n.copy(nodeTargets[l]));
$('loading').remove();

function applyHashTarget() {
  const h = (location.hash || '').replace(/^#/, '').trim();
  if (!h) return;
  const m = h.match(/^l\s*(\d+)(?:\s*#\s*(\d+))?$/i);
  if (!m) return;
  const slot = layerIndices.indexOf(+m[1]);
  if (slot < 0) return;
  if (m[2] != null && +m[2] < layers[slot].M) {
    choose({ l: slot, i: +m[2] });
  } else {
    choose({ l: slot, layer: true });
  }
}
applyHashTarget();
addEventListener('hashchange', applyHashTarget);

function frame() {
  const dt = Math.min(clock.getDelta(), 0.05), time = clock.elapsedTime;

  // playback
  if (hasTraces && S.playing) {
    S.clock += dt * S.speed;
    const tr = trace();
    if (S.tok >= tr.tokens.length - 1) {
      if (S.clock > 3) { S.clock = 0; setToken(0, false); }
    } else if (S.clock > 0.55) { S.clock = 0; setToken(S.tok + 1); }
  }

  // star glow: fast attack, slow release, so a token leaves an afterglow
  for (const L of layers) {
    const g = L.glow, tg = L.target;
    let changed = false;
    for (let i = 0; i < L.M; i++) {
      const a = g[i], b = tg[i];
      if (a === 0 && b === 0) continue;
      let n = a + (b - a) * (b > a ? 0.25 : 0.05);
      if (b === 0 && n < 0.004) n = 0;
      g[i] = n; changed = true;
    }
    if (changed) L.glowAttr.needsUpdate = true;
  }

  // a static tract lights when the feature is active at both of its ends
  if (S.threads === 'active' || S.threads === 'all') {
    const tg = threadGeo.attributes.aGlow.array;
    const vPerLink = T_SEGS * 2;
    for (const k of links) {
      const g = Math.min(1, Math.min(layers[k.l].glow[k.i], layers[k.l + 1].glow[k.j]));
      const baseIdx = k.n * vPerLink;
      if (tg[baseIdx] !== g) tg.fill(g, baseIdx, baseIdx + vPerLink);
    }
    threadGeo.attributes.aGlow.needsUpdate = true;
  }

  // path nodes ease toward this token's positions
  for (let l = 0; l < NL; l++) {
    nodes[l].lerp(nodeTargets[l], 0.12);
    nodeSprites[l].position.copy(nodes[l]);
    nodeRings[l].position.copy(nodes[l]);
  }
  rebuildCurve();
  path.material.uniforms.uTime.value = time;
  selChainLine.material.uniforms.uTime.value = time;
  for (const tl of trails) {
    tl.userData.age = Math.min(TRAILS, tl.userData.age + dt * S.speed / 0.55);
    tl.material.uniforms.uOpacity.value = 0.28 * Math.max(0, 1 - tl.userData.age / TRAILS);
  }

  // curved dendritic filaments branching off the residual node into the layer disc
  const fp = filGeo.attributes.position.array, fc = filGeo.attributes.color.array;
  fp.fill(0); fc.fill(0);
  filList.forEach(([l, i, a], k) => {
    pA.copy(nodes[l]);
    starPos(l, i, pB);
    pC1.set(pA.x + (pB.x - pA.x) * 0.2, pA.y + (pB.y - pA.y) * 0.2, pA.z + 5.5);
    pC2.set(pB.x * 0.85 + pA.x * 0.15, pB.y * 0.85 + pA.y * 0.15, pB.z + 1.8);
    const col = layerColor(l).multiplyScalar(Math.min(1, a) * 0.95);
    const baseIdx = k * FIL_SEGS * 6;
    for (let s = 0; s < FIL_SEGS; s++) {
      const t0 = s / FIL_SEGS, t1 = (s + 1) / FIL_SEGS;
      evalCubic(pA, pC1, pC2, pB, t0, q0);
      evalCubic(pA, pC1, pC2, pB, t1, q1);
      const vi = baseIdx + s * 6;
      q0.toArray(fp, vi);
      q1.toArray(fp, vi + 3);
      const w0 = 0.35 + 0.65 * t0, w1 = 0.35 + 0.65 * t1;
      fc.set([col.r * w0, col.g * w0, col.b * w0, col.r * w1, col.g * w1, col.b * w1], vi);
    }
  });
  filGeo.attributes.position.needsUpdate = true;
  filGeo.attributes.color.needsUpdate = true;

  // marker
  marker.scale.setScalar(3.6);

  // camera
  if (S.fly) {
    flyU = (flyU + dt * 0.07) % 1;
    const u = 0.02 + flyU * 0.86;
    curve.getPointAt(u, tmp);
    curve.getPointAt(Math.min(1, u + 0.07), look);
    tmp.y += 3.5; tmp.x += 2;
    camera.position.lerp(tmp, 0.08);
    controls.target.lerp(look, 0.08);
    camera.lookAt(controls.target);
  } else if (S.anim) {
    const A = S.anim;
    A.u = Math.min(1, A.u + dt / 1.2);
    const e = A.u < 0.5 ? 4 * A.u ** 3 : 1 - (-2 * A.u + 2) ** 3 / 2;   // ease in-out
    camera.position.lerpVectors(A.p0, A.p1, e);
    controls.target.lerpVectors(A.t0, A.t1, e);
    camera.lookAt(controls.target);
    if (A.u === 1) S.anim = null;
  } else controls.update();

  // layer tags anchored to left rim of each galaxy dial
  for (const L of layers) {
    tmp.set(-R * 1.26, 0, layerZ(L.l)).project(camera);
    const vis = tmp.z < 1 && Math.abs(tmp.x) < 1.1 && Math.abs(tmp.y) < 1.1;
    L.tag.style.display = vis ? 'flex' : 'none';
    if (vis) L.tag.style.left = `${(tmp.x + 1) / 2 * innerWidth}px`, L.tag.style.top = `${(1 - tmp.y) / 2 * innerHeight}px`;
  }

  if (mouseMoved) { pick(); mouseMoved = false; }

  // Update 3D-anchored spatial callouts
  if (S.sel) placeCallout($('sel-callout'), starPos(S.sel.l, S.sel.i, pA));
  if (S.hover && !(S.sel && S.sel.l === S.hover.l && S.sel.i === S.hover.i)) {
    placeCallout($('tip'), starPos(S.hover.l, S.hover.i, pA));
  } else {
    $('tip').style.display = 'none';
  }

  composer.render();
  requestAnimationFrame(frame);
}
frame();
