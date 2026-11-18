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
const NL = 6;
const HUES = [188, 205, 228, 262, 296, 328];
const layerColor = l => new THREE.Color().setHSL(HUES[l] / 360, 0.85, 0.62);
const layerCss = (l, a = 1) => `hsla(${HUES[l]}, 85%, 66%, ${a})`;
const layerZ = l => -l * DZ;

const $ = id => document.getElementById(id);
const esc = s => s.replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const show = s => esc(s).replace(/\n/g, '↵');

// ---------- data ----------
const [layout, traces, threadRows] = await Promise.all([
  fetch('data/layout.json').then(r => r.json()),
  fetch('data/traces.json').then(r => r.json()),
  fetch('data/threads.json').then(r => r.json()),
]);
const featCache = {};
async function examples(l) {
  if (!featCache[l]) featCache[l] = fetch(`data/features_L${l}.json`).then(r => r.json());
  return featCache[l];
}

// ---------- renderer / scene ----------
const renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
document.body.prepend(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x02040a);
const camera = new THREE.PerspectiveCamera(55, innerWidth / innerHeight, 0.1, 4000);
const HOME = { pos: new THREE.Vector3(150, 70, 80), target: new THREE.Vector3(0, 0, -2.5 * DZ) };
camera.position.copy(HOME.pos);

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.copy(HOME.target);
controls.enableDamping = true;
controls.dampingFactor = 0.06;

const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));
const bloom = new UnrealBloomPass(new THREE.Vector2(innerWidth, innerHeight), 0.85, 0.5, 0.18);
composer.addPass(bloom);
composer.addPass(new OutputPass());

// ---------- background dust ----------
{
  const n = 4000, p = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const v = new THREE.Vector3().randomDirection().multiplyScalar(700 + Math.random() * 900);
    v.z -= 2.5 * DZ;
    p.set([v.x, v.y, v.z], i * 3);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(p, 3));
  scene.add(new THREE.Points(g, new THREE.PointsMaterial({ color: 0x51607f, size: 1.1, sizeAttenuation: false, transparent: true, opacity: 0.55 })));
}

// ---------- the galaxies: one Points object per layer ----------
const starVert = /* glsl */`
  attribute float aBase; attribute float aGlow; attribute float aLabel;
  uniform float uScale;
  varying float vGlow; varying float vLabel; varying float vBase;
  void main() {
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mv;
    float s = aBase * 1.8 + aGlow * 8.0 + aLabel * 0.8;
    gl_PointSize = clamp(s * uScale / -mv.z, 1.0, 96.0);
    vGlow = aGlow; vLabel = aLabel; vBase = aBase;
  }`;
const starFrag = /* glsl */`
  uniform vec3 uColor; uniform float uDim;
  varying float vGlow; varying float vLabel; varying float vBase;
  void main() {
    float d = length(gl_PointCoord - 0.5) * 2.0;
    if (d > 1.0) discard;
    float core = exp(-d * d * 9.0);
    float halo = exp(-d * d * 2.6) * 0.3;
    float g = clamp(vGlow, 0.0, 1.5);
    vec3 col = mix(uColor, vec3(1.0, 0.96, 0.88), clamp(g * 0.85, 0.0, 1.0));
    col = mix(col, vec3(1.0, 0.82, 0.55), vLabel * 0.35 * (1.0 - clamp(g, 0.0, 1.0)));
    float a = (core + halo) * (uDim * (0.42 + 0.25 * vLabel) * vBase + g * 1.25);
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
    uniforms: { uColor: { value: layerColor(l) }, uScale: { value: 300 }, uDim: { value: 1 } },
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  });
  const points = new THREE.Points(geo, mat);
  points.userData.layer = l;
  scene.add(points);

  // faint orbit ring
  const ring = new THREE.LineLoop(
    new THREE.BufferGeometry().setFromPoints(Array.from({ length: 128 }, (_, k) => {
      const t = k / 128 * Math.PI * 2;
      return new THREE.Vector3(Math.cos(t) * R * 1.25, Math.sin(t) * R * 1.25, layerZ(l));
    })),
    new THREE.LineBasicMaterial({ color: layerColor(l), transparent: true, opacity: 0.12, blending: THREE.AdditiveBlending, depthWrite: false }));
  scene.add(ring);

  const tag = document.createElement('div');
  tag.className = 'layer-tag';
  tag.style.color = layerCss(l);
  tag.textContent = `L${l}`;
  $('tags').append(tag);

  return { l, M, points, pos, glow, glowAttr, target: new Float32Array(M), peak: L.peak, labels: L.labels, rate: L.rate, tag, mat };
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
function makePath(opacity, pulse) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(PATH_N * 3), 3).setUsage(THREE.DynamicDrawUsage));
  const u = new Float32Array(PATH_N), c = new Float32Array(PATH_N * 3);
  for (let k = 0; k < PATH_N; k++) {
    u[k] = k / (PATH_N - 1);
    const l = Math.min(NL - 1, Math.max(0, u[k] * (NL + 1) - 1));
    const col = layerColor(Math.floor(l)).lerp(layerColor(Math.min(NL - 1, Math.ceil(l))), l % 1);
    c.set([col.r, col.g, col.b], k * 3);
  }
  g.setAttribute('aU', new THREE.BufferAttribute(u, 1));
  g.setAttribute('color', new THREE.BufferAttribute(c, 3));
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

// node glints
const nodeSprites = nodes.map((_, l) => {
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: glintTexture(), color: layerColor(l).lerp(new THREE.Color(1, 1, 1), 0.5), blending: THREE.AdditiveBlending, depthWrite: false, transparent: true }));
  s.scale.setScalar(5);
  scene.add(s);
  return s;
});

// filaments from each node to that layer's brightest stars
const FIL_PER_LAYER = 6;
const filGeo = new THREE.BufferGeometry();
filGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(NL * FIL_PER_LAYER * 6), 3).setUsage(THREE.DynamicDrawUsage));
filGeo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(NL * FIL_PER_LAYER * 6), 3).setUsage(THREE.DynamicDrawUsage));
const filaments = new THREE.LineSegments(filGeo, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.5, blending: THREE.AdditiveBlending, depthWrite: false }));
filaments.frustumCulled = false;
scene.add(filaments);
let filList = [];   // [layer, feature, strength]

// ---------- threads: a feature and its match in the next layer ----------
// Rows are [i in L, j in L+1, decoder cosine, co-firing (Jaccard)]. Threads with a
// near-dead end are dropped: those directions barely moved from the shared init, so
// they match by cosine but never fire together.
const MIN_RATE = 1e-4;
const links = [];                        // {l, i, j, cos, co}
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
  const p = new Float32Array(links.length * 6), c = new Float32Array(links.length * 6), co = new Float32Array(links.length * 2);
  const a = new THREE.Vector3(), b = new THREE.Vector3();
  links.forEach((k, n) => {
    starPos(k.l, k.i, a).toArray(p, n * 6);
    starPos(k.l + 1, k.j, b).toArray(p, n * 6 + 3);
    const ca = layerColor(k.l), cb = layerColor(k.l + 1);
    c.set([ca.r, ca.g, ca.b, cb.r, cb.g, cb.b], n * 6);
    co[n * 2] = co[n * 2 + 1] = k.co;
  });
  threadGeo.setAttribute('position', new THREE.BufferAttribute(p, 3));
  threadGeo.setAttribute('color', new THREE.BufferAttribute(c, 3));
  threadGeo.setAttribute('aCo', new THREE.BufferAttribute(co, 1));
  threadGeo.setAttribute('aGlow', new THREE.BufferAttribute(new Float32Array(links.length * 2), 1).setUsage(THREE.DynamicDrawUsage));
  threadGeo.setAttribute('aSel', new THREE.BufferAttribute(new Float32Array(links.length * 2), 1).setUsage(THREE.DynamicDrawUsage));
}
const threadMat = new THREE.ShaderMaterial({
  vertexShader: /* glsl */`
    attribute vec3 color; attribute float aCo; attribute float aGlow; attribute float aSel;
    varying vec3 vColor; varying float vCo; varying float vGlow; varying float vSel;
    void main() { vColor = color; vCo = aCo; vGlow = aGlow; vSel = aSel;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
  fragmentShader: /* glsl */`
    uniform float uAll;
    varying vec3 vColor; varying float vCo; varying float vGlow; varying float vSel;
    void main() {
      float a = uAll * 0.07 * vCo * vCo + vGlow * 0.85 + vSel * 0.9;
      gl_FragColor = vec4(mix(vColor, vec3(1.0), vSel * 0.35 + vGlow * 0.3), a);
    }`,
  uniforms: { uAll: { value: 0 } },
  transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
});
const threadLines = new THREE.LineSegments(threadGeo, threadMat);
threadLines.frustumCulled = false;
scene.add(threadLines);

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
  for (const id of ['off', 'active', 'all']) $(`threads-${id}`).classList.toggle('on', id === m);
  threadLines.visible = m !== 'off';
  threadMat.uniforms.uAll.value = m === 'all' ? 1 : 0;
}

function markChain(sel) {
  const a = threadGeo.attributes.aSel.array;
  a.fill(0);
  if (sel) for (const s of chain(sel.l, sel.i)) if (s.link) a[s.link.n * 2] = a[s.link.n * 2 + 1] = 1;
  threadGeo.attributes.aSel.needsUpdate = true;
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
  g.strokeStyle = 'white'; g.lineWidth = 5;
  g.beginPath(); g.arc(64, 64, 52, 0, Math.PI * 2); g.stroke();
  return new THREE.CanvasTexture(c);
}
const marker = new THREE.Sprite(new THREE.SpriteMaterial({ map: ringTexture(), blending: THREE.AdditiveBlending, depthWrite: false, transparent: true }));
marker.visible = false;
scene.add(marker);

// ---------- playback state ----------
const S = { prompt: 0, tok: 0, playing: true, speed: 1, fly: false, sel: null, hover: null, clock: 0, hold: 0, threads: 'active' };
const trace = () => traces[S.prompt];

function norm(l, i, v) { return Math.min(1.5, v / (layers[l].peak[i] || v || 1)); }
function actOf(tk, l, i) {
  const [idx, val] = tk.acts[l];
  const j = idx.indexOf(i);
  return j < 0 ? 0 : val[j];
}

function setToken(t, pushTrail = true) {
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
  const tk = tr.tokens[t];
  filList = [];
  for (let l = 0; l < NL; l++) {
    const L = layers[l], [idx, val] = tk.acts[l];
    L.target.fill(0);
    const c = new THREE.Vector3(); let w = 0;
    const ranked = [];
    for (let j = 0; j < idx.length; j++) {
      const a = norm(l, idx[j], val[j]);
      L.target[idx[j]] = a;
      const ww = a * a;
      c.add(starPos(l, idx[j]).multiplyScalar(ww)); w += ww;
      ranked.push([idx[j], a]);
    }
    if (w > 0) nodeTargets[l].copy(c.divideScalar(w));
    ranked.sort((x, y) => y[1] - x[1]);
    ranked.slice(0, FIL_PER_LAYER).forEach(([i, a]) => filList.push([l, i, a]));
  }
  renderTranscript();
  renderNow(tk);
  if (S.sel) renderCard();
}

// ---------- HUD ----------
function renderTranscript() {
  const tr = trace(), el = $('transcript');
  if (el.dataset.prompt !== String(S.prompt)) {
    el.dataset.prompt = S.prompt;
    el.innerHTML = tr.tokens.map((tk, t) => `<span data-t="${t}" class="${t >= tr.n_prompt ? 'gen' : ''}">${esc(tk.text)}</span>`).join('');
  }
  const spans = el.children;
  for (let t = 0; t < spans.length; t++) {
    const s = spans[t];
    s.classList.toggle('past', t < S.tok);
    s.classList.toggle('cur', t === S.tok);
    if (S.sel) {
      const a = norm(S.sel.l, S.sel.i, actOf(tr.tokens[t], S.sel.l, S.sel.i));
      s.style.background = a > 0 ? layerCss(S.sel.l, Math.min(0.75, 0.15 + a * 0.5)) : '';
      s.style.color = a > 0 ? '#fff' : '';
    } else { s.style.background = ''; s.style.color = ''; }
  }
  spans[S.tok]?.scrollIntoView({ block: 'nearest' });
}

function featName(l, i) {
  const lab = layers[l].labels[i];
  return lab ? esc(lab) : '';
}

function renderNow(tk) {
  $('next').innerHTML = tk.next.map(([s, p]) =>
    `<div class="next"><span class="tok">${show(JSON.stringify(s).slice(1, -1))}</span><span class="p">${(p * 100).toFixed(1)}%</span></div>
     <div class="bar" style="width:${p * 100}%;background:var(--accent);opacity:.6"></div>`).join('');
  let html = '';
  for (let l = NL - 1; l >= 0; l--) {
    const [idx, val] = tk.acts[l];
    const top = idx.map((i, j) => [i, norm(l, i, val[j])]).sort((a, b) => b[1] - a[1]).slice(0, 3);
    html += `<div class="layer-group">` + top.map(([i, a]) =>
      `<div class="row" data-l="${l}" data-i="${i}"><span class="lid" style="color:${layerCss(l)}">L${l}</span>
        <div><div class="name"><span class="fid">#${i}</span>${featName(l, i)}</div>
        <div class="bar" style="width:${Math.min(100, a * 70)}%;background:${layerCss(l)}"></div></div></div>`).join('') + `</div>`;
  }
  $('now').innerHTML = html;
}

async function renderCard() {
  const card = $('card');
  if (!S.sel) { card.classList.remove('show'); return; }
  const { l, i } = S.sel, L = layers[l];
  card.classList.add('show');
  const now = actOf(trace().tokens[S.tok], l, i);
  const head = `<h3 style="color:${layerCss(l)}">${L.labels[i] ? esc(L.labels[i]) : `L${l} #${i}`}</h3>
    <dl class="num">
      ${L.labels[i] ? `<dt>Feature</dt><dd>L${l} #${i}</dd>` : ''}
      <dt>Firing rate</dt><dd>${(L.rate[i] * 100).toFixed(3)}% of tokens</dd>
      <dt>Peak activation</dt><dd>${L.peak[i].toFixed(2)}</dd>
      <dt>Current activation</dt><dd>${now.toFixed(2)}</dd>
    </dl>${threadTable(l, i)}<h2>Top contexts</h2>`;
  $('card-body').innerHTML = head + `<div class="ex">Loading…</div>`;
  const ex = (await examples(l))[i];
  if (S.sel?.l !== l || S.sel?.i !== i) return;
  $('card-body').innerHTML = head + (ex.length ? ex.map(([a, left, tok, right]) =>
    `<div class="ex"><span class="act num">${a.toFixed(2)}</span>…${show(left)}<mark style="color:${layerCss(l)}">${show(tok)}</mark>${show(right)}…</div>`).join('')
    : `<div class="ex">Never fired in 500k tokens.</div>`);
}

function threadTable(l, i) {
  const c = chain(l, i);
  if (c.length < 2) return '';
  const tk = trace().tokens[S.tok];
  return `<h2>Matches in other layers</h2><table class="thread num">
    <tr><th>Feature</th><th title="Decoder cosine with the previous layer's match">Cosine</th><th title="Of tokens where either fires, the share where both do (8k held-out tokens)">Co-firing</th><th>Now</th></tr>` +
    c.map(s => `<tr data-l="${s.l}" data-i="${s.i}" class="${s.l === l ? 'self' : ''}">
      <td style="color:${layerCss(s.l)}">L${s.l} #${s.i}</td>
      <td>${s.link ? s.link.cos.toFixed(2) : ''}</td>
      <td>${s.link ? Math.round(s.link.co * 100) + '%' : ''}</td>
      <td>${actOf(tk, s.l, s.i) ? actOf(tk, s.l, s.i).toFixed(2) : ''}</td></tr>`).join('') + `</table>`;
}

function select(sel) {
  S.sel = sel;
  markChain(sel);
  marker.visible = !!sel;
  if (sel) {
    starPos(sel.l, sel.i, marker.position);
    marker.material.color = layerColor(sel.l).lerp(new THREE.Color(1, 1, 1), 0.3);
  }
  renderTranscript();
  renderCard();
}

// prompt picker
$('prompt').innerHTML = traces.map((t, k) => `<option value="${k}">${esc(t.prompt.slice(0, 48))}…</option>`).join('');
$('prompt').onchange = e => { S.prompt = +e.target.value; S.tok = 0; setToken(0, false); };
$('play').onclick = () => setPlaying(!S.playing);
$('prev').onclick = () => { setPlaying(false); setToken(S.tok - 1); };
$('nextbtn').onclick = () => { setPlaying(false); setToken(S.tok + 1); };
$('speed').oninput = e => { S.speed = +e.target.value; $('speed-out').textContent = `${S.speed}×`; };
$('clear').onclick = () => select(null);
for (const m of ['off', 'active', 'all']) $(`threads-${m}`).onclick = () => setThreadMode(m);
$('card-body').onclick = e => { const r = e.target.closest('tr[data-l]'); if (r) select({ l: +r.dataset.l, i: +r.dataset.i }); };
$('transcript').onclick = e => { const t = e.target.dataset?.t; if (t != null) { setPlaying(false); setToken(+t); } };
$('now').onclick = e => { const r = e.target.closest('.row'); if (r) select({ l: +r.dataset.l, i: +r.dataset.i }); };
$('mode-orbit').onclick = () => setFly(false);
$('mode-fly').onclick = () => setFly(true);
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
  if (e.target.tagName === 'SELECT' || e.target.id === 'cmd-input') return;
  if (e.key === '/' || ((e.metaKey || e.ctrlKey) && e.key === 'k')) { e.preventDefault(); openCmd(); return; }
  if (e.code === 'Space') { e.preventDefault(); setPlaying(!S.playing); }
  else if (e.code === 'ArrowRight') { setPlaying(false); setToken(S.tok + 1); }
  else if (e.code === 'ArrowLeft') { setPlaying(false); setToken(S.tok - 1); }
  else if (e.code === 'KeyF') setFly(!S.fly);
  else if (e.code === 'KeyT') setThreadMode({ off: 'active', active: 'all', all: 'off' }[S.threads]);
  else if (e.code === 'Escape') select(null);
});

// ---------- command bar ----------
// "L4 #6109" / "l4 6109" → that feature; "L4" → that layer; "#6109" → that index in
// every layer; anything else → labels containing every word.
const labelIndex = layers.flatMap(L => Object.entries(L.labels).map(([i, lab]) => ({ l: L.l, i: +i, lab, low: lab.toLowerCase() })));
const cmd = { results: [], active: 0 };

function search(q) {
  q = q.trim();
  if (!q) return [];
  let m;
  if ((m = q.match(/^l\s*([0-5])\s*#?\s*(\d+)$/i)) && +m[2] < layers[+m[1]].M) return [{ l: +m[1], i: +m[2] }];
  if ((m = q.match(/^l\s*([0-5])$/i))) return [{ l: +m[1], layer: true }];
  if ((m = q.match(/^#?(\d+)$/)) && +m[1] < layers[0].M) return layers.map(L => ({ l: L.l, i: +m[1] }));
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
  if (!cmd.results.length) { el.innerHTML = `<div class="cmd-empty">No matches</div>`; return; }
  el.innerHTML = cmd.results.map((r, k) => {
    const L = layers[r.l];
    const id = r.layer ? `L${r.l}` : `L${r.l} #${r.i}`;
    const lab = r.layer ? `Layer ${r.l}, after block ${r.l}` : (L.labels[r.i] ? esc(L.labels[r.i]) : '');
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
    $('card').scrollIntoView({ block: 'start', behavior: 'smooth' });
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
  const tip = $('tip');
  tip.style.left = e.clientX + 14 + 'px'; tip.style.top = e.clientY + 12 + 'px';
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
  // prefer a lit star among the first few hits, else the nearest to the ray
  let best = null, score = Infinity;
  for (const h of hits.slice(0, 12)) {
    const l = h.object.userData.layer, g = layers[l].glow[h.index];
    const s = h.distanceToRay - g * 2 + (h.distance - (hits[0]?.distance ?? 0)) * 0.01;
    if (s < score) { score = s; best = { l, i: h.index }; }
  }
  S.hover = best;
  const tip = $('tip');
  if (best) {
    tip.style.display = 'block';
    tip.innerHTML = `<b style="color:${layerCss(best.l)}">L${best.l} #${best.i}</b> ${featName(best.l, best.i)}`;
    renderer.domElement.style.cursor = 'pointer';
  } else { tip.style.display = 'none'; renderer.domElement.style.cursor = ''; }
}

// ---------- loop ----------
addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight); composer.setSize(innerWidth, innerHeight);
});

const tmp = new THREE.Vector3(), look = new THREE.Vector3();
let flyU = 0;
const clock = new THREE.Clock();
setToken(0, false);
nodes.forEach((n, l) => n.copy(nodeTargets[l]));
$('loading').remove();

function frame() {
  const dt = Math.min(clock.getDelta(), 0.05), time = clock.elapsedTime;

  // playback
  if (S.playing) {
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

  // a thread lights when the feature is active at both of its ends
  if (S.threads !== 'off') {
    const tg = threadGeo.attributes.aGlow.array;
    for (const k of links) {
      const g = Math.min(layers[k.l].glow[k.i], layers[k.l + 1].glow[k.j]);
      tg[k.n * 2] = tg[k.n * 2 + 1] = Math.min(1, g);
    }
    threadGeo.attributes.aGlow.needsUpdate = true;
  }

  // path nodes ease toward this token's positions
  for (let l = 0; l < NL; l++) { nodes[l].lerp(nodeTargets[l], 0.12); nodeSprites[l].position.copy(nodes[l]); }
  rebuildCurve();
  path.material.uniforms.uTime.value = time;
  for (const tl of trails) {
    tl.userData.age = Math.min(TRAILS, tl.userData.age + dt * S.speed / 0.55);
    tl.material.uniforms.uOpacity.value = 0.28 * Math.max(0, 1 - tl.userData.age / TRAILS);
  }

  // filaments
  const fp = filGeo.attributes.position.array, fc = filGeo.attributes.color.array;
  fp.fill(0); fc.fill(0);
  filList.forEach(([l, i, a], k) => {
    nodes[l].toArray(fp, k * 6);
    starPos(l, i, tmp).toArray(fp, k * 6 + 3);
    const c = layerColor(l).multiplyScalar(Math.min(1, a) * 0.9);
    fc.set([c.r * 0.4, c.g * 0.4, c.b * 0.4, c.r, c.g, c.b], k * 6);
  });
  filGeo.attributes.position.needsUpdate = true;
  filGeo.attributes.color.needsUpdate = true;

  // marker
  marker.scale.setScalar(3.4);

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

  // layer tags
  for (const L of layers) {
    tmp.set(-R * 1.25, R * 0.95, layerZ(L.l)).project(camera);
    const vis = tmp.z < 1 && Math.abs(tmp.x) < 1.1 && Math.abs(tmp.y) < 1.1;
    L.tag.style.display = vis ? 'block' : 'none';
    if (vis) L.tag.style.transform = `translate(${(tmp.x + 1) / 2 * innerWidth}px, ${(1 - tmp.y) / 2 * innerHeight}px)`;
  }

  if (mouseMoved) { pick(); mouseMoved = false; }
  composer.render();
  requestAnimationFrame(frame);
}
frame();
