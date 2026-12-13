// 3D scenes (three.js) for the presentation.
// Each scene is initialized lazily the first time its slide becomes
// visible, and only renders while that slide is present.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

// Bilingual UI: the Spanish deck sets lang="es", the English deck lang="en".
const LANG = document.documentElement.lang.startsWith('en') ? 'en' : 'es';
const tr = (en, es) => (LANG === 'en' ? en : es);

const C = {
  navy: 0x14213d,
  orange: 0xff9a3c,
  blue: 0x6fa8ff,
  green: 0x7ddc8a,
  gray: 0x5a6680,
  white: 0xf2f5fb,
  purple: 0xb48cff,
};

// ---------- utilities ----------
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function randn(rng) {
  let u = 0;
  while (u === 0) u = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
}
const expit = (x) => 1 / (1 + Math.exp(-x));

function revealScale() {
  try { return window.Reveal?.getScale?.() || 1; } catch { return 1; }
}

// What each scene shows, for screen readers (the canvas itself is opaque to them).
const DESCRIPTIONS = {
  hero: [tr('Animated network: many associations drawn in blue, and one causal path from T to Y drawn in orange.', 'Red animada: muchas asociaciones en azul y un único camino causal de T a Y en naranja.'), true],
  dag: [tr('Interactive 3D causal graph with nodes T, Y, X, U and M. Buttons adjust for X, adjust for M or apply do(T); the status box lists which paths from T to Y stay open.', 'Grafo causal 3D interactivo con nodos T, Y, X, U y M. Los botones ajustan por X, ajustan por M o aplican do(T); el recuadro indica qué caminos de T a Y quedan abiertos.')],
  propensity: [tr('Interactive 3D surface of the propensity score over two covariates, with treated units in orange and controls in blue; a slider sets the confounding strength and the status box reports the largest IPW weight and the effective sample size.', 'Superficie 3D interactiva del puntaje de propensión sobre dos covariables, con tratados en naranja y controles en azul; un deslizador fija la fuerza de la confusión y el recuadro informa el peso IPW máximo y el tamaño efectivo de muestra.')],
  bayes: [tr('Interactive 3D view of a posterior distribution.', 'Vista 3D interactiva de una distribución posterior.')],
  adjust: [tr('Interactive 3D point cloud of recovery against dose and severity. It opens on the 2-D shadow, where more dose looks harmful; slicing at one severity or fitting a plane shows the positive effect of dose.', 'Nube 3D interactiva de recuperación frente a dosis y gravedad.')],
  rdd2: [tr('Interactive 3D surface of the chance of enrolling in university over two running variables, the exam score and the SISBEN poverty score, with two eligibility cutoffs forming two edges.', 'Superficie 3D interactiva de la probabilidad de matricularse en la universidad sobre dos variables de asignación, el puntaje del examen y el SISBEN, con dos umbrales que forman dos bordes.')],
};
// Respect the operating system's "reduce motion" setting: decorative motion stops, interaction stays.
const REDUCE_MOTION = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false;

function makeRenderer(el) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setClearColor(0x000000, 0);
  const [desc, decorative] = DESCRIPTIONS[el.dataset.three] || [tr('Interactive 3D scene.', 'Escena 3D interactiva.')];
  renderer.domElement.setAttribute('role', 'img');
  renderer.domElement.setAttribute('aria-label', desc + (decorative ? '' : tr(' Drag to rotate, scroll to zoom.', ' Arrastra para rotar, desplaza para acercar.')));
  el.prepend(renderer.domElement);
  el._threeRenderer = renderer; // so it can be released if the factory fails halfway
  return renderer;
}

function label(text, { color = '#ffffff', size = 0.55, italic = true } = {}) {
  const c = document.createElement('canvas');
  c.width = 512; c.height = 128;
  const ctx = c.getContext('2d');
  ctx.font = `${italic ? 'italic ' : ''}600 76px "Source Sans 3", Georgia, serif`;
  ctx.fillStyle = color;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.shadowColor = 'rgba(0,0,0,0.7)';
  ctx.shadowBlur = 10;
  ctx.fillText(text, 256, 64);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false }));
  s.scale.set(size * 4, size, 1);
  s.renderOrder = 10;
  return s;
}

function arrow(from, to, color, rFrom = 0.45, rTo = 0.45) {
  const dir = new THREE.Vector3().subVectors(to, from).normalize();
  const start = from.clone().addScaledVector(dir, rFrom);
  const end = to.clone().addScaledVector(dir, -rTo);
  const L = start.distanceTo(end);
  const headL = 0.34;
  const mat = new THREE.MeshStandardMaterial({
    color, emissive: color, emissiveIntensity: 0.35, transparent: true, opacity: 1,
  });
  const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.05, L - headL, 14), mat);
  const head = new THREE.Mesh(new THREE.ConeGeometry(0.15, headL, 20), mat);
  shaft.position.y = (L - headL) / 2;
  head.position.y = L - headL / 2;
  const g = new THREE.Group();
  g.add(shaft, head);
  g.position.copy(start);
  g.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
  g.userData = { mat, start, end };
  return g;
}

function addLights(scene) {
  scene.add(new THREE.AmbientLight(0xffffff, 0.65));
  const d = new THREE.DirectionalLight(0xffffff, 1.4);
  d.position.set(4, 8, 6);
  scene.add(d);
  const d2 = new THREE.DirectionalLight(0x88aaff, 0.5);
  d2.position.set(-6, -2, -4);
  scene.add(d2);
}

function overlay(el, html) {
  const div = document.createElement('div');
  div.className = 'overlay';
  div.innerHTML = html;
  el.appendChild(div);
  return div;
}
function statusBox(el) {
  const div = document.createElement('div');
  div.className = 'status';
  el.appendChild(div);
  return div;
}
function hint(el, text) {
  const div = document.createElement('div');
  div.className = 'hint';
  div.textContent = text;
  el.appendChild(div);
}

// ---------- Scene 1: cover causal network ----------
// A web of associations (blue) with one highlighted causal path T → … → Y.
function heroScene(el) {
  const renderer = makeRenderer(el);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 100);
  camera.position.set(0, 0, 15);
  addLights(scene);

  const rng = mulberry32(7);
  const group = new THREE.Group();
  group.position.x = 6.3; // keep the network to the right of the title text
  group.scale.setScalar(0.84);
  scene.add(group);

  const N = 70;
  const pts = [];
  for (let i = 0; i < N; i++) {
    // layers along x to suggest a causal ordering (DAG)
    const x = -6 + (12 * i) / (N - 1) + randn(rng) * 0.4;
    const r = 3.2 * Math.sqrt(rng());
    const th = 2 * Math.PI * rng();
    pts.push(new THREE.Vector3(x, r * Math.cos(th), r * Math.sin(th)));
  }

  // edges: each node points to 2 nearby later nodes (acyclicity)
  const edges = [];
  for (let i = 0; i < N; i++) {
    const cand = [];
    for (let j = i + 1; j < N; j++) cand.push([pts[i].distanceTo(pts[j]), j]);
    cand.sort((a, b) => a[0] - b[0]);
    cand.slice(0, 2).forEach(([, j]) => edges.push([i, j]));
  }

  // highlighted causal path: shortest directed path (BFS) from an early node T to a late node Y
  const out = Array.from({ length: N }, () => []);
  edges.forEach(([i, j]) => out[i].push(j));
  function bfs(s) {
    const prev = new Array(N).fill(-1), seen = new Array(N).fill(false), q = [s];
    seen[s] = true;
    while (q.length) { const u = q.shift(); for (const v of out[u]) if (!seen[v]) { seen[v] = true; prev[v] = u; q.push(v); } }
    return prev;
  }
  let path = [];
  for (let s = 6; s < 24 && !path.length; s++) {
    const prev = bfs(s);
    let best = null;
    for (let t = N - 1; t >= Math.floor(0.8 * N); t--) {
      if (prev[t] < 0) continue;
      const p = [t]; while (p[0] !== s) p.unshift(prev[p[0]]);
      if (p.length >= 4 && p.length <= 9 && (!best || p.length < best.length)) best = p;
    }
    if (best) path = best;
  }
  const onPath = new Set(path);
  const T = path[0], Y = path[path.length - 1];

  const nodeGeo = new THREE.SphereGeometry(0.11, 16, 16);
  pts.forEach((p, i) => {
    if (onPath.has(i) && (i === T || i === Y)) return; // drawn larger below
    const col = onPath.has(i) ? 0xffc48a : C.blue;
    const m = new THREE.Mesh(nodeGeo, new THREE.MeshStandardMaterial({ color: col, emissive: col, emissiveIntensity: 0.8 }));
    m.position.copy(p);
    group.add(m);
  });

  const pos = new Float32Array(edges.length * 6);
  edges.forEach(([i, j], k) => {
    pos.set([pts[i].x, pts[i].y, pts[i].z, pts[j].x, pts[j].y, pts[j].z], k * 6);
  });
  const lg = new THREE.BufferGeometry();
  lg.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  group.add(new THREE.LineSegments(lg, new THREE.LineBasicMaterial({ color: 0x8fb4ff, transparent: true, opacity: 0.22 })));

  if (path.length) {
    // thin glowing arrows along the path
    const pathMat = new THREE.MeshStandardMaterial({ color: C.orange, emissive: C.orange, emissiveIntensity: 0.6 });
    for (let k = 0; k + 1 < path.length; k++) {
      const a = pts[path[k]], b = pts[path[k + 1]];
      const dir = new THREE.Vector3().subVectors(b, a).normalize();
      const start = a.clone().addScaledVector(dir, k === 0 ? 0.3 : 0.12);
      const end = b.clone().addScaledVector(dir, k + 2 === path.length ? -0.3 : -0.12);
      const L = start.distanceTo(end);
      if (L < 0.15) continue;
      const headL = Math.min(0.24, 0.4 * L);
      const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.035, L - headL, 10), pathMat);
      const head = new THREE.Mesh(new THREE.ConeGeometry(0.1, headL, 14), pathMat);
      shaft.position.y = (L - headL) / 2;
      head.position.y = L - headL / 2;
      const g = new THREE.Group();
      g.add(shaft, head);
      g.position.copy(start);
      g.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
      group.add(g);
    }
    // T (treatment) and Y (outcome) as larger labeled nodes
    const big = new THREE.SphereGeometry(0.27, 24, 24);
    [[T, C.orange, '#ffb26b', 'T'], [Y, C.green, '#9be7a6', 'Y']].forEach(([i, col, css, txt]) => {
      const m = new THREE.Mesh(big, new THREE.MeshStandardMaterial({ color: col, emissive: col, emissiveIntensity: 0.55 }));
      m.position.copy(pts[i]);
      group.add(m);
      const l = label(txt, { color: css, size: 0.62 });
      l.position.copy(pts[i]).add(new THREE.Vector3(0, 0.62, 0));
      group.add(l);
    });
  }

  // faint pulses wander the whole web ("associations")...
  const P = 50;
  const pulseGeo = new THREE.SphereGeometry(0.05, 10, 10);
  const pulseMat = new THREE.MeshBasicMaterial({ color: 0xbcd3ff, transparent: true, opacity: 0.75 });
  const pulses = [];
  for (let k = 0; k < P; k++) {
    const m = new THREE.Mesh(pulseGeo, pulseMat);
    group.add(m);
    pulses.push({ m, e: edges[Math.floor(rng() * edges.length)], t: rng(), v: 0.25 + rng() * 0.4 });
  }
  // ...while bright pulses travel the causal path from T to Y
  const flowGeo = new THREE.SphereGeometry(0.085, 12, 12);
  const flowMat = new THREE.MeshBasicMaterial({ color: 0xffe2bf });
  const flows = path.length > 1
    ? Array.from({ length: 4 }, (_, k) => { const m = new THREE.Mesh(flowGeo, flowMat); group.add(m); return { m, u: (k * (path.length - 1)) / 4 }; })
    : [];

  let mx = 0, my = 0;
  el.addEventListener('pointermove', (ev) => {
    const r = el.getBoundingClientRect();
    mx = ((ev.clientX - r.left) / r.width - 0.5) * 2;
    my = ((ev.clientY - r.top) / r.height - 0.5) * 2;
  });

  return {
    renderer, scene, camera,
    tick(t, dt) {
      group.rotation.x = 0.25 * Math.sin(t * 0.15);
      group.rotation.y += dt * 0.08;
      camera.position.x += (mx * 1.5 - camera.position.x) * 0.03;
      camera.position.y += (-my * 1.0 - camera.position.y) * 0.03;
      camera.lookAt(0, 0, 0);
      for (const p of pulses) {
        p.t += dt * p.v;
        if (p.t > 1) {
          // continue along an edge leaving the arrival node, if one exists
          const nxt = edges.filter((e) => e[0] === p.e[1]);
          p.e = nxt.length ? nxt[Math.floor(rng() * nxt.length)] : edges[Math.floor(rng() * edges.length)];
          p.t = 0;
        }
        p.m.position.lerpVectors(pts[p.e[0]], pts[p.e[1]], p.t);
      }
      const segs = path.length - 1;
      for (const f of flows) {
        f.u = (f.u + dt * 0.55) % segs;
        const k = Math.floor(f.u);
        f.m.position.lerpVectors(pts[path[k]], pts[path[k + 1]], f.u - k);
      }
    },
  };
}

// ---------- Scene 2: DAG with do(T) surgery ----------
function dagScene(el) {
  const renderer = makeRenderer(el);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 100);
  camera.position.set(0.5, 2.2, 10.5);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.target.set(0, 0.1, 0);
  controls.saveState(); // Reset returns to this framing
  addLights(scene);

  const P = {
    T: new THREE.Vector3(-3.3, 0, 0),
    M: new THREE.Vector3(0, 0, 0.3),
    Y: new THREE.Vector3(3.3, 0, 0),
    X: new THREE.Vector3(-0.3, -2.1, 1.6),
    U: new THREE.Vector3(0, 2.5, -1.3),
  };
  const nodeColor = { T: C.orange, M: C.blue, Y: C.green, X: 0xc9d3e6, U: C.purple };
  const nodes = {};
  for (const k of Object.keys(P)) {
    const g = new THREE.Group();
    g.position.copy(P[k]);
    const mat = new THREE.MeshStandardMaterial({
      color: nodeColor[k], emissive: nodeColor[k], emissiveIntensity: 0.25,
      roughness: 0.35, metalness: 0.1, transparent: k === 'U', opacity: k === 'U' ? 0.35 : 1,
    });
    const sphere = new THREE.Mesh(new THREE.SphereGeometry(0.45, 32, 32), mat);
    sphere.userData.node = k;
    g.add(sphere);
    if (k === 'U') {
      const wire = new THREE.Mesh(new THREE.SphereGeometry(0.47, 14, 10), new THREE.MeshBasicMaterial({ color: C.purple, wireframe: true, transparent: true, opacity: 0.6 }));
      g.add(wire);
    }
    const ring = new THREE.Mesh(new THREE.TorusGeometry(0.68, 0.045, 12, 48), new THREE.MeshBasicMaterial({ color: 0xffffff }));
    ring.visible = false;
    g.add(ring);
    const box = new THREE.Mesh(new THREE.BoxGeometry(0.85, 0.85, 0.85), new THREE.MeshStandardMaterial({ color: C.orange, emissive: C.orange, emissiveIntensity: 0.5 }));
    box.visible = false;
    box.userData.node = k;
    g.add(box);
    const lab = label(k === 'U' ? tr('U (unobs.)', 'U (no obs.)') : k, { size: 0.5 });
    lab.position.set(0, 0.85, 0);
    g.add(lab);
    scene.add(g);
    nodes[k] = { g, sphere, ring, box, lab };
  }
  const doLabel = label('do(T = t)', { color: '#ffd2a0', size: 0.42, italic: false });
  doLabel.position.set(0, -0.9, 0);
  doLabel.visible = false;
  nodes.T.g.add(doLabel);

  const E = [['X', 'T'], ['X', 'Y'], ['U', 'T'], ['U', 'Y'], ['T', 'M'], ['M', 'Y']];
  const edges = {};
  for (const [a, b] of E) {
    const ar = arrow(P[a], P[b], C.gray);
    scene.add(ar);
    edges[a + b] = ar;
  }

  // pulses
  const pulseGeo = new THREE.SphereGeometry(0.09, 12, 12);
  const pulses = [];
  for (const key of Object.keys(edges)) {
    for (let k = 0; k < 3; k++) {
      const m = new THREE.Mesh(pulseGeo, new THREE.MeshBasicMaterial({ color: 0xffffff }));
      scene.add(m);
      pulses.push({ m, key, t: k / 3 });
    }
  }

  const ui = overlay(el, `
    <button data-k="doT">${tr('do(T): intervene', 'do(T): intervenir')}</button>
    <button data-k="adjX">${tr('Adjust for X', 'Ajustar por X')}</button>
    <button data-k="adjM">${tr('Adjust for M', 'Ajustar por M')}</button>
    <button data-k="reset">${tr('Reset', 'Reiniciar')}</button>`);
  const status = statusBox(el);
  hint(el, tr('Drag to rotate · scroll to zoom · click T, X or M', 'Arrastra para rotar · rueda para zoom · clic en T, X o M'));

  const S = { doT: false, adjX: false, adjM: false };
  const litColor = {};

  function update() {
    const bd1 = !S.doT && !S.adjX; // T <- X -> Y
    const bd2 = !S.doT;            // T <- U -> Y
    const causal = !S.adjM;        // T -> M -> Y
    const set = (key, color, opacity = 1) => {
      const m = edges[key].userData.mat;
      m.color.setHex(color); m.emissive.setHex(color); m.opacity = opacity;
      litColor[key] = opacity > 0.5 && color !== C.gray ? color : null;
    };
    set('XT', S.doT ? C.gray : bd1 ? C.orange : C.gray, S.doT ? 0.06 : 1);
    set('UT', S.doT ? C.gray : C.orange, S.doT ? 0.06 : 1);
    set('XY', bd1 ? C.orange : C.gray, 1);
    set('UY', bd2 ? C.orange : C.gray, 1);
    set('TM', causal ? C.green : C.gray, 1);
    set('MY', causal ? C.green : C.gray, 1);
    nodes.X.ring.visible = S.adjX;
    nodes.M.ring.visible = S.adjM;
    nodes.T.box.visible = S.doT;
    nodes.T.sphere.visible = !S.doT;
    doLabel.visible = S.doT;
    ui.querySelectorAll('button[data-k]').forEach((b) => b.classList.toggle('on', !!S[b.dataset.k]));

    const opened = () => `<span class="bad">${tr('open', 'abierto')}</span>`;
    const blocked = () => `<span class="ok">${tr('blocked', 'bloqueado')}</span>`;
    const tag = (isOpen) => (isOpen ? opened() : blocked());
    // A causal path being open is good news; a backdoor being open is bad news.
    const causalTag = (isOpen) => (isOpen
      ? `<span class="ok">${tr('open', 'abierto')}</span>`
      : `<span class="bad">${tr('blocked', 'bloqueado')}</span>`);
    let verdict;
    if (S.adjM) verdict = `<span class="bad">${tr('Overadjustment', 'Sobrecontrol')}:</span> ${tr('conditioning on the mediator M blocks exactly the effect we want to measure.', 'condicionar en el mediador M bloquea justo el efecto que queremos medir.')}`;
    else if (S.doT) verdict = `<span class="ok">${tr('Graph surgery', 'Cirugía del grafo')}:</span> ${tr('arrows into T are deleted. No backdoor remains — this is what randomization does.', 'se borran las flechas hacia T. No queda ninguna puerta trasera; es lo que hace un experimento aleatorizado.')}`;
    else if (bd2) verdict = `<b>U</b> ${tr('is unobserved: no backdoor adjustment identifies the effect.', 'no se observa: ningún ajuste por puerta trasera identifica el efecto. La <b>puerta frontal</b> vía M sí lo identifica.')}`;
    status.innerHTML = `
      <div>${tr('Backdoor', 'Puerta trasera')} T ← X → Y: ${tag(bd1)}</div>
      <div>${tr('Backdoor', 'Puerta trasera')} T ← U → Y: ${tag(bd2)}</div>
      <div>${tr('Causal path', 'Camino causal')} T → M → Y: ${causalTag(causal)}</div>
      <div style="margin-top:6px">${verdict}</div>`;
  }
  ui.addEventListener('click', (ev) => {
    const k = ev.target.closest('button')?.dataset.k;
    if (!k) return;
    if (k === 'reset') { S.doT = S.adjX = S.adjM = false; controls.reset(); } else S[k] = !S[k];
    update();
  });

  // clicking nodes
  const ray = new THREE.Raycaster();
  let down = null;
  renderer.domElement.addEventListener('pointerdown', (ev) => { down = [ev.clientX, ev.clientY]; });
  renderer.domElement.addEventListener('pointerup', (ev) => {
    if (!down || Math.hypot(ev.clientX - down[0], ev.clientY - down[1]) > 5) return;
    const r = renderer.domElement.getBoundingClientRect();
    const v = new THREE.Vector2(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(v, camera);
    const objs = Object.values(nodes).flatMap((n) => [n.sphere, n.box]).filter((o) => o.visible);
    const hit = ray.intersectObjects(objs)[0];
    const k = hit?.object.userData.node;
    const map = { T: 'doT', X: 'adjX', M: 'adjM' };
    if (map[k]) { S[map[k]] = !S[map[k]]; update(); }
  });
  update();

  return {
    renderer, scene, camera, controls,
    tick(t, dt) {
      for (const p of pulses) {
        const col = litColor[p.key];
        p.m.visible = !!col;
        if (!col) continue;
        p.m.material.color.setHex(col === C.green ? 0xd8ffd9 : 0xffe1c2);
        p.t = (p.t + dt * 0.45) % 1;
        const { start, end } = edges[p.key].userData;
        p.m.position.lerpVectors(start, end, p.t);
      }
      nodes.U.g.rotation.y += dt * 0.4;
      nodes.X.ring.rotation.y += dt * 1.2;
      nodes.M.ring.rotation.y += dt * 1.2;
      nodes.T.box.rotation.y += dt * 0.6;
    },
  };
}

// ---------- Scene 3: propensity score surface ----------
function propensityScene(el) {
  const renderer = makeRenderer(el);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 100);
  camera.position.set(7.5, 6.5, 9);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.target.set(0, 1.3, 0);
  controls.saveState(); // Reset returns to this framing
  addLights(scene);

  const K = 1.6;   // scale X into world coordinates
  const H = 3.2;   // height at e(x) = 1
  const R = 2.5;   // domain [-R, R]
  const SEG = 60;

  const grid = new THREE.GridHelper(2 * R * K, 10, 0x40507a, 0x2a3658);
  scene.add(grid);
  const axisMat = new THREE.LineBasicMaterial({ color: 0x8ea0c4 });
  const axisGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(-R * K, 0, -R * K), new THREE.Vector3(-R * K, H, -R * K)]);
  scene.add(new THREE.Line(axisGeo, axisMat));
  const top = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(-R * K, H, -R * K), new THREE.Vector3(R * K, H, -R * K)]), new THREE.LineDashedMaterial({ color: 0x8ea0c4, dashSize: 0.2, gapSize: 0.15 }));
  top.computeLineDistances();
  scene.add(top);
  const lx = label('X₁', { size: 0.45 }); lx.position.set(R * K + 0.6, 0, 0); scene.add(lx);
  const lz = label('X₂', { size: 0.45 }); lz.position.set(0, 0, R * K + 0.6); scene.add(lz);
  const le = label('e(X)', { size: 0.45 }); le.position.set(-R * K, H + 0.5, -R * K); scene.add(le);
  const l1 = label('1', { size: 0.35, italic: false }); l1.position.set(-R * K - 0.4, H, -R * K); scene.add(l1);

  const geo = new THREE.PlaneGeometry(2 * R * K, 2 * R * K, SEG, SEG);
  geo.rotateX(-Math.PI / 2);
  const colors = new Float32Array(geo.attributes.position.count * 3);
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  const surf = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({
    vertexColors: true, side: THREE.DoubleSide, transparent: true, opacity: 0.62, roughness: 0.6,
  }));
  const wire = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color: 0xffffff, wireframe: true, transparent: true, opacity: 0.07 }));
  scene.add(surf, wire);

  const n = 300;
  const rng = mulberry32(2026);
  const data = Array.from({ length: n }, () => ({ x1: randn(rng), x2: randn(rng), u: rng() }));
  const inst = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 12, 12), new THREE.MeshStandardMaterial({ roughness: 0.4 }), n);
  scene.add(inst);

  const ui = overlay(el, `
    <label>${tr('Confounding', 'Confusión')} γ <input type="range" min="0" max="4" step="0.1" value="1"><span class="gv">1.0</span></label>
    <button data-k="w">${tr('Size = IPW weight', 'Tamaño = peso IPW')}</button>`);
  const status = statusBox(el);
  hint(el, tr('Orange: treated · blue: control · drag to rotate', 'Naranja: tratados · azul: control · arrastra para rotar'));
  const slider = ui.querySelector('input');
  const S = { gamma: 1, w: false };
  const cBlue = new THREE.Color(0x4f8cff), cOrange = new THREE.Color(0xff9a3c), tmp = new THREE.Color();
  const dummy = new THREE.Object3D();

  const e = (x1, x2) => expit(S.gamma * (x1 + 0.6 * x2));
  function update() {
    ui.querySelector('.gv').textContent = S.gamma.toFixed(1);
    ui.querySelector('button').classList.toggle('on', S.w);
    const p = geo.attributes.position;
    for (let i = 0; i < p.count; i++) {
      const x1 = p.getX(i) / K, x2 = p.getZ(i) / K;
      const v = e(x1, x2);
      p.setY(i, H * v);
      tmp.copy(cBlue).lerp(cOrange, v);
      colors.set([tmp.r, tmp.g, tmp.b], i * 3);
    }
    p.needsUpdate = true;
    geo.attributes.color.needsUpdate = true;
    geo.computeVertexNormals();

    let sw = 0, sw2 = 0, wmax = 0, extreme = 0, nt = 0;
    data.forEach((d, i) => {
      const ei = e(d.x1, d.x2);
      const T = d.u < ei ? 1 : 0;
      nt += T;
      const w = T ? 1 / ei : 1 / (1 - ei);
      sw += w; sw2 += w * w; wmax = Math.max(wmax, w);
      if (ei < 0.05 || ei > 0.95) extreme++;
      const s = S.w ? Math.min(0.55, 0.045 * Math.sqrt(w)) : 0.075;
      dummy.position.set(d.x1 * K, H * ei + 0.04, d.x2 * K);
      dummy.scale.setScalar(s);
      dummy.updateMatrix();
      inst.setMatrixAt(i, dummy.matrix);
      inst.setColorAt(i, T ? cOrange : cBlue);
    });
    inst.instanceMatrix.needsUpdate = true;
    inst.instanceColor.needsUpdate = true;
    const ess = (sw * sw) / sw2;
    status.innerHTML = `
      <div>e(x) = expit(γ·(x₁ + 0.6·x₂)), γ = <b>${S.gamma.toFixed(1)}</b></div>
      <div>${tr('Treated', 'Tratados')}: ${nt} ${tr('of', 'de')} ${n}</div>
      <div>${tr('Max IPW weight', 'Peso IPW máximo')}: <b>${wmax.toFixed(1)}</b></div>
      <div>${tr('Effective sample size', 'Tamaño muestral efectivo')}: <b>${ess.toFixed(0)}</b> ${tr('of', 'de')} ${n}</div>
      <div>${tr('Units with', 'Unidades con')} e(x) &lt; 0.05 ${tr('or', 'o')} &gt; 0.95: <b class="${wmax > 10 || extreme > 5 ? 'bad' : 'ok'}">${extreme}</b></div>
      <div style="margin-top:6px">${S.gamma > 2.5 ? `<span class="bad">${tr('Positivity nearly violated', 'Positividad casi violada')}:</span> ${tr('a few weights dominate the estimator.', 'pocos pesos dominan el estimador.')}` : (wmax > 10 || extreme > 5) ? `<span class="bad">${tr('Overlap is weakening', 'El solapamiento se debilita')}:</span> ${tr('a few weights are already large — watch the effective sample size.', 'unos pocos pesos ya son grandes — vigila el tamaño muestral efectivo.')}` : tr('Good overlap: weights are moderate.', 'Buen solapamiento: los pesos son moderados.')}</div>`;
  }
  slider.addEventListener('input', () => { S.gamma = +slider.value; update(); });
  ui.querySelector('button').addEventListener('click', () => { S.w = !S.w; update(); });
  update();

  return { renderer, scene, camera, controls, tick() {} };
}

// ---------- Scene 4: conjugate Bayesian posterior ----------
function bayesScene(el) {
  const renderer = makeRenderer(el);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 100);
  camera.position.set(6.5, 6, 8.5);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.target.set(0, 1, 0);
  controls.saveState(); // Reset returns to this framing
  addLights(scene);

  // Data: y = 1 + 2 T + e, sigma = 1, balanced design
  const rng = mulberry32(11);
  const NMAX = 500;
  const D = Array.from({ length: NMAX }, (_, i) => {
    const T = i % 2;
    return { T, y: 1 + 2 * T + randn(rng) };
  });
  const truth = [1, 2];
  const ctr = [1, 1.2]; // view center (alpha, tau)
  const K = 1.7, H = 3, SEG = 70;
  const span = 2.4;     // +/- in parameter units
  const toW = (a, t) => [(a - ctr[0]) * K, (t - ctr[1]) * K];

  scene.add(new THREE.GridHelper(2 * span * K, 12, 0x40507a, 0x2a3658));
  const la = label(tr('α (intercept)', 'α (intercepto)'), { size: 0.4 }); la.position.set(span * K + 0.3, 0, 0); scene.add(la);
  const lt = label(tr('τ (effect)', 'τ (efecto)'), { size: 0.4 }); lt.position.set(0, 0, span * K + 0.6); scene.add(lt);

  const mkSurf = (opts) => {
    const g = new THREE.PlaneGeometry(2 * span * K, 2 * span * K, SEG, SEG);
    g.rotateX(-Math.PI / 2);
    return g;
  };
  const gPost = mkSurf();
  const cols = new Float32Array(gPost.attributes.position.count * 3);
  gPost.setAttribute('color', new THREE.BufferAttribute(cols, 3));
  const post = new THREE.Mesh(gPost, new THREE.MeshStandardMaterial({ vertexColors: true, side: THREE.DoubleSide, transparent: true, opacity: 0.85, roughness: 0.5 }));
  const gPrior = mkSurf();
  const prior = new THREE.Mesh(gPrior, new THREE.MeshBasicMaterial({ color: C.blue, wireframe: true, transparent: true, opacity: 0.22 }));
  scene.add(post, prior);

  const pillar = (color, text) => {
    const g = new THREE.Group();
    const m = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.035, 1, 8), new THREE.MeshBasicMaterial({ color }));
    m.position.y = 0.5;
    const ball = new THREE.Mesh(new THREE.SphereGeometry(0.11, 16, 16), new THREE.MeshBasicMaterial({ color }));
    const lab = label(text, { size: 0.32, italic: false, color: '#' + new THREE.Color(color).getHexString() });
    g.add(m, ball, lab);
    g.userData = { m, ball, lab };
    scene.add(g);
    return g;
  };
  const pPrior = pillar(C.blue, tr('prior mean', 'media a priori'));
  const pOls = pillar(C.orange, tr('OLS', 'MCO'));
  const pPost = pillar(C.white, tr('posterior mean', 'media posterior'));
  const pTrue = pillar(C.green, tr('truth', 'verdad'));
  const placePillar = (p, a, t, h) => {
    const [x, z] = toW(a, t);
    p.position.set(x, 0, z);
    p.userData.m.scale.y = h; p.userData.m.position.y = h / 2;
    p.userData.ball.position.y = h;
    p.userData.lab.position.y = h + 0.3;
  };

  const ui = overlay(el, `
    <label>n <input type="range" data-k="n" min="0" max="1" step="0.01" value="0.25"><span class="nv"></span></label>
    <label>${tr('prior sd', 'sd a priori')} <input type="range" data-k="s" min="-1.3" max="0.7" step="0.01" value="-0.5"><span class="sv"></span></label>`);
  const status = statusBox(el);
  hint(el, tr('Blue mesh: prior · surface: posterior · drag to rotate', 'Malla azul: prior · superficie: posterior · arrastra para rotar'));
  const cLo = new THREE.Color(0x1e3a7a), cHi = new THREE.Color(0xffb15c), tmp = new THREE.Color();

  const inv2 = (A) => { const d = A[0] * A[3] - A[1] * A[2]; return [A[3] / d, -A[1] / d, -A[2] / d, A[0] / d]; };
  const mul2v = (A, v) => [A[0] * v[0] + A[1] * v[1], A[2] * v[0] + A[3] * v[1]];
  const quad = (P, dx) => dx[0] * (P[0] * dx[0] + P[1] * dx[1]) + dx[1] * (P[2] * dx[0] + P[3] * dx[1]);

  function update() {
    const n = Math.round(4 * Math.pow(NMAX / 4, +ui.querySelector('[data-k=n]').value));
    const s0 = Math.pow(10, +ui.querySelector('[data-k=s]').value);
    ui.querySelector('.nv').textContent = n;
    ui.querySelector('.sv').textContent = s0.toFixed(2);
    // X'X and X'y with X = [1, T]
    let n1 = 0, sy = 0, sty = 0;
    for (let i = 0; i < n; i++) { n1 += D[i].T; sy += D[i].y; sty += D[i].T * D[i].y; }
    const XtX = [n, n1, n1, n1];
    const Xty = [sy, sty];
    const P0 = [1 / s0 ** 2, 0, 0, 1 / s0 ** 2];
    const Ppost = [XtX[0] + P0[0], XtX[1], XtX[2], XtX[3] + P0[3]]; // sigma^2 = 1
    const S = inv2(Ppost);
    const m = mul2v(S, Xty); // mu0 = 0
    const ols = mul2v(inv2(XtX), Xty);
    const detPost = Ppost[0] * Ppost[3] - Ppost[1] * Ppost[2];
    const detPrior = P0[0] * P0[3];
    const ratio = Math.sqrt(detPrior / detPost); // prior density / posterior peak

    const pp = gPost.attributes.position, pr = gPrior.attributes.position;
    for (let i = 0; i < pp.count; i++) {
      const a = pp.getX(i) / K + ctr[0], t = pp.getZ(i) / K + ctr[1];
      const hp = Math.exp(-0.5 * quad(Ppost, [a - m[0], t - m[1]]));
      pp.setY(i, H * hp);
      tmp.copy(cLo).lerp(cHi, hp);
      cols.set([tmp.r, tmp.g, tmp.b], i * 3);
      const h0 = ratio * Math.exp(-0.5 * quad(P0, [a, t]));
      pr.setY(i, Math.min(1.4 * H, H * h0));
    }
    pp.needsUpdate = pr.needsUpdate = true;
    gPost.attributes.color.needsUpdate = true;
    gPost.computeVertexNormals();

    placePillar(pPrior, 0, 0, 0.6);
    placePillar(pOls, ols[0], ols[1], H + 0.45);
    placePillar(pPost, m[0], m[1], H + 0.95);
    placePillar(pTrue, truth[0], truth[1], 0.9);
    const sdTau = Math.sqrt(S[3]);
    // Relative shrinkage is undefined when the OLS effect is essentially zero.
    const hasOlsSignal = Math.abs(ols[1]) > 1e-3;
    const shrink = hasOlsSignal ? 1 - m[1] / ols[1] : 0;
    const verdict = !hasOlsSignal
      ? tr('The data carry little signal about the effect, so the posterior mostly reflects the prior.', 'Los datos aportan poca señal sobre el efecto, así que la posterior refleja sobre todo el prior.')
      : shrink > 0.25
        ? tr('Strong prior or little data: the posterior stays near the prior mean b₀.', 'Prior fuerte o pocos datos: la posterior se queda cerca de μ₀.')
        : tr('Data dominate: the posterior moves toward OLS and tightens.', 'Los datos dominan: la posterior se acerca a MCO y se concentra.');
    status.innerHTML = `
      <div>β | D ~ N(m, S), σ² = 1, ${tr('b₀', 'μ₀')} = 0, Σ₀ = ${s0.toFixed(2)}² I</div>
      <div>τ̂<sub>${tr('OLS', 'MCO')}</sub> = <b>${ols[1].toFixed(2)}</b> · E(τ | D) = <b>${m[1].toFixed(2)}</b> · sd(τ | D) = <b>${sdTau.toFixed(2)}</b></div>
      <div>${tr('Shrinkage toward', 'Contracción hacia')} ${tr('b₀', 'μ₀')}: <b>${hasOlsSignal ? (100 * shrink).toFixed(0) + '%' : 'n/a'}</b></div>
      <div style="margin-top:6px">${verdict}</div>`;
  }
  ui.addEventListener('input', update);
  update();

  return { renderer, scene, camera, controls, tick() {} };
}

// ---------- Scene 5: adjustment as slicing a 3D cloud ----------
// Three variables: severity X (depth), dose T (left–right), recovery Y (up).
// Sicker patients get more dose and recover less, so the 2-D scatter of Y
// against T (the cloud's shadow on the back wall) slopes down, while inside
// any thin slice of X, and along the fitted plane Y ~ T + X, it slopes up.
function adjustScene(el) {
  const renderer = makeRenderer(el);
  const scene = new THREE.Scene();
  // Orthographic, so the front view is exactly the 2-D scatter (no perspective).
  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 100);
  const VIEW_H = 6.8;
  const fitFrustum = () => {
    const asp = camera.aspect || 1;
    camera.left = -VIEW_H / 2 * asp; camera.right = VIEW_H / 2 * asp;
    camera.top = VIEW_H / 2; camera.bottom = -VIEW_H / 2;
    camera.updateProjectionMatrix();
  };
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  addLights(scene);

  const TRUE_EFFECT = 1, X_ON_Y = -2.5, SD_T = 0.2, SD_Y = 0.18, HALF = 0.05;
  const n = 600;
  const rng = mulberry32(42);
  const base = Array.from({ length: n }, () => ({ x: rng(), zt: randn(rng), zy: randn(rng) }));

  // data → world
  const KT = 3.2, KX = 5, Y0 = -1.9;
  const wT = (t) => (t - 0.5) * KT;
  const wX = (x) => (x - 0.5) * KX;
  const wY = (y) => y - Y0;
  const ZB = wX(0) - 0.05; // back wall
  const XL = wT(-0.75), XR = wT(1.75), TOP = wY(2.3);

  // floor, back wall frame and axes
  const grid = new THREE.GridHelper(XR - XL, 10, 0x40507a, 0x2a3658);
  grid.scale.z = (KX + 0.1) / (XR - XL);
  scene.add(grid);
  const wall = new THREE.Mesh(new THREE.PlaneGeometry(XR - XL, TOP),
    new THREE.MeshBasicMaterial({ color: 0x1a2a4d, transparent: true, opacity: 0.55, side: THREE.DoubleSide, depthWrite: false }));
  wall.position.set((XL + XR) / 2, TOP / 2, ZB - 0.01);
  scene.add(wall);
  const axisMat = new THREE.LineBasicMaterial({ color: 0x8ea0c4 });
  const line = (a, b) => scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([a, b]), axisMat));
  line(new THREE.Vector3(XL, 0, -ZB), new THREE.Vector3(XR, 0, -ZB));
  line(new THREE.Vector3(XL, 0, ZB), new THREE.Vector3(XL, 0, -ZB));
  line(new THREE.Vector3(XL, 0, ZB), new THREE.Vector3(XL, TOP, ZB));
  const lT = label(tr('T: dose →', 'T: dosis →'), { size: 0.4 }); lT.position.set(XR - 0.6, -0.35, -ZB + 0.4); scene.add(lT);
  const lX = label(tr('X: severity →', 'X: gravedad →'), { size: 0.4 }); lX.position.set(XL - 0.9, -0.35, 0); scene.add(lX);
  const lY = label(tr('Y: recovery', 'Y: recuperación'), { size: 0.4 }); lY.position.set(XL + 0.9, TOP + 0.3, ZB); scene.add(lY);

  // points (coloured by severity) and their shadows on the back wall
  const inst = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 10, 10), new THREE.MeshStandardMaterial({ roughness: 0.45 }), n);
  scene.add(inst);
  const shGeo = new THREE.BufferGeometry();
  const shPos = new Float32Array(n * 3);
  shGeo.setAttribute('position', new THREE.BufferAttribute(shPos, 3));
  const shadows = new THREE.Points(shGeo, new THREE.PointsMaterial({ color: 0xaab6d3, size: 0.07, transparent: true, opacity: 0.7 }));
  scene.add(shadows);
  const cMild = new THREE.Color(C.green), cSevere = new THREE.Color(C.purple), cDim = new THREE.Color(0x3a4768), tmp = new THREE.Color();
  const dummy = new THREE.Object3D();

  // thick line segments
  function stick(color, r = 0.04) {
    const m = new THREE.Mesh(new THREE.CylinderGeometry(r, r, 1, 12),
      new THREE.MeshStandardMaterial({ color, emissive: color, emissiveIntensity: 0.45 }));
    m.set = (a, b) => {
      const d = new THREE.Vector3().subVectors(b, a);
      m.position.copy(a).addScaledVector(d, 0.5);
      m.scale.set(1, d.length(), 1);
      m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.normalize());
    };
    scene.add(m);
    return m;
  }
  const naiveLine = stick(0xff6b6b, 0.05);
  const sliceLine = stick(C.orange, 0.05);
  const slab = new THREE.Mesh(new THREE.BoxGeometry(XR - XL, TOP, 2 * HALF * KX),
    new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.08, depthWrite: false }));
  scene.add(slab);
  const planeGeo = new THREE.PlaneGeometry(XR - XL, KX, 12, 12);
  planeGeo.rotateX(-Math.PI / 2);
  const plane = new THREE.Group();
  plane.add(new THREE.Mesh(planeGeo, new THREE.MeshBasicMaterial({ color: C.orange, transparent: true, opacity: 0.16, side: THREE.DoubleSide, depthWrite: false })),
    new THREE.Mesh(planeGeo, new THREE.MeshBasicMaterial({ color: C.orange, wireframe: true, transparent: true, opacity: 0.25 })));
  scene.add(plane);

  const ui = overlay(el, `
    <label>${tr('How strongly X drives T', 'Cuánto empuja X a T')} <input type="range" data-k="s" min="0" max="1.2" step="0.05" value="1"><span class="sv"></span></label>
    <button data-k="view-front">${tr('Data view (2-D)', 'Vista de los datos (2-D)')}</button>
    <button data-k="view-free">${tr('3-D view', 'Vista 3-D')}</button>
    <button data-k="slice">${tr('Slice at one X', 'Cortar en un X')}</button>
    <label>X <input type="range" data-k="x0" min="0.1" max="0.9" step="0.01" value="0.5"><span class="xv"></span></label>
    <button data-k="plane">${tr('Fit plane Y ~ T + X', 'Ajustar plano Y ~ T + X')}</button>`);
  ui.style.maxWidth = '57%';
  const status = statusBox(el);
  hint(el, tr('Colour = severity X (green mild → purple severe) · drag to rotate · scroll to zoom',
    'Color = gravedad X (verde leve → morado grave) · arrastra para rotar · rueda para zoom'));

  const S = { s: 1, x0: 0.5, slice: false, plane: false, view: 'front' };
  const VIEWS = {
    front: { pos: [0, 2.0, 20], target: [0, 2.0, 0], zoom: 1.12 },
    free: { pos: [6.5, 7, 15], target: [0, 1.6, 0], zoom: 1 },
  };
  let camGoal = null;
  const goTo = (k, instant = false) => {
    const v = VIEWS[k];
    camGoal = { pos: new THREE.Vector3(...v.pos), target: new THREE.Vector3(...v.target), zoom: v.zoom };
    if (instant) { camera.position.copy(camGoal.pos); controls.target.copy(camGoal.target); camera.zoom = v.zoom; camGoal = null; }
  };
  controls.addEventListener('start', () => { camGoal = null; S.view = null; refreshButtons(); });

  // least squares: y on columns of X (array of rows)
  function ols(rows, y) {
    const k = rows[0].length;
    const A = Array.from({ length: k }, () => new Array(k).fill(0)), b = new Array(k).fill(0);
    rows.forEach((r, i) => { for (let p = 0; p < k; p++) { b[p] += r[p] * y[i]; for (let q = 0; q < k; q++) A[p][q] += r[p] * r[q]; } });
    for (let p = 0; p < k; p++) { // Gauss–Jordan
      let m = p; for (let r = p + 1; r < k; r++) if (Math.abs(A[r][p]) > Math.abs(A[m][p])) m = r;
      [A[p], A[m]] = [A[m], A[p]]; [b[p], b[m]] = [b[m], b[p]];
      for (let r = 0; r < k; r++) if (r !== p) { const f = A[r][p] / A[p][p]; for (let q = p; q < k; q++) A[r][q] -= f * A[p][q]; b[r] -= f * b[p]; }
    }
    return b.map((v, p) => v / A[p][p]);
  }

  function refreshButtons() {
    ui.querySelectorAll('button[data-k]').forEach((b) => {
      const k = b.dataset.k;
      b.classList.toggle('on', k.startsWith('view-') ? S.view === k.slice(5) : !!S[k]);
    });
  }

  function update() {
    S.s = +ui.querySelector('[data-k=s]').value;
    S.x0 = +ui.querySelector('[data-k=x0]').value;
    ui.querySelector('.sv').textContent = S.s.toFixed(2);
    ui.querySelector('.xv').textContent = S.x0.toFixed(2);
    refreshButtons();

    const D = base.map((b) => {
      const t = 0.5 + S.s * (b.x - 0.5) + SD_T * b.zt;
      return { x: b.x, t, y: 1 + TRUE_EFFECT * t + X_ON_Y * b.x + SD_Y * b.zy };
    });
    const naive = ols(D.map((d) => [1, d.t]), D.map((d) => d.y));
    const full = ols(D.map((d) => [1, d.t, d.x]), D.map((d) => d.y));
    const inSlice = D.filter((d) => Math.abs(d.x - S.x0) <= HALF);
    const sl = inSlice.length > 5 ? ols(inSlice.map((d) => [1, d.t]), inSlice.map((d) => d.y)) : null;

    D.forEach((d, i) => {
      const hit = Math.abs(d.x - S.x0) <= HALF;
      const sc = S.slice ? (hit ? 0.085 : 0.04) : 0.06;
      dummy.position.set(wT(d.t), wY(d.y), wX(d.x));
      dummy.scale.setScalar(sc);
      dummy.updateMatrix();
      inst.setMatrixAt(i, dummy.matrix);
      tmp.copy(cMild).lerp(cSevere, d.x);
      if (S.slice) { if (hit) tmp.set(0xffffff); else tmp.lerp(cDim, 0.75); }
      inst.setColorAt(i, tmp);
      shPos.set([wT(d.t), wY(d.y), ZB], i * 3);
    });
    inst.instanceMatrix.needsUpdate = true;
    inst.instanceColor.needsUpdate = true;
    shGeo.attributes.position.needsUpdate = true;

    const tLo = d3min(D, (d) => d.t), tHi = d3max(D, (d) => d.t);
    naiveLine.set(new THREE.Vector3(wT(tLo), wY(naive[0] + naive[1] * tLo), ZB + 0.02),
      new THREE.Vector3(wT(tHi), wY(naive[0] + naive[1] * tHi), ZB + 0.02));
    slab.visible = sliceLine.visible = S.slice && !!sl;
    slab.position.set((XL + XR) / 2, TOP / 2, wX(S.x0));
    if (sl) {
      const a = d3min(inSlice, (d) => d.t), b = d3max(inSlice, (d) => d.t);
      sliceLine.set(new THREE.Vector3(wT(a), wY(sl[0] + sl[1] * a), wX(S.x0)), new THREE.Vector3(wT(b), wY(sl[0] + sl[1] * b), wX(S.x0)));
    }
    plane.visible = S.plane;
    const pp = planeGeo.attributes.position;
    for (let i = 0; i < pp.count; i++) {
      const t = (pp.getX(i) + (XL + XR) / 2) / KT + 0.5, x = pp.getZ(i) / KX + 0.5;
      pp.setY(i, wY(full[0] + full[1] * t + full[2] * x));
    }
    pp.needsUpdate = true;
    plane.position.set((XL + XR) / 2, 0, 0);

    const f = (v) => (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(2);
    const verdict = S.s < 0.05
      ? tr('X no longer drives T: the shadow shows the true effect, up to sampling noise. Nothing to adjust for.', 'X ya no empuja a T: la sombra muestra el efecto real, salvo ruido muestral. No hay nada que ajustar.')
      : naive[1] < 0
        ? tr('The shadow slopes <span class="bad">down</span>: more dose looks harmful. Inside a slice of X it slopes <span class="ok">up</span>. Adjusting for X = looking within slices.',
          'La sombra baja: más dosis parece dañina. Dentro de un corte de X sube. Ajustar por X = mirar dentro de cada corte.')
        : tr('The shadow understates the effect: part of it is hidden by X.', 'La sombra subestima el efecto: X oculta parte de él.');
    status.innerHTML = `
      <div><span style="color:#ff8f8f">■</span> ${tr('Shadow: slope of Y on T alone', 'Sombra: pendiente de Y sobre T sola')} = <b>${f(naive[1])}</b></div>
      <div><span style="color:#ff9a3c">■</span> ${tr('Inside the slice', 'Dentro del corte')} (${inSlice.length} ${tr('patients', 'pacientes')}) = <b>${S.slice && sl ? f(sl[1]) : '—'}</b></div>
      <div><span style="color:#ff9a3c">▦</span> ${tr('Plane Y ~ T + X: slope along T', 'Plano Y ~ T + X: pendiente en T')}, β<sub>T</sub> = <b>${S.plane ? f(full[1]) : '—'}</b></div>
      <div>${tr('True effect of one unit of dose', 'Efecto real de una unidad de dosis')} = <b>+1.00</b></div>
      <div style="margin-top:6px">${verdict}</div>`;
  }
  const d3min = (a, f) => a.reduce((m, d) => Math.min(m, f(d)), Infinity);
  const d3max = (a, f) => a.reduce((m, d) => Math.max(m, f(d)), -Infinity);

  ui.addEventListener('input', update);
  ui.addEventListener('click', (ev) => {
    const k = ev.target.closest('button')?.dataset.k;
    if (!k) return;
    if (k.startsWith('view-')) { S.view = k.slice(5); goTo(S.view); } else S[k] = !S[k];
    update();
  });
  goTo('front', true);
  update();

  return {
    renderer, scene, camera, controls,
    tick(t, dt) {
      fitFrustum();
      // looking straight down the severity axis, its label would sit on top of the hint
      lX.visible = Math.abs(camera.getWorldDirection(new THREE.Vector3()).z) < 0.97;
      if (!camGoal) return;
      const a = 1 - Math.exp(-dt * 4);
      camera.position.lerp(camGoal.pos, a);
      controls.target.lerp(camGoal.target, a);
      camera.zoom += (camGoal.zoom - camera.zoom) * a;
      if (camera.position.distanceTo(camGoal.pos) < 0.01) camGoal = null;
    },
  };
}

// ---------- Scene 6: regression discontinuity with two running variables ----------
// Ser Pilo Paga (Colombia, 2014): eligible if exam score ≥ 310 AND poverty score
// (SISBEN) < 57.21. The surface P(enrol | exam, SISBEN) is illustrative; only the
// average jumps along the two edges are set to the published estimates
// (+19 pp at the exam cutoff, +13 pp at the SISBEN cutoff).
function rdd2Scene(el) {
  const renderer = makeRenderer(el);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 100);
  camera.position.set(6.4, 6.2, 9.4);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.target.set(0.3, 0.7, 0.9);
  controls.saveState();
  addLights(scene);

  const SC = 310, WC = 57.21, H = 4;
  const toX = (s) => (s - SC) / 15;          // exam 250…370 → −4…4
  const toZ = (w) => (WC - w) / 10;          // SISBEN 97.21…17.21 → −4…4 (poorer = nearer)
  const fromX = (x) => SC + 15 * x;
  const fromZ = (z) => WC - 10 * z;
  const base = (s, w) => expit(-1.0 + 0.03 * (s - SC) + 0.015 * (w - WC));
  const eligible = (s, w) => s >= SC && w < WC;
  const effect = (s, w) => (eligible(s, w) ? 0.13 + 0.12 * Math.min(1, Math.max(0, (WC - w) / 40)) : 0);
  const P = (s, w) => Math.min(0.98, base(s, w) + effect(s, w));

  scene.add(new THREE.GridHelper(8, 8, 0x40507a, 0x2a3658));
  // eligible quadrant on the floor
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(4, 4), new THREE.MeshBasicMaterial({ color: C.orange, transparent: true, opacity: 0.18, side: THREE.DoubleSide, depthWrite: false }));
  floor.rotation.x = -Math.PI / 2; floor.position.set(2, 0.01, 2);
  scene.add(floor);

  const SEG = 160;
  const geo = new THREE.PlaneGeometry(8, 8, SEG, SEG);
  geo.rotateX(-Math.PI / 2);
  const cols = new Float32Array(geo.attributes.position.count * 3);
  const cElig = new THREE.Color(0xffb15c), cNot = new THREE.Color(0x4f7fd9), cLow = new THREE.Color(0x1e3a7a), tmp = new THREE.Color();
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const s = fromX(pos.getX(i)), w = fromZ(pos.getZ(i));
    const p = P(s, w);
    pos.setY(i, H * p);
    tmp.copy(cLow).lerp(eligible(s, w) ? cElig : cNot, 0.35 + 0.65 * p);
    cols.set([tmp.r, tmp.g, tmp.b], i * 3);
  }
  geo.setAttribute('color', new THREE.BufferAttribute(cols, 3));
  geo.computeVertexNormals();
  scene.add(new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, side: THREE.DoubleSide, roughness: 0.55, transparent: true, opacity: 0.9 })));
  scene.add(new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color: 0xffffff, wireframe: true, transparent: true, opacity: 0.04 })));

  const lE = label(tr('exam score →', 'puntaje del examen →'), { size: 0.42 }); lE.position.set(2.4, -0.2, 4.5); scene.add(lE);
  const lW = label(tr('poorer →', 'más pobre →'), { size: 0.42 }); lW.position.set(-4.6, -0.3, 2.6); scene.add(lW);
  const lP = label(tr('P(enrol)', 'P(matrícula)'), { size: 0.42 }); lP.position.set(-4, H + 0.4, -4); scene.add(lP);
  const l310 = label('310', { size: 0.36, italic: false, color: '#ffd2a0' }); l310.position.set(0, -0.3, 4.4); scene.add(l310);
  const l57 = label('SISBEN 57.21', { size: 0.36, italic: false, color: '#ffd2a0' }); l57.position.set(-4.9, -0.3, 0); scene.add(l57);
  const lEl = label(tr('eligible', 'elegible'), { size: 0.4, color: '#ffd2a0' }); lEl.position.set(2, 0.25, 3.3); scene.add(lEl);
  const axisMat = new THREE.LineBasicMaterial({ color: 0x8ea0c4 });
  scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(-4, 0, -4), new THREE.Vector3(-4, H, -4)]), axisMat));

  // the walk: a cutting plane and the profile drawn on the surface
  const cut = new THREE.Mesh(new THREE.PlaneGeometry(8, H + 0.6), new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.07, side: THREE.DoubleSide, depthWrite: false }));
  scene.add(cut);
  const NPROF = 80;
  const segMat = new THREE.MeshStandardMaterial({ color: C.white, emissive: C.white, emissiveIntensity: 0.4 });
  const segs = Array.from({ length: NPROF }, () => {
    const m = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.045, 1, 8), segMat);
    scene.add(m);
    return m;
  });
  const jumpMat = new THREE.MeshBasicMaterial({ color: C.green, depthTest: false, transparent: true });
  const jump = new THREE.Mesh(new THREE.CylinderGeometry(0.09, 0.09, 1, 12), jumpMat);
  jump.renderOrder = 5;
  scene.add(jump);
  const setSeg = (m, a, b) => {
    const d = new THREE.Vector3().subVectors(b, a);
    m.position.copy(a).addScaledVector(d, 0.5);
    m.scale.set(1, Math.max(1e-3, d.length()), 1);
    m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.normalize());
  };

  const ui = overlay(el, `
    <button data-k="exam">${tr('Walk across the exam cutoff', 'Cruzar el corte del examen')}</button>
    <button data-k="sisben">${tr('Walk across the SISBEN cutoff', 'Cruzar el corte del SISBEN')}</button>
    <label><span class="what"></span> <input type="range" min="0" max="1" step="0.005" value="0.62"><span class="v"></span></label>`);
  ui.style.maxWidth = '58%';
  const status = statusBox(el);
  hint(el, tr('Illustrative surface: only the average jumps along each edge are the published estimates · drag to rotate',
    'Superficie ilustrativa: solo los saltos medios en cada borde son las estimaciones publicadas · arrastra para rotar'));
  const slider = ui.querySelector('input');
  const S = { mode: 'exam' };

  function update() {
    const u = +slider.value;
    ui.querySelectorAll('button').forEach((b) => b.classList.toggle('on', b.dataset.k === S.mode));
    let pt, jumpAt, fixedTxt, here;
    if (S.mode === 'exam') {
      const w = 97.21 - 80 * u; // SISBEN held fixed, walk along the exam score
      ui.querySelector('.what').textContent = tr('SISBEN held at', 'SISBEN fijo en');
      ui.querySelector('.v').textContent = w.toFixed(1);
      cut.rotation.set(0, 0, 0); cut.position.set(0, (H + 0.6) / 2, toZ(w));
      pt = (k) => { const x = -4 + 8 * k / NPROF; return new THREE.Vector3(x, H * P(fromX(x), w), toZ(w)); };
      jumpAt = w < WC ? { lo: P(SC - 1e-6, w), hi: P(SC, w), pos: [0, toZ(w)] } : null;
      fixedTxt = tr(`a student with SISBEN ${w.toFixed(1)}`, `un estudiante con SISBEN ${w.toFixed(1)}`);
    } else {
      const s = 250 + 120 * u; // exam score held fixed, walk along SISBEN
      ui.querySelector('.what').textContent = tr('Exam score held at', 'Examen fijo en');
      ui.querySelector('.v').textContent = s.toFixed(0);
      cut.rotation.set(0, Math.PI / 2, 0); cut.position.set(toX(s), (H + 0.6) / 2, 0);
      pt = (k) => { const z = -4 + 8 * k / NPROF; return new THREE.Vector3(toX(s), H * P(s, fromZ(z)), z); };
      jumpAt = s >= SC ? { lo: P(s, WC), hi: P(s, WC - 1e-6), pos: [toX(s), 0] } : null;
      fixedTxt = tr(`a student who scored ${s.toFixed(0)}`, `un estudiante con ${s.toFixed(0)} puntos`);
    }
    // profile, broken at the cliff
    for (let k = 0; k < NPROF; k++) {
      const a = pt(k), b = pt(k + 1);
      const broken = Math.abs(b.y - a.y) > 0.25;
      segs[k].visible = !broken;
      if (!broken) setSeg(segs[k], a.clone().setY(a.y + 0.04), b.clone().setY(b.y + 0.04));
    }
    jump.visible = !!jumpAt;
    if (jumpAt) setSeg(jump, new THREE.Vector3(jumpAt.pos[0], H * jumpAt.lo, jumpAt.pos[1]), new THREE.Vector3(jumpAt.pos[0], H * jumpAt.hi, jumpAt.pos[1]));
    here = jumpAt
      ? `${tr('Jump for', 'Salto para')} ${fixedTxt}: <b>+${(100 * (jumpAt.hi - jumpAt.lo)).toFixed(0)} pp</b>`
      : `<span class="bad">${tr('No jump', 'Sin salto')}:</span> ${S.mode === 'exam'
        ? tr('at this SISBEN score nobody is eligible, whatever the exam score.', 'con este SISBEN nadie es elegible, sea cual sea el examen.')
        : tr('with this exam score nobody is eligible, however poor.', 'con este examen nadie es elegible, por pobre que sea.')}`;
    status.innerHTML = `
      <div>${tr('Eligible', 'Elegible')}: ${tr('exam', 'examen')} ≥ 310 ${tr('and', 'y')} SISBEN &lt; 57.21</div>
      <div style="margin-top:4px">${here}</div>
      <div style="margin-top:4px">${tr('Average jump along the exam edge', 'Salto medio en el borde del examen')}: <b>+19 pp</b></div>
      <div>${tr('Average jump along the SISBEN edge', 'Salto medio en el borde del SISBEN')}: <b>+13 pp</b></div>
      <div style="margin-top:6px">${tr('Two edges, two groups of students, two local effects. Far from both edges there is no fair comparison.', 'Dos bordes, dos grupos de estudiantes, dos efectos locales. Lejos de ambos bordes no hay comparación justa.')}</div>`;
  }
  ui.addEventListener('input', update);
  ui.addEventListener('click', (ev) => {
    const k = ev.target.closest('button')?.dataset.k;
    if (!k) return;
    S.mode = k;
    slider.value = k === 'exam' ? 0.62 : 0.75;
    update();
  });
  update();

  return { renderer, scene, camera, controls, tick() {} };
}

// ---------- registration and loop ----------
const FACTORIES = { hero: heroScene, dag: dagScene, propensity: propensityScene, bayes: bayesScene, adjust: adjustScene, rdd2: rdd2Scene };
const items = [];
document.querySelectorAll('[data-three]').forEach((el) => {
  const f = FACTORIES[el.dataset.three];
  if (f) items.push({ el, f, inst: null, failed: false, w: 0, h: 0, pr: 0 });
});

// In print/PDF mode (?print-pdf) no slide has the `present` class,
// so render them all to avoid a blank PDF.
const isPrinting = () => document.documentElement.classList.contains('print-pdf') ||
  !!window.Reveal?.isPrintingPDF?.();
const isPresent = (el) => {
  if (isPrinting()) return true;
  const s = el.closest('section');
  return !!s && s.classList.contains('present') && !s.classList.contains('stack');
};

function fail(it, err) {
  console.error('[three]', err);
  it.failed = true;
  // Release the WebGL context and controls (also if the factory failed halfway)
  try { it.inst?.controls?.dispose(); } catch {}
  const r = it.inst?.renderer || it.el._threeRenderer;
  if (r) { try { r.dispose(); r.forceContextLoss(); } catch {} }
  it.inst = null;
  it.el._threeRenderer = null;
  it.el.querySelectorAll('canvas, .overlay, .status, .hint').forEach((n) => n.remove());
  const msg = document.createElement('div');
  msg.className = 'three-error';
  msg.textContent = tr('Could not start the 3D scene (WebGL unavailable or load error). Try reloading the page.', 'No se pudo iniciar la escena 3D (WebGL no disponible o error de carga). Prueba a recargar la página.');
  it.el.appendChild(msg);
}

const clock = new THREE.Clock();
function loop() {
  requestAnimationFrame(loop);
  const dt = Math.min(clock.getDelta(), 0.05);
  const t = clock.elapsedTime;
  for (const it of items) {
    if (it.failed || !isPresent(it.el)) continue;
    try {
      if (!it.inst) {
        it.inst = it.f(it.el);
        if (!it.inst) throw new Error(`la escena «${it.el.dataset.three}» no devolvió una instancia`);
      }
      const { renderer, camera, scene, controls } = it.inst;
      const w = it.el.clientWidth, h = it.el.clientHeight;
      const pr = Math.min(2.5, (window.devicePixelRatio || 1) * revealScale());
      if (w !== it.w || h !== it.h || Math.abs(pr - it.pr) > 0.01) {
        it.w = w; it.h = h; it.pr = pr;
        renderer.setPixelRatio(pr);
        renderer.setSize(w, h, true);
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
      }
      // Reduced motion: freeze the decorative animation of the title network and the DAG's spinning nodes
      const still = REDUCE_MOTION && (it.el.dataset.three === 'hero' || it.el.dataset.three === 'dag');
      it.inst.tick(still ? 0 : t, still ? 0 : dt);
      controls?.update();
      renderer.render(scene, camera);
    } catch (err) {
      // A failure in one scene must not stop the rest of the loop
      fail(it, err);
    }
  }
}
loop();
