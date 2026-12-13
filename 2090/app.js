// Estimata 2090: real California census data as a 3D price field, with the trained model predicting live.
// Uses the same API as the classic page (/predict, /api/sensitivity, /api/stats, /api/metrics).
const THREE_URL = "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js";
const $ = (id) => document.getElementById(id);
const money = (n) => "$" + Math.round(n).toLocaleString("en-US");
const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
const CAP = 500001;

const DEFAULT = { longitude: -118.25, latitude: 34.05, housing_median_age: 28, total_rooms: 2100,
  total_bedrooms: 430, population: 1150, households: 400, median_income: 3.5, ocean_proximity: "<1H OCEAN" };
const SLIDERS = [
  ["median_income", "Median income", 0.5, 15, 0.1, "× $10k"],
  ["housing_median_age", "Median house age", 1, 52, 1, "yrs"],
  ["households", "Households", 10, 3000, 10, ""],
  ["total_rooms", "Total rooms", 50, 15000, 10, ""],
  ["total_bedrooms", "Total bedrooms", 10, 3000, 5, ""],
  ["population", "Population", 10, 8000, 10, ""],
];
let state = { ...DEFAULT }, stats = null, timer = null, reqId = 0, world = null;

async function api(path, body) {
  const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  const d = await r.json();
  if (!r.ok) throw new Error(d.error || `Request failed (${r.status})`);
  return d;
}

/* ---------- colour: viridis, so colour differences match price differences ---------- */
const VIRIDIS = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
function viridis(t) {
  t = Math.min(Math.max(t, 0), 1);
  const s = Math.min(Math.floor(t * 4), 3), f = t * 4 - s;
  return VIRIDIS[s].map((a, i) => (a + (VIRIDIS[s + 1][i] - a) * f) / 255);
}
const heightOf = (price) => 0.04 + Math.pow(Math.min(price, CAP) / CAP, 0.9) * 2.3;

/* ---------- controls ---------- */
$("sliders").innerHTML = SLIDERS.map(([k, l, min, max, step]) =>
  `<div class="sl"><label for="${k}">${l}<output id="${k}-o"></output></label><input type="range" id="${k}" min="${min}" max="${max}" step="${step}"></div>`).join("");
SLIDERS.forEach(([k]) => $(k).addEventListener("input", (e) => update({ [k]: Number(e.target.value) })));
$("ocean_proximity").addEventListener("change", (e) => update({ ocean_proximity: e.target.value }));
$("sweep").addEventListener("change", () => refresh());
$("dock-toggle").addEventListener("click", (e) => {
  const open = e.currentTarget.getAttribute("aria-expanded") !== "true";
  e.currentTarget.setAttribute("aria-expanded", String(open)); $("dock-body").hidden = !open;
  if (open) requestAnimationFrame(() => document.querySelectorAll(".bar .f").forEach((b) => (b.style.width = b.dataset.w + "%")));
});

function sync() {
  SLIDERS.forEach(([k, , , , step, unit]) => {
    $(k).value = state[k];
    $(`${k}-o`).textContent = `${step >= 1 ? Math.round(state[k]).toLocaleString() : state[k].toFixed(1)} ${unit}`.trim();
  });
  $("ocean_proximity").value = state.ocean_proximity;
  $("derived").innerHTML = `Rooms per household <b>${(state.total_rooms / state.households).toFixed(1)}</b> · people per household <b>${(state.population / state.households).toFixed(1)}</b><br>Location <b>${state.latitude.toFixed(2)}, ${state.longitude.toFixed(2)}</b>`;
}
function update(patch, { immediate = false, keepPreset = false } = {}) {
  state = { ...state, ...patch };
  if (state.total_bedrooms > state.total_rooms) state.total_bedrooms = state.total_rooms;
  if (!keepPreset) document.querySelectorAll("#presets button").forEach((b) => b.setAttribute("aria-pressed", "false"));
  sync(); world?.moveProbe(state.longitude, state.latitude);
  clearTimeout(timer); timer = setTimeout(refresh, immediate ? 0 : 220);
}

/* ---------- prediction ---------- */
async function refresh() {
  const id = ++reqId; $("err").hidden = true;
  try {
    const [p, s] = await Promise.all([api("/predict", state), api("/api/sensitivity", { feature: $("sweep").value, input: state, points: 30 })]);
    if (id !== reqId) return;
    show(p); spark(s);
  } catch (e) { if (id === reqId) { $("err").textContent = e.message; $("err").hidden = false; } }
}
function animateTo(el, to) {
  const from = Number(el.dataset.v || to * 0.85), t0 = performance.now(), dur = reduce ? 0 : 650;
  const step = (t) => { const p = dur ? Math.min((t - t0) / dur, 1) : 1, e = 1 - (1 - p) ** 3; el.textContent = money(from + (to - from) * e); if (p < 1) requestAnimationFrame(step); };
  requestAnimationFrame(step); el.dataset.v = to;
}
function show(r) {
  const price = r.predicted_median_house_value;
  animateTo($("price"), price); animateTo($("probe-price"), price);
  $("band").innerHTML = `80% range <b>${money(r.range[0])} – ${money(r.range[1])}</b><br>8 in 10 held-out test predictions were within ±${money(r.error_band_80)}`;
  $("ring-fill").style.strokeDashoffset = 314.16 * (1 - r.percentile / 100);
  $("pct").innerHTML = `Pricier than <b>${r.percentile}%</b><br>of California census areas`;
  $("warn").hidden = !r.near_price_cap;
  world?.setProbeHeight(heightOf(price));
}
function spark({ feature, values, prices }) {
  const W = 300, H = 110, L = 34, R = 6, T = 8, B = 18;
  const lo = values[0], hi = values.at(-1), maxP = Math.max(...prices) * 1.06, minP = Math.min(...prices) * 0.92;
  const x = (v) => L + ((v - lo) / (hi - lo)) * (W - L - R), y = (p) => T + (1 - (p - minP) / (maxP - minP)) * (H - T - B);
  const pts = values.map((v, i) => `${x(v).toFixed(1)},${y(prices[i]).toFixed(1)}`).join(" ");
  const cur = feature === "rooms_per_household" ? state.total_rooms / state.households : state[feature];
  const near = values.reduce((b, v, i) => (Math.abs(v - cur) < Math.abs(values[b] - cur) ? i : b), 0);
  $("spark").innerHTML = `<defs><linearGradient id="sg" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="rgba(196,240,77,.28)"/><stop offset="1" stop-color="rgba(196,240,77,0)"/></linearGradient></defs>
    ${[minP, (minP + maxP) / 2, maxP].map((p) => `<line class="ax" x1="${L}" x2="${W - R}" y1="${y(p)}" y2="${y(p)}"/><text x="${L - 4}" y="${y(p) + 3}" text-anchor="end">$${Math.round(p / 1000)}k</text>`).join("")}
    <polygon class="ar" points="${L},${H - B} ${pts} ${W - R},${H - B}"/><polyline class="ln" points="${pts}"/>
    <circle class="now" cx="${x(values[near])}" cy="${y(prices[near])}" r="4.5"/>
    <text x="${L}" y="${H - 4}">${lo.toFixed(1)}</text><text x="${W - R}" y="${H - 4}" text-anchor="end">${hi.toFixed(1)}</text>`;
  const gain = prices.at(-1) - prices[0], label = $("sweep").selectedOptions[0].textContent.toLowerCase();
  $("spark-note").textContent = `With everything else fixed, moving ${label} across its range changes the estimate by ${gain >= 0 ? "+" : "−"}${money(Math.abs(gain))}. The amber dot is your current value.`;
}

/* ---------- model dock ---------- */
function renderModel(m) {
  const t = m.test, better = Math.round((1 - t.rmse / m.mean_baseline_test_rmse) * 100);
  $("kpis").innerHTML = [["R² (test)", t.r2.toFixed(2)], ["Typical error (MAE)", money(t.mae)], ["RMSE (test)", money(t.rmse)], ["Lower error than the average", `${better}%`]]
    .map(([k, v]) => `<div class="kpi"><span>${k}</span><b>${v}</b></div>`).join("");
  const cv = Object.entries(m.cross_validation).sort((a, b) => a[1].cv_rmse_mean - b[1].cv_rmse_mean), maxCv = Math.max(...cv.map(([, v]) => v.cv_rmse_mean));
  $("cv").innerHTML = cv.map(([k, v]) => `<div class="bar ${k === m.best_model ? "best" : ""}"><span>${k}</span><div class="t"><div class="f" data-w="${(v.cv_rmse_mean / maxCv) * 100}"></div></div><em>${money(v.cv_rmse_mean)}</em></div>`).join("");
  const LBL = { latitude: "Latitude", longitude: "Longitude", median_income: "Median income", total_rooms: "Total rooms", population: "Population", households: "Households", ocean_proximity: "Ocean proximity", total_bedrooms: "Bedrooms", housing_median_age: "House age" };
  const imp = Object.entries(m.permutation_importance_rmse_increase).sort((a, b) => b[1] - a[1]), maxI = imp[0][1];
  $("imp").innerHTML = imp.map(([k, v]) => `<div class="bar"><span>${LBL[k] || k}</span><div class="t"><div class="f" data-w="${(v / maxI) * 100}"></div></div><em>+${money(v)}</em></div>`).join("");
}
function renderPresets() {
  $("presets").innerHTML = stats.presets.map((p, i) => `<button type="button" data-i="${i}" aria-pressed="false" title="Median of ${p.blocks} real census areas · actual median ${money(p.median_value)}">${p.name}</button>`).join("");
  $("presets").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    const p = stats.presets[b.dataset.i], input = { ...p.input };
    ["total_rooms", "total_bedrooms", "population", "households", "housing_median_age"].forEach((k) => (input[k] = Math.round(input[k])));
    document.querySelectorAll("#presets button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    update(input, { immediate: true, keepPreset: true }); world?.flyTo(input.longitude, input.latitude);
  });
}

/* ---------- 3D field ---------- */
const S = 1.15, LON0 = -119.4, LAT0 = 37.2, COS = Math.cos((37 * Math.PI) / 180);
const toX = (lon) => (lon - LON0) * S * COS, toZ = (lat) => -(lat - LAT0) * S;

async function createField(canvas, points) {
  const THREE = await import(/* @vite-ignore */ THREE_URL);
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2)); renderer.setClearColor(0x03050b, 1);
  const scene = new THREE.Scene(); scene.fog = new THREE.FogExp2(0x03050b, 0.045);
  const camera = new THREE.PerspectiveCamera(45, 1, 0.05, 200);

  const glowTex = (() => { const c = document.createElement("canvas"); c.width = c.height = 64; const g = c.getContext("2d"); const r = g.createRadialGradient(32, 32, 0, 32, 32, 32);
    r.addColorStop(0, "rgba(255,255,255,1)"); r.addColorStop(.3, "rgba(255,255,255,.4)"); r.addColorStop(1, "rgba(255,255,255,0)"); g.fillStyle = r; g.fillRect(0, 0, 64, 64); return new THREE.CanvasTexture(c); })();

  // floor
  const grid = new THREE.GridHelper(60, 120, 0x2a3f22, 0x10192a); grid.material.transparent = true; grid.material.opacity = 0.5; scene.add(grid);
  const floorGlow = new THREE.Mesh(new THREE.CircleGeometry(9, 64), new THREE.MeshBasicMaterial({ color: 0x21918c, transparent: true, opacity: 0.05 }));
  floorGlow.rotation.x = -Math.PI / 2; floorGlow.position.y = 0.001; scene.add(floorGlow);

  // pillars: one instance per real census area
  const n = points.length, geo = new THREE.BoxGeometry(0.042, 1, 0.042); geo.translate(0, 0.5, 0);
  const mat = new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.92 });
  const mesh = new THREE.InstancedMesh(geo, mat, n);
  const tops = new Float32Array(n * 3), topCol = new Float32Array(n * 3), heights = new Float32Array(n);
  const m4 = new THREE.Matrix4(), col = new THREE.Color();
  points.forEach(([lon, lat, price], i) => {
    heights[i] = heightOf(price);
    const [r, g, b] = viridis(price / CAP); col.setRGB(r, g, b); mesh.setColorAt(i, col);
    tops.set([toX(lon), heights[i], toZ(lat)], i * 3); topCol.set([r, g, b], i * 3);
  });
  // set every pillar's starting size (full height straight away when motion is reduced)
  for (let i = 0; i < n; i++) { const h0 = reduce ? heights[i] : 0.001; m4.makeScale(1, h0, 1); m4.setPosition(tops[i * 3], 0, tops[i * 3 + 2]); mesh.setMatrixAt(i, m4); tops[i * 3 + 1] = h0; }
  scene.add(mesh);
  const topGeo = new THREE.BufferGeometry(); topGeo.setAttribute("position", new THREE.BufferAttribute(tops, 3)); topGeo.setAttribute("color", new THREE.BufferAttribute(topCol, 3));
  const topPts = new THREE.Points(topGeo, new THREE.PointsMaterial({ size: 0.16, map: glowTex, vertexColors: true, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false }));
  scene.add(topPts);

  // dust
  const dust = new THREE.BufferGeometry(), dp = new Float32Array(900 * 3);
  for (let i = 0; i < 900; i++) dp.set([(Math.random() - .5) * 40, Math.random() * 10, (Math.random() - .5) * 40], i * 3);
  dust.setAttribute("position", new THREE.BufferAttribute(dp, 3));
  const dustPts = new THREE.Points(dust, new THREE.PointsMaterial({ size: 0.05, color: 0x6fa8ff, transparent: true, opacity: 0.35, depthWrite: false })); scene.add(dustPts);

  // probe: where your scenario sits
  const probe = new THREE.Group(); scene.add(probe);
  const beam = new THREE.Mesh(new THREE.CylinderGeometry(0.075, 0.075, 1, 16, 1, true), new THREE.MeshBasicMaterial({ color: 0xffc66b, transparent: true, opacity: 1, blending: THREE.AdditiveBlending, depthWrite: false }));
  beam.geometry.translate(0, 0.5, 0);
  const haze = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.22, 1, 24, 1, true), new THREE.MeshBasicMaterial({ color: 0xffb23e, transparent: true, opacity: 0.12, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide }));
  haze.geometry.translate(0, 0.5, 0);
  const cap = new THREE.Sprite(new THREE.SpriteMaterial({ map: glowTex, color: 0xffd38a, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false })); cap.scale.setScalar(0.9);
  const rings = [0, 1, 2].map((i) => { const r = new THREE.Mesh(new THREE.RingGeometry(0.3, 0.33, 48), new THREE.MeshBasicMaterial({ color: 0xffb23e, transparent: true, side: THREE.DoubleSide, depthWrite: false }));
    r.rotation.x = -Math.PI / 2; r.position.y = 0.01; r.userData.o = i / 3; probe.add(r); return r; });
  probe.add(beam, haze, cap);
  let probeH = 1, probeHT = 1, probeTarget = new THREE.Vector3(toX(state.longitude), 0, toZ(state.latitude));
  probe.position.copy(probeTarget);

  // camera rig
  const target = new THREE.Vector3(0.3, 0.4, 0.6), targetT = target.clone();
  let yaw = -0.55, pitch = 0.5, dist = 13, distT = 13, drag = null, moved = 0, vy = 0, idle = 0;
  const resize = () => { const w = canvas.clientWidth, h = canvas.clientHeight; renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); distT = w < 820 ? 16 : 13; };
  addEventListener("resize", resize); resize(); dist = distT;
  const ray = new THREE.Raycaster(), ptr = new THREE.Vector2(9, 9); let hover = -1;
  canvas.addEventListener("pointerdown", (e) => { drag = [e.clientX, e.clientY]; moved = 0; canvas.setPointerCapture(e.pointerId); canvas.classList.add("grab"); idle = 0; });
  canvas.addEventListener("pointermove", (e) => {
    const r = canvas.getBoundingClientRect(); ptr.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    const tip = $("tip"); tip.style.left = e.clientX + "px"; tip.style.top = e.clientY + "px";
    if (!drag) return;
    const dx = e.clientX - drag[0], dy = e.clientY - drag[1]; drag = [e.clientX, e.clientY]; moved += Math.abs(dx) + Math.abs(dy);
    vy = dx * 0.005; yaw += vy; pitch = Math.min(1.45, Math.max(0.25, pitch + dy * 0.004)); idle = 0;
  });
  const up = () => { if (!drag) return; drag = null; canvas.classList.remove("grab");
    if (moved < 6 && hover >= 0) { const [lon, lat, , ocean] = points[hover]; update({ longitude: lon, latitude: lat, ocean_proximity: ocean }, { immediate: true }); targetT.set(toX(lon), 0.6, toZ(lat)); } };
  canvas.addEventListener("pointerup", up); canvas.addEventListener("pointercancel", up);
  canvas.addEventListener("pointerleave", () => ptr.set(9, 9));
  canvas.addEventListener("wheel", (e) => { e.preventDefault(); distT = Math.max(3, Math.min(24, distT * (1 + e.deltaY * 0.001))); idle = 0; }, { passive: false });

  const clock = new THREE.Clock(), v = new THREE.Vector3(); let grow = reduce ? 1 : 0, running = true;
  document.addEventListener("visibilitychange", () => { running = !document.hidden; clock.getDelta(); });
  (function frame() {
    requestAnimationFrame(frame); if (!running) return;
    const dt = Math.min(clock.getDelta(), 0.05), t = clock.elapsedTime; idle += dt;
    // pillars rise out of the ground on load, ordered from the coast inland
    if (grow < 1) {
      grow = Math.min(1, grow + dt * 0.55);
      for (let i = 0; i < n; i++) {
        const k = Math.min(1, Math.max(0, grow * 1.6 - (points[i][0] - -124.5) / 10.5 * 0.6)), e = 1 - (1 - k) ** 3;
        m4.makeScale(1, Math.max(heights[i] * e, 0.001), 1); m4.setPosition(tops[i * 3], 0, tops[i * 3 + 2]); mesh.setMatrixAt(i, m4);
        tops[i * 3 + 1] = heights[i] * e;
      }
      mesh.instanceMatrix.needsUpdate = true; topGeo.attributes.position.needsUpdate = true;
    }
    if (!drag) { vy *= 0.93; yaw += vy; if (!reduce && idle > 4) yaw += dt * 0.04; }
    dist += (distT - dist) * 0.06; target.lerp(targetT, 0.05);
    camera.position.set(target.x + dist * Math.cos(pitch) * Math.sin(yaw), target.y + dist * Math.sin(pitch), target.z + dist * Math.cos(pitch) * Math.cos(yaw));
    camera.lookAt(target);
    // probe
    probe.position.lerp(probeTarget, 0.12); probeH += (probeHT * 1.25 + 0.4 - probeH) * 0.1; // the beam rises a little above the skyline so it is always visible
    beam.scale.y = haze.scale.y = probeH; cap.position.y = probeH;
    rings.forEach((r) => { const k = reduce ? 0.5 : (t * 0.6 + r.userData.o) % 1; r.scale.setScalar(1 + k * 4); r.material.opacity = (1 - k) * 0.7; });
    haze.material.opacity = 0.1 + Math.sin(t * 3) * 0.03;
    v.copy(probe.position); v.y += probeH + 0.25; v.project(camera);
    const tag = $("probe-tag"), r = canvas.getBoundingClientRect();
    tag.style.left = r.left + (v.x + 1) / 2 * r.width + "px"; tag.style.top = r.top + (1 - v.y) / 2 * r.height + "px";
    tag.classList.toggle("on", v.z < 1 && grow > 0.9);
    if (!reduce) dustPts.rotation.y += dt * 0.01;
    // hover a census area
    ray.setFromCamera(ptr, camera); const hit = ray.intersectObject(mesh)[0]; const h = hit ? hit.instanceId : -1;
    if (h !== hover) {
      if (hover >= 0) { const [r0, g0, b0] = viridis(points[hover][2] / CAP); col.setRGB(r0, g0, b0); mesh.setColorAt(hover, col); }
      hover = h; canvas.classList.toggle("point", h >= 0);
      if (h >= 0) { col.setRGB(1, 0.75, 0.35); mesh.setColorAt(h, col); const [lon, lat, price, ocean] = points[h];
        $("tip").innerHTML = `<b>${money(price)}</b>actual median · ${ocean.toLowerCase()}<br>${lat.toFixed(2)}, ${lon.toFixed(2)} · click to probe`; }
      mesh.instanceColor.needsUpdate = true; $("tip").hidden = h < 0;
    }
    renderer.render(scene, camera);
  })();
  return {
    moveProbe(lon, lat) { probeTarget.set(toX(lon), 0, toZ(lat)); },
    setProbeHeight(h) { probeHT = h; },
    flyTo(lon, lat) { targetT.set(toX(lon), 0.6, toZ(lat)); distT = innerWidth < 820 ? 9 : 7; pitch = Math.max(pitch, 0.7); },
  };
}

/* ---------- start ---------- */
sync();
refresh();
Promise.all([api("/api/stats"), api("/api/metrics")]).then(async ([s, m]) => {
  stats = s; renderPresets(); renderModel(m);
  try {
    const probe = document.createElement("canvas");
    if (!(probe.getContext("webgl2") || probe.getContext("webgl"))) throw new Error("WebGL is not available");
    world = await createField($("field"), s.map_points);
    world.moveProbe(state.longitude, state.latitude); world.setProbeHeight(heightOf(Number($("price").dataset.v) || 200000));
  } catch (e) {
    $("err").textContent = `3D view unavailable here (${e.message}). The model and controls still work.`; $("err").hidden = false;
  }
}).catch(() => { $("err").textContent = "Could not load the map data."; $("err").hidden = false; });
