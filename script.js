// Estimata front end: live predictions, map picker, what-if chart, model dashboard.
const $ = (id) => document.getElementById(id);
const money = (n) => "$" + Math.round(n).toLocaleString("en-US");
const NUMERIC = ["longitude", "latitude", "housing_median_age", "total_rooms", "total_bedrooms", "population", "households", "median_income"];
const FEATURE_LABELS = {
  latitude: "Latitude", longitude: "Longitude", median_income: "Median income", total_rooms: "Total rooms",
  population: "Population", households: "Households", ocean_proximity: "Ocean proximity",
  total_bedrooms: "Total bedrooms", housing_median_age: "House age",
};
const DEFAULT = { longitude: -118.25, latitude: 34.05, housing_median_age: 28, total_rooms: 2100,
  total_bedrooms: 430, population: 1150, households: 400, median_income: 3.5, ocean_proximity: "<1H OCEAN" };

let state = { ...DEFAULT };
let stats = null;
let lastResult = null;
let timer = null;
let requestId = 0;
const store = {
  get(k, d) { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* ignore */ } },
};

async function api(path, body) {
  const res = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
  return data;
}

/* ---------- Controls ---------- */
function buildSliders() {
  document.querySelectorAll(".field").forEach((el) => {
    const { key, min, max, step, label, unit } = el.dataset;
    el.innerHTML = `
      <div class="field-top"><label for="${key}">${label}</label><output id="${key}-out"></output></div>
      <input type="range" id="${key}" min="${min}" max="${max}" step="${step}" aria-describedby="${key}-out">`;
    el.querySelector("input").addEventListener("input", (e) => update({ [key]: Number(e.target.value) }));
    el.dataset.unitText = unit;
  });
  ["latitude", "longitude"].forEach((k) => $(k).addEventListener("change", (e) => update({ [k]: Number(e.target.value) })));
  $("ocean_proximity").addEventListener("change", (e) => update({ ocean_proximity: e.target.value }));
}

function syncControls() {
  document.querySelectorAll(".field").forEach((el) => {
    const key = el.dataset.key;
    $(key).value = state[key];
    const v = state[key];
    const shown = Number(el.dataset.step) >= 1 ? Math.round(v).toLocaleString() : v.toFixed(1);
    $(`${key}-out`).textContent = `${shown} ${el.dataset.unitText}`.trim();
  });
  $("latitude").value = state.latitude.toFixed(2);
  $("longitude").value = state.longitude.toFixed(2);
  $("ocean_proximity").value = state.ocean_proximity;
  $("rph").textContent = (state.total_rooms / state.households).toFixed(1);
  $("pph").textContent = (state.population / state.households).toFixed(1);
  $("bpr").textContent = `${Math.round((state.total_bedrooms / state.total_rooms) * 100)}%`;
}

function update(patch, { immediate = false } = {}) {
  state = { ...state, ...patch };
  if (state.total_bedrooms > state.total_rooms) state.total_bedrooms = state.total_rooms;
  document.querySelectorAll(".chip").forEach((c) => c.classList.remove("active"));
  syncControls();
  drawMap();
  clearTimeout(timer);
  timer = setTimeout(refresh, immediate ? 0 : 250);
}

/* ---------- Prediction ---------- */
async function refresh() {
  const id = ++requestId;
  $("error").hidden = true;
  try {
    const [pred, sweep] = await Promise.all([
      api("/predict", state),
      api("/api/sensitivity", { feature: $("sweep-feature").value, input: state, points: 30 }),
    ]);
    if (id !== requestId) return;
    showPrediction(pred);
    drawChart(sweep);
  } catch (err) {
    if (id !== requestId) return;
    $("error").textContent = err.message;
    $("error").hidden = false;
  }
}

function animateNumber(el, to) {
  const from = Number(el.dataset.value || to * 0.8);
  const start = performance.now();
  const dur = matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : 600;
  const step = (t) => {
    const p = dur ? Math.min((t - start) / dur, 1) : 1;
    const eased = 1 - Math.pow(1 - p, 3);
    el.textContent = money(from + (to - from) * eased);
    if (p < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
  el.dataset.value = to;
}

function showPrediction(r) {
  lastResult = r;
  animateNumber($("price"), r.predicted_median_house_value);
  $("range").textContent = `80% range ${money(r.range[0])} – ${money(r.range[1])} · 8 in 10 test predictions were within ±${money(r.error_band_80)}`;
  $("gauge-marker").style.left = `${r.percentile}%`;
  $("pct").innerHTML = `Pricier than <strong>${r.percentile}%</strong> of California census areas`;
  $("warn").hidden = !r.near_price_cap;
}

/* ---------- What-if chart ---------- */
function drawChart({ feature, values, prices }) {
  const W = 560, H = 260, L = 64, R = 16, T = 16, B = 34;
  const minV = values[0], maxV = values[values.length - 1];
  const maxP = Math.max(...prices) * 1.08, minP = Math.min(...prices) * 0.9;
  const x = (v) => L + ((v - minV) / (maxV - minV)) * (W - L - R);
  const y = (p) => T + (1 - (p - minP) / (maxP - minP)) * (H - T - B);
  const pts = values.map((v, i) => `${x(v).toFixed(1)},${y(prices[i]).toFixed(1)}`);
  const current = feature === "rooms_per_household" ? state.total_rooms / state.households : state[feature];
  const cx = x(Math.min(Math.max(current, minV), maxV));
  const nearest = values.reduce((best, v, i) => (Math.abs(v - current) < Math.abs(values[best] - current) ? i : best), 0);
  const ticksY = [0, 0.5, 1].map((f) => minP + (maxP - minP) * f);
  const ticksX = [0, 0.25, 0.5, 0.75, 1].map((f) => minV + (maxV - minV) * f);
  $("chart").innerHTML = `
    <defs>
      <linearGradient id="lineGrad" x1="0" x2="1"><stop offset="0" stop-color="#35b779"/><stop offset="1" stop-color="#c4f04d"/></linearGradient>
      <linearGradient id="areaGrad" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="rgba(196,240,77,0.22)"/><stop offset="1" stop-color="rgba(196,240,77,0)"/></linearGradient>
    </defs>
    ${ticksY.map((p) => `<line class="axis" x1="${L}" x2="${W - R}" y1="${y(p)}" y2="${y(p)}"/><text x="${L - 8}" y="${y(p) + 4}" text-anchor="end">$${Math.round(p / 1000)}k</text>`).join("")}
    ${ticksX.map((v) => `<text x="${x(v)}" y="${H - 10}" text-anchor="middle">${Math.abs(v) >= 100 ? v.toFixed(1) : v.toFixed(1)}</text>`).join("")}
    <polygon class="area" points="${L},${H - B} ${pts.join(" ")} ${W - R},${H - B}"/>
    <polyline class="line" points="${pts.join(" ")}"/>
    <line x1="${cx}" x2="${cx}" y1="${T}" y2="${H - B}" stroke="rgba(255,255,255,0.35)" stroke-dasharray="4 4"/>
    <circle class="now" cx="${cx}" cy="${y(prices[nearest])}" r="6"/>`;
  const label = $("sweep-feature").selectedOptions[0].textContent;
  const gain = prices[prices.length - 1] - prices[0];
  $("chart-note").textContent = `Keeping everything else fixed, moving ${label.toLowerCase()} across its range changes the estimate by ${gain >= 0 ? "+" : "−"}${money(Math.abs(gain))}. The dot marks your current value.`;
}

/* ---------- Map ---------- */
const BOUNDS = { lonMin: -124.5, lonMax: -114.0, latMin: 32.4, latMax: 42.1 };
function colour(price) {
  const t = Math.min(price / 500000, 1);
  // Viridis: perceptually uniform, so colour differences match price differences.
  const stops = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
  const s = Math.min(Math.floor(t * 4), 3), f = t * 4 - s;
  const c = stops[s].map((a, i) => Math.round(a + (stops[s + 1][i] - a) * f));
  return `rgb(${c.join(",")})`;
}
function project(lon, lat, w, h) {
  return [((lon - BOUNDS.lonMin) / (BOUNDS.lonMax - BOUNDS.lonMin)) * w, (1 - (lat - BOUNDS.latMin) / (BOUNDS.latMax - BOUNDS.latMin)) * h];
}
function drawMap() {
  if (!stats) return;
  const c = $("map"), ctx = c.getContext("2d"), w = c.width, h = c.height;
  ctx.clearRect(0, 0, w, h);
  for (const [lon, lat, price] of stats.map_points) {
    const [px, py] = project(lon, lat, w, h);
    ctx.fillStyle = colour(price);
    ctx.globalAlpha = 0.75;
    ctx.beginPath(); ctx.arc(px, py, 2.2, 0, Math.PI * 2); ctx.fill();
  }
  ctx.globalAlpha = 1;
  const [mx, my] = project(state.longitude, state.latitude, w, h);
  ctx.strokeStyle = "#ffb23e"; ctx.lineWidth = 2.5;
  ctx.shadowColor = "#ffb23e"; ctx.shadowBlur = 16;
  ctx.beginPath(); ctx.arc(mx, my, 9, 0, Math.PI * 2); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(mx - 16, my); ctx.lineTo(mx + 16, my); ctx.moveTo(mx, my - 16); ctx.lineTo(mx, my + 16); ctx.stroke();
  ctx.shadowBlur = 0;
}
function onMapClick(e) {
  const c = $("map"), rect = c.getBoundingClientRect();
  const px = ((e.clientX - rect.left) / rect.width) * c.width, py = ((e.clientY - rect.top) / rect.height) * c.height;
  const lon = BOUNDS.lonMin + (px / c.width) * (BOUNDS.lonMax - BOUNDS.lonMin);
  const lat = BOUNDS.latMin + (1 - py / c.height) * (BOUNDS.latMax - BOUNDS.latMin);
  // Snap to the nearest real census area so location and ocean proximity stay realistic.
  let best = null, bestD = Infinity;
  for (const p of stats.map_points) {
    const d = (p[0] - lon) ** 2 + (p[1] - lat) ** 2;
    if (d < bestD) { bestD = d; best = p; }
  }
  update({ longitude: best[0], latitude: best[1], ocean_proximity: best[3] }, { immediate: true });
}

/* ---------- Model dashboard ---------- */
function renderModel(m) {
  const t = m.test;
  const better = Math.round((1 - t.rmse / m.mean_baseline_test_rmse) * 100);
  $("kpis").innerHTML = [
    ["R² (test)", t.r2.toFixed(2)], ["Typical error (MAE)", money(t.mae)],
    ["RMSE (test)", money(t.rmse)], ["Better than baseline", `${better}%`],
  ].map(([k, v]) => `<div class="kpi"><span>${k}</span><strong>${v}</strong></div>`).join("");

  const imp = Object.entries(m.permutation_importance_rmse_increase).sort((a, b) => b[1] - a[1]);
  const maxImp = Math.max(...imp.map(([, v]) => v));
  $("importance").innerHTML = imp.map(([k, v]) => `
    <div class="bar"><span>${FEATURE_LABELS[k] || k}</span><div class="bar-track"><div class="bar-fill" data-w="${(v / maxImp) * 100}"></div></div><em>+${money(v)}</em></div>`).join("");

  const cv = Object.entries(m.cross_validation).sort((a, b) => a[1].cv_rmse_mean - b[1].cv_rmse_mean);
  const maxCv = Math.max(...cv.map(([, v]) => v.cv_rmse_mean));
  $("cv").innerHTML = cv.map(([k, v]) => `
    <div class="bar ${k === m.best_model ? "best" : ""}"><span>${k}</span><div class="bar-track"><div class="bar-fill" data-w="${(v.cv_rmse_mean / maxCv) * 100}"></div></div><em>${money(v.cv_rmse_mean)}</em></div>`).join("");
  requestAnimationFrame(() => document.querySelectorAll(".bar-fill").forEach((b) => (b.style.width = `${b.dataset.w}%`)));
}

/* ---------- Presets & history ---------- */
function renderPresets() {
  $("presets").innerHTML = "";
  stats.presets.forEach((p) => {
    const b = document.createElement("button");
    b.type = "button"; b.className = "chip"; b.textContent = p.name;
    b.title = `Median of ${p.blocks} real census areas · actual median value ${money(p.median_value)}`;
    b.addEventListener("click", () => {
      const input = { ...p.input };
      ["total_rooms", "total_bedrooms", "population", "households", "housing_median_age"].forEach((k) => (input[k] = Math.round(input[k])));
      update(input, { immediate: true });
      b.classList.add("active");
    });
    $("presets").append(b);
  });
}
function renderHistory() {
  const list = store.get("estimata-history", []);
  $("history").innerHTML = list.map((h, i) => `
    <li><span>${h.label}</span><strong>${money(h.price)}</strong>
      <span><button data-load="${i}" aria-label="Load scenario">Load</button> <button data-del="${i}" aria-label="Delete scenario">✕</button></span></li>`).join("");
  $("history-empty").hidden = list.length > 0;
}
$("history").addEventListener("click", (e) => {
  const list = store.get("estimata-history", []);
  if (e.target.dataset.load) update({ ...list[e.target.dataset.load].input }, { immediate: true });
  if (e.target.dataset.del) { list.splice(e.target.dataset.del, 1); store.set("estimata-history", list); renderHistory(); }
});
$("save").addEventListener("click", () => {
  if (!lastResult) return;
  const list = store.get("estimata-history", []);
  const label = `Income ${state.median_income.toFixed(1)} · ${state.ocean_proximity} · ${state.latitude.toFixed(1)}, ${state.longitude.toFixed(1)}`;
  list.unshift({ label, price: lastResult.predicted_median_house_value, input: { ...state } });
  store.set("estimata-history", list.slice(0, 6));
  renderHistory();
});

/* ---------- Init ---------- */
$("sweep-feature").addEventListener("change", () => refresh());
$("map").addEventListener("click", onMapClick);
buildSliders();
syncControls();
renderHistory();
Promise.all([api("/api/stats"), api("/api/metrics")]).then(([s, m]) => {
  stats = s;
  renderPresets();
  renderModel(m);
  drawMap();
}).catch(() => { $("error").textContent = "Could not load model details."; $("error").hidden = false; });
refresh();
