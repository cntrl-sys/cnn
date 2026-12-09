'use strict';
/* ====================== Grundlagen ====================== */
const S = 48, CLS = CNN.CLASSES;
const NAME = { cat: 'Katze', dog: 'Hund', bird: 'Vogel' };
const $ = s => document.querySelector(s);
const state = { data: null, net: null, hist: { loss: [], tr: [], te: [] }, training: false, stop: false, info: '' };
const tick = () => new Promise(r => setTimeout(r, 0));
const argmax = a => a.indexOf(Math.max(...a));
const pct = v => Math.round(v * 100) + ' %';

const work = document.createElement('canvas'); work.width = work.height = S;
const wctx = work.getContext('2d', { willReadFrequently: true });
function imgToInput(img) {
  const w = img.naturalWidth || img.width, h = img.naturalHeight || img.height, m = Math.min(w, h);
  wctx.imageSmoothingEnabled = true; wctx.imageSmoothingQuality = 'high';
  wctx.fillStyle = '#fff'; wctx.fillRect(0, 0, S, S);
  wctx.drawImage(img, (w - m) / 2, (h - m) / 2, m, m, 0, 0, S, S);
  const d = wctx.getImageData(0, 0, S, S).data;
  return { x: CNN.toInput(d, S), rgba: new Uint8ClampedArray(d) };
}
function loadImg(url) { return new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = url; }); }

/* ====================== Tabs ====================== */
function showTab(id) {
  document.querySelectorAll('nav.tabs button').forEach(b => b.classList.toggle('on', b.dataset.tab === id));
  document.querySelectorAll('section.tab').forEach(s => s.classList.toggle('on', s.id === 'tab-' + id));
  history.replaceState(null, '', '#' + id);
  if (id === 'training') drawFilters();
}
document.querySelectorAll('nav.tabs button').forEach(b => b.onclick = () => showTab(b.dataset.tab));

/* ====================== Daten laden ====================== */
async function loadDataset() {
  let man;
  try { man = await (await fetch('/api/manifest', { cache: 'no-store' })).json(); }
  catch (e) { man = await (await fetch('dataset/manifest.json')).json(); }
  const jobs = [];
  for (const sp of ['train', 'test']) CLS.forEach((c, ci) => (man[sp][c] || []).forEach(n => jobs.push({ sp, cls: c, ci, url: `dataset/${sp}/${c}/${n}` })));
  if (!jobs.length) throw new Error('Keine Bilder gefunden');
  const out = { train: [], test: [] };
  let next = 0, done = 0;
  async function worker() {
    while (next < jobs.length) {
      const j = jobs[next++];
      try { const img = await loadImg(j.url); const { x } = imgToInput(img); out[j.sp].push({ x, ci: j.ci, cls: j.cls, url: j.url }); } catch (e) { }
      if (++done % 40 === 0) $('#modelStatus').textContent = `Lade Bilder ${done}/${jobs.length} …`;
    }
  }
  await Promise.all(Array.from({ length: 10 }, worker));
  return out;
}

function renderData() {
  const d = state.data, st = $('#stats'); st.innerHTML = '';
  CLS.forEach(c => {
    const tr = d.train.filter(i => i.cls === c).length, te = d.test.filter(i => i.cls === c).length;
    st.insertAdjacentHTML('beforeend', `<div class="stat ${c}"><span>${NAME[c].toUpperCase()}</span><b>${tr}</b><span>Trainingsbilder · ${te} Testbilder</span></div>`);
  });
  shuffleSamples();
  const maxN = Math.max(64, Math.min(1200, d.train.length));
  $('#perEpoch').max = maxN; $('#perEpoch').value = Math.min(600, maxN); $('#vPer').textContent = $('#perEpoch').value;
}
function shuffleSamples() {
  const box = $('#samples'); box.innerHTML = '';
  CLS.forEach(c => {
    const arr = state.data.train.filter(i => i.cls === c).sort(() => Math.random() - .5).slice(0, 8);
    box.insertAdjacentHTML('beforeend', `<div class="rowlabel">${NAME[c]}</div><div class="samples">${arr.map(i => `<img src="${i.url}" alt="${NAME[c]}">`).join('')}</div>`);
  });
  pixDemo();
}
$('#reshuffle').onclick = shuffleSamples;
async function pixDemo() {
  const it = state.data.train[Math.floor(Math.random() * state.data.train.length)];
  const img = await loadImg(it.url), cv = $('#pixDemo'), g = cv.getContext('2d');
  g.fillStyle = '#fff'; g.fillRect(0, 0, 480, 240);
  g.imageSmoothingEnabled = true; g.drawImage(img, 0, 0, 220, 220);
  const { rgba } = imgToInput(img), t = document.createElement('canvas'); t.width = t.height = S;
  t.getContext('2d').putImageData(new ImageData(rgba, S, S), 0, 0);
  g.imageSmoothingEnabled = false; g.drawImage(t, 250, 0, 220, 220);
  g.fillStyle = '#475569'; g.font = '12px sans-serif'; g.fillText('Original', 0, 236); g.fillText('48 × 48 Pixel', 250, 236);
}

/* ====================== Diagramme / Filter ====================== */
function drawChart(cv, series, yMax) {
  const g = cv.getContext('2d'), W = cv.width, H = cv.height, L = 40, B = 24, T = 10, R = 10;
  g.clearRect(0, 0, W, H); g.font = '12px sans-serif'; g.strokeStyle = '#E2E8F0'; g.fillStyle = '#64748B';
  for (let i = 0; i <= 4; i++) { const y = T + (H - T - B) * i / 4; g.beginPath(); g.moveTo(L, y); g.lineTo(W - R, y); g.stroke(); g.fillText((yMax * (1 - i / 4)).toFixed(yMax > 1.5 ? 1 : 2), 4, y + 4); }
  const n = Math.max(2, ...series.map(s => s.d.length));
  g.fillText('Epoche', W / 2 - 20, H - 4);
  series.forEach(s => {
    g.strokeStyle = s.c; g.lineWidth = 3; g.beginPath();
    s.d.forEach((v, i) => { const x = L + (W - L - R) * (n === 1 ? 0 : i / (n - 1)), y = T + (H - T - B) * (1 - Math.min(1, v / yMax)); i ? g.lineTo(x, y) : g.moveTo(x, y); });
    g.stroke();
    s.d.forEach((v, i) => { const x = L + (W - L - R) * (i / (n - 1)), y = T + (H - T - B) * (1 - Math.min(1, v / yMax)); g.fillStyle = s.c; g.beginPath(); g.arc(x, y, 3.5, 0, 7); g.fill(); });
  });
  let lx = L + 8; series.forEach(s => { g.fillStyle = s.c; g.fillRect(lx, T + 4, 14, 4); g.fillStyle = '#334155'; g.fillText(s.n, lx + 20, T + 10); lx += 110; });
}
function drawCharts() {
  const h = state.hist;
  drawChart($('#chLoss'), [{ d: h.loss, c: '#D9640B', n: 'Loss' }], Math.max(1.2, ...h.loss));
  drawChart($('#chAcc'), [{ d: h.tr, c: '#0B7A87', n: 'Training' }, { d: h.te, c: '#2F5D8C', n: 'Test' }], 1);
}
function drawFilters() {
  const cv = $('#filters'), g = cv.getContext('2d'), net = state.net; g.clearRect(0, 0, cv.width, cv.height);
  if (!net) return;
  const w = net.p.w1, nf = net.f[0], cs = 12, tile = 36, per = 4;
  for (let f = 0; f < nf; f++) {
    let mx = 1e-6; for (let i = 0; i < 27; i++) mx = Math.max(mx, Math.abs(w[f * 27 + i]));
    const ox = 8 + (f % per) * 72, oy = 8 + Math.floor(f / per) * 88;
    for (let y = 0; y < 3; y++) for (let x = 0; x < 3; x++) {
      const c = [0, 1, 2].map(ch => Math.round(128 + 127 * w[f * 27 + ch * 9 + y * 3 + x] / mx));
      g.fillStyle = `rgb(${c})`; g.fillRect(ox + x * cs, oy + y * cs, cs, cs);
    }
    g.fillStyle = '#475569'; g.font = '11px sans-serif'; g.fillText('Filter ' + (f + 1), ox, oy + 50);
  }
}

/* ====================== Auswertung ====================== */
function evaluate(set) {
  const conf = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], wrong = []; let ok = 0;
  for (const it of set) {
    const p = state.net.predict(it.x), k = argmax(p); conf[it.ci][k]++;
    if (k === it.ci) ok++; else wrong.push({ it, k });
  }
  return { acc: set.length ? ok / set.length : 0, conf, wrong };
}
function showEval(ev) {
  let h = '<table class="conf"><tr><th>wahr \\ erkannt</th>' + CLS.map(c => `<th>${NAME[c]}</th>`).join('') + '</tr>';
  ev.conf.forEach((row, i) => {
    const tot = row.reduce((a, b) => a + b, 0) || 1;
    h += `<tr><th>${NAME[CLS[i]]}</th>` + row.map((v, j) => `<td style="background:${j === i ? `rgba(11,122,135,${.15 + .7 * v / tot})` : `rgba(217,100,11,${v ? .15 + .7 * v / tot : 0})`}">${v}</td>`).join('') + '</tr>';
  });
  h += '</table>';
  h += `<p style="margin:10px 0 0">Von ${state.data.test.length} ungesehenen Testbildern erkannt: <b>${pct(ev.acc)}</b></p>`;
  if (ev.wrong.length) h += '<div class="wrongs">' + ev.wrong.slice(0, 12).map(w => `<figure><img src="${w.it.url}"><br>${NAME[w.it.cls]} → ${NAME[CLS[w.k]]}</figure>`).join('') + '</div>';
  $('#evalBox').innerHTML = h;
}
function setModelStatus() {
  const n = state.net, ok = n && n.epochs > 0;
  $('#modelDot').className = 'dot ' + (ok ? 'ok' : 'warn');
  $('#modelStatus').textContent = ok ? `Modell bereit · ${n.epochs} Epochen${state.info ? ' · ' + state.info : ''}` : 'Noch nicht trainiert';
}

/* ====================== Training ====================== */
async function train() {
  if (state.training) return;
  const epochs = +$('#epochs').value, lr = +$('#lr').value, per = +$('#perEpoch').value, aug = $('#aug').checked;
  const tr = state.data.train, te = state.data.test, net = state.net, r = CNN.rng((Date.now() & 0xffff) | 1);
  state.training = true; state.stop = false;
  $('#btnTrain').disabled = true; $('#btnStop').disabled = false;
  const t0 = Date.now();
  for (let e = 0; e < epochs && !state.stop; e++) {
    const idx = CNN.shuffle([...tr.keys()], r).slice(0, per);
    let L = 0, ok = 0, n = 0;
    for (let b = 0; b < idx.length && !state.stop; b += 16) {
      const ids = idx.slice(b, b + 16);
      const R = net.trainBatch(ids.map(i => aug ? CNN.augment(tr[i].x, S, r) : tr[i].x), ids.map(i => tr[i].ci), lr);
      L += R.loss * ids.length; ok += R.correct; n += ids.length;
      $('#prog').style.width = ((e + b / idx.length) / epochs * 100) + '%';
      const done = (e + (b + 16) / idx.length) / epochs, el = (Date.now() - t0) / 1000;
      $('#trainMsg').textContent = `Epoche ${e + 1} von ${epochs} · noch etwa ${Math.max(0, Math.round(el / Math.max(.01, done) - el))} s`;
      if ((b / 16) % 5 === 0) drawFilters();
      await tick();
    }
    if (!n) break;
    net.epochs++;
    const ev = evaluate(te);
    state.hist.loss.push(L / n); state.hist.tr.push(ok / n); state.hist.te.push(ev.acc);
    $('#kEpoch').textContent = net.epochs; $('#kLoss').textContent = (L / n).toFixed(3);
    $('#kTrain').textContent = pct(ok / n); $('#kTest').textContent = pct(ev.acc);
    drawCharts(); drawFilters(); showEval(ev); setModelStatus();
    await tick();
  }
  state.training = false; $('#btnTrain').disabled = false; $('#btnStop').disabled = true;
  $('#prog').style.width = '100%'; $('#trainMsg').textContent = state.stop ? 'Gestoppt.' : 'Fertig! Jetzt unter „Erkennung“ ausprobieren.';
  state.info = ''; setModelStatus(); saveModel(true);
}
function modelObj() { const o = state.net.toJSON(); o.hist = state.hist; return o; }
function saveModel(quiet) {
  const json = JSON.stringify(modelObj());
  try { localStorage.setItem('cnn-labor-model', json); } catch (e) { }
  fetch('/api/model', { method: 'POST', body: json }).catch(() => { });
  if (!quiet) { const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([json], { type: 'application/json' })); a.download = 'model.json'; a.click(); }
}
function adoptModel(o, info) {
  state.net = CNN.Net.fromJSON(o); state.hist = o.hist || { loss: [], tr: [], te: [] }; state.info = info || '';
  const h = state.hist, last = h.te.length - 1;
  $('#kEpoch').textContent = state.net.epochs; $('#kLoss').textContent = last >= 0 ? h.loss[last].toFixed(3) : '–';
  $('#kTrain').textContent = last >= 0 ? pct(h.tr[last]) : '–'; $('#kTest').textContent = last >= 0 ? pct(h.te[last]) : '–';
  drawCharts(); drawFilters(); setModelStatus();
  if (state.data && state.net.epochs) showEval(evaluate(state.data.test));
}
$('#btnTrain').onclick = train;
$('#btnStop').onclick = () => state.stop = true;
$('#btnReset').onclick = () => { if (state.training) return; state.net = new CNN.Net({ seed: (Date.now() % 997) + 1 }); state.hist = { loss: [], tr: [], te: [] }; ['#kLoss', '#kTrain', '#kTest'].forEach(s => $(s).textContent = '–'); $('#kEpoch').textContent = 0; $('#evalBox').textContent = 'Nach der ersten Epoche erscheint hier die Verwechslungstabelle.'; $('#prog').style.width = 0; $('#trainMsg').textContent = 'Neues, ungelerntes Netz.'; drawCharts(); drawFilters(); setModelStatus(); };
$('#btnPre').onclick = async () => { if (state.training) return; try { adoptModel(await (await fetch('model.json', { cache: 'no-store' })).json(), 'vortrainiert'); $('#trainMsg').textContent = 'Vortrainiertes Modell geladen.'; } catch (e) { $('#trainMsg').textContent = 'model.json nicht gefunden.'; } };
$('#btnSave').onclick = () => saveModel(false);
$('#epochs').oninput = e => $('#vEpochs').textContent = e.target.value;
$('#perEpoch').oninput = e => $('#vPer').textContent = e.target.value;

/* ====================== Erkennung: Analyse ====================== */
const NAVY = '#14213D', TEAL = '#0B7A87', OR = '#D9640B', PANEL = '#F1F5F9', SLATE = '#475569', LINE = '#CBD5E1', GREEN = '#2E8B57';
const FONT = '"Lato","Segoe UI",system-ui,sans-serif';
let A = null;

function mapCv(arr, off, h, w, mx) {
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  if (mx == null) { mx = 1e-6; for (let i = 0; i < h * w; i++) mx = Math.max(mx, arr[off + i]); }
  const id = new ImageData(w, h), lo = [241, 245, 249], hi = [11, 122, 135], dk = [20, 33, 61];
  for (let i = 0; i < h * w; i++) {
    const v = Math.min(1, Math.max(0, arr[off + i] / mx)), a = v < .7 ? v / .7 : 1, b = v < .7 ? 0 : (v - .7) / .3;
    for (let k = 0; k < 3; k++) id.data[i * 4 + k] = (lo[k] + (hi[k] - lo[k]) * a) * (1 - b * .45) + dk[k] * b * .45;
    id.data[i * 4 + 3] = 255;
  }
  c.getContext('2d').putImageData(id, 0, 0); return c;
}
function rgbaCv(rgba) { const c = document.createElement('canvas'); c.width = c.height = S; c.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(rgba), S, S), 0, 0); return c; }

function analyzeCam(cam) {
  const n = 12, v = Array.from(cam, x => Math.max(0, x)), mx = Math.max(...v);
  if (mx <= 1e-6) return { box: null, hot: [] };
  const u = v.map(x => x / mx), seen = new Uint8Array(144); let best = null;
  for (let i = 0; i < 144; i++) {
    if (u[i] < .5 || seen[i]) continue;
    const q = [i], cells = []; seen[i] = 1;
    while (q.length) {
      const c = q.pop(); cells.push(c); const x = c % n, y = (c / n) | 0;
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        const nx = x + dx, ny = y + dy; if (nx < 0 || ny < 0 || nx >= n || ny >= n) continue;
        const j = ny * n + nx; if (!seen[j] && u[j] >= .5) { seen[j] = 1; q.push(j); }
      }
    }
    const sum = cells.reduce((a, c) => a + u[c], 0);
    if (!best || sum > best.sum) best = { sum, cells };
  }
  const xs = best.cells.map(c => c % n), ys = best.cells.map(c => (c / n) | 0);
  const box = { x0: Math.min(...xs), y0: Math.min(...ys), x1: Math.max(...xs) + 1, y1: Math.max(...ys) + 1 };
  const cand = [];
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    const val = u[y * n + x]; if (val < .6) continue; let ok = true;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) { const nx = x + dx, ny = y + dy; if (nx >= 0 && ny >= 0 && nx < n && ny < n && u[ny * n + nx] > val) ok = false; }
    if (ok) cand.push({ x, y, val });
  }
  cand.sort((a, b) => b.val - a.val);
  const hot = []; for (const c of cand) if (hot.every(h => Math.max(Math.abs(h.x - c.x), Math.abs(h.y - c.y)) >= 3) && hot.length < 3) hot.push(c);
  return { box, hot };
}
function region(cx, cy) {
  const v = cy < 4 ? 'oben' : cy > 7 ? 'unten' : '', h = cx < 4 ? 'links' : cx > 7 ? 'rechts' : '';
  if (!v && !h) return 'Bildmitte'; if (v && !h) return v + ' in der Mitte'; if (!v && h) return h + ' in der Mitte'; return v + ' ' + h;
}
function pickPatch(rgba) {
  const g = new Float32Array(S * S); for (let i = 0; i < S * S; i++) g[i] = .299 * rgba[i * 4] + .587 * rgba[i * 4 + 1] + .114 * rgba[i * 4 + 2];
  let best = { v: -1, x: 20, y: 20 };
  for (let y = 4; y <= S - 12; y += 2) for (let x = 4; x <= S - 12; x += 2) {
    let s = 0, s2 = 0; for (let j = 0; j < 8; j++) for (let i = 0; i < 8; i++) { const v = g[(y + j) * S + x + i]; s += v; s2 += v * v; }
    const vr = s2 / 64 - (s / 64) ** 2; if (vr > best.v) best = { v: vr, x, y };
  }
  return best;
}

async function analyze(url, label) {
  const net = state.net; if (!net) return;
  const img = await loadImg(url), { x, rgba } = imgToInput(img);
  const c = net.forward(x);
  const R = { url, label, x, rgba, probs: Array.from(c.probs), z: Array.from(c.z), a1: c.a1.slice(), p1: c.p1.slice(), a2: c.a2.slice(), p2: c.p2.slice(), a3: c.a3.slice(), gap: c.gap.slice() };
  R.pred = argmax(R.probs); R.cams = [0, 1, 2].map(k => net.cam(k)); R.contrib = [0, 1, 2].map(k => net.contributions(k));
  const oc = document.createElement('canvas'); oc.width = oc.height = 300;
  const w = img.naturalWidth || img.width, h = img.naturalHeight || img.height, m = Math.min(w, h), og = oc.getContext('2d');
  og.fillStyle = '#fff'; og.fillRect(0, 0, 300, 300); og.drawImage(img, (w - m) / 2, (h - m) / 2, m, m, 0, 0, 300, 300); R.orig = oc;
  R.pix = rgbaCv(rgba); R.patch = pickPatch(rgba);
  const [f1, f2, f3] = net.f; R.f0 = 0; let bs = -1;
  for (let f = 0; f < f1; f++) { let s = 0, s2 = 0; for (let i = 0; i < S * S; i++) { const v = R.a1[f * S * S + i]; s += v; s2 += v * v; } const vr = s2 / (S * S) - (s / (S * S)) ** 2; if (vr > bs) { bs = vr; R.f0 = f; } }
  R.m1 = []; R.q1 = []; R.m2 = []; R.q2 = []; R.m3 = [];
  for (let f = 0; f < f1; f++) { R.m1.push(mapCv(R.a1, f * 2304, 48, 48)); R.q1.push(mapCv(R.p1, f * 576, 24, 24)); }
  for (let f = 0; f < f2; f++) { R.m2.push(mapCv(R.a2, f * 576, 24, 24)); R.q2.push(mapCv(R.p2, f * 144, 12, 12)); }
  for (let f = 0; f < f3; f++) R.m3.push(mapCv(R.a3, f * 144, 12, 12));
  // Heatmaps
  const gmax = Math.max(1e-6, ...R.cams.map(cm => Math.max(0, ...cm)));
  R.heat = R.cams.map(cm => { const cv = document.createElement('canvas'); cv.width = cv.height = 12; const id = new ImageData(12, 12);
    for (let i = 0; i < 144; i++) { const v = Math.max(0, cm[i]) / gmax; id.data[i * 4] = 217; id.data[i * 4 + 1] = 100; id.data[i * 4 + 2] = 11; id.data[i * 4 + 3] = Math.round(Math.min(1, v) * 215); }
    cv.getContext('2d').putImageData(id, 0, 0); return cv; });
  R.camInfo = analyzeCam(R.cams[R.pred]);
  // Beweis durch Abdecken
  const bg = [0, 1, 2].map(k => ([0, S - 1].flatMap(yy => [0, S - 1].map(xx => rgba[(yy * S + xx) * 4 + k]))).reduce((a, b) => a + b, 0) / 4);
  R.occ = R.camInfo.hot.map(hs => {
    const cx = Math.round((hs.x + .5) * 4), cy = Math.round((hs.y + .5) * 4), hf = 5, x2 = Float32Array.from(x), r2 = new Uint8ClampedArray(rgba);
    for (let yy = Math.max(0, cy - hf); yy < Math.min(S, cy + hf); yy++) for (let xx = Math.max(0, cx - hf); xx < Math.min(S, cx + hf); xx++)
      for (let k = 0; k < 3; k++) { x2[k * S * S + yy * S + xx] = bg[k] / 255 - .5; r2[(yy * S + xx) * 4 + k] = bg[k]; }
    const p = net.predict(x2); return { hs, after: p[R.pred], cv: rgbaCv(r2), cx, cy };
  });
  net.forward(x);
  A = R; cur = 0; t = 0; hold = 0; heatClass = R.pred; playing = true;
  $('#stageEmpty').style.display = 'none'; updateStepper(); renderExplain(); updatePlayBtn();
}

/* ====================== Zeichen-Helfer ====================== */
const stage = $('#stage'), g = stage.getContext('2d'), dpr = Math.min(2, window.devicePixelRatio || 1);
stage.width = 1040 * dpr; stage.height = 540 * dpr;
const ease = t => t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3 - 2 * t);
const seg = (t, a, b) => ease((t - a) / (b - a));
const lin = (t, a, b) => Math.min(1, Math.max(0, (t - a) / (b - a)));
function rr(x, y, w, h, r, fill, stroke, lw) { g.beginPath(); g.roundRect(x, y, w, h, r); if (fill) { g.fillStyle = fill; g.fill(); } if (stroke) { g.strokeStyle = stroke; g.lineWidth = lw || 1; g.stroke(); } }
function cap(s, x, y, col) { g.font = `700 12px ${FONT}`; g.fillStyle = col || TEAL; if ('letterSpacing' in g) g.letterSpacing = '2px'; g.textAlign = 'left'; g.fillText(s.toUpperCase(), x, y); if ('letterSpacing' in g) g.letterSpacing = '0px'; }
function txt(s, x, y, size, w, col, al) { g.font = `${w || 400} ${size}px ${FONT}`; g.fillStyle = col || NAVY; g.textAlign = al || 'left'; g.fillText(s, x, y); }
function arrow(x1, y, x2, col) { g.strokeStyle = col || TEAL; g.fillStyle = col || TEAL; g.lineWidth = 5; g.beginPath(); g.moveTo(x1, y); g.lineTo(x2 - 12, y); g.stroke(); g.beginPath(); g.moveTo(x2, y); g.lineTo(x2 - 16, y - 11); g.lineTo(x2 - 16, y + 11); g.fill(); }
function reveal(cv, x, y, size, p) {
  const W = cv.width, H = cv.height, n = Math.floor(p * W * H), rows = Math.floor(n / W), cols = n % W, cs = size / W;
  g.imageSmoothingEnabled = false; g.save(); g.beginPath(); g.rect(x, y, size, rows * cs); g.rect(x, y + rows * cs, cols * cs, cs); g.clip(); g.drawImage(cv, x, y, size, size); g.restore();
}
function frame(x, y, s, col, lw) { g.strokeStyle = col || LINE; g.lineWidth = lw || 1; g.strokeRect(x, y, s, s); }
const cname = k => NAME[CLS[k]];

/* ====================== Schritte ====================== */
function s0(t) {
  const X = 60, Y = 70, Z = 300, cs = Z / S, p = A.patch;
  cap('Bild  →  Zahlen', X, 50); rr(X - 10, Y - 10, Z + 20, Z + 20, 12, PANEL);
  g.imageSmoothingEnabled = true; g.drawImage(A.orig, X, Y, Z, Z);
  g.globalAlpha = seg(t, .05, .3); g.imageSmoothingEnabled = false; g.drawImage(A.pix, X, Y, Z, Z); g.globalAlpha = 1;
  txt(t < .15 ? 'Original' : '48 × 48 Pixel', X, Y + Z + 30, 14, 700, SLATE);
  const MX = 470, MY = 70, C = 46, a = seg(t, .32, .42);
  if (a > 0) {
    g.globalAlpha = a; g.strokeStyle = OR; g.lineWidth = 3; g.strokeRect(X + p.x * cs, Y + p.y * cs, 8 * cs, 8 * cs);
    g.setLineDash([6, 5]); g.lineWidth = 1.5; g.beginPath(); g.moveTo(X + (p.x + 8) * cs, Y + p.y * cs); g.lineTo(MX, MY); g.moveTo(X + (p.x + 8) * cs, Y + (p.y + 8) * cs); g.lineTo(MX, MY + 8 * C); g.stroke(); g.setLineDash([]); g.globalAlpha = 1;
  }
  cap('Ausschnitt: 8 × 8 Pixel', MX, 50, OR);
  const n = Math.floor(seg(t, .42, .92) * 64);
  for (let i = 0; i < 64; i++) {
    const cx = MX + (i % 8) * C, cy = MY + ((i / 8) | 0) * C;
    if (i < n) {
      const q = ((p.y + ((i / 8) | 0)) * S + p.x + (i % 8)) * 4, v = Math.round(.299 * A.rgba[q] + .587 * A.rgba[q + 1] + .114 * A.rgba[q + 2]);
      g.fillStyle = `rgb(${v},${v},${v})`; g.fillRect(cx, cy, C - 2, C - 2); txt(String(v), cx + C / 2 - 1, cy + C / 2 + 5, 14, 700, v < 140 ? '#fff' : NAVY, 'center');
    } else { g.fillStyle = PANEL; g.fillRect(cx, cy, C - 2, C - 2); }
  }
  const lg = g.createLinearGradient(MX + 8 * C + 30, 0, MX + 8 * C + 30 + 150, 0); lg.addColorStop(0, '#000'); lg.addColorStop(1, '#fff');
  const lx = 850, ly = 90; cap('Helligkeit', lx, ly - 20); g.fillStyle = lg; g.fillRect(lx, ly, 150, 18); g.strokeStyle = LINE; g.strokeRect(lx, ly, 150, 18);
  txt('0 = schwarz', lx, ly + 38, 13, 700, SLATE); txt('255 = weiß', lx + 150, ly + 38, 13, 700, SLATE, 'right');
  if (t > .8) {
    const q = ((p.y + 3) * S + p.x + 3) * 4; g.globalAlpha = seg(t, .8, .95);
    cap('Farbe', lx, 190); g.fillStyle = `rgb(${A.rgba[q]},${A.rgba[q + 1]},${A.rgba[q + 2]})`; g.fillRect(lx, 202, 44, 44); g.strokeStyle = LINE; g.strokeRect(lx, 202, 44, 44);
    txt(`R ${A.rgba[q]}`, lx + 56, 220, 14, 700, '#C0392B'); txt(`G ${A.rgba[q + 1]}`, lx + 56, 238, 14, 700, GREEN); txt(`B ${A.rgba[q + 2]}`, lx + 106, 220, 14, 700, '#2F5D8C');
    txt('3 Zahlen pro Pixel', lx, 270, 13, 400, SLATE); g.globalAlpha = 1;
  }
}
function tiles(list, cols, x0, y0, sz, gap, p0, p1, t, t0) {
  list.forEach((cv, i) => {
    const x = x0 + (i % cols) * (sz + gap), y = y0 + ((i / cols) | 0) * (sz + gap);
    g.fillStyle = '#F8FAFC'; g.fillRect(x, y, sz, sz);
    const pr = lin(t, p0 + i * (p1 - p0) * .6 / list.length, p0 + i * (p1 - p0) * .6 / list.length + (p1 - p0) * .4); if (pr > 0) reveal(cv, x, y, sz, ease(pr));
    frame(x, y, sz, LINE);
  });
}
function s1(t) {
  const Z = 300, X = 40, Y = 70, cs = Z / S, f = A.f0, W = state.net.p.w1;
  cap('Eingabebild', X, 50); rr(X - 8, Y - 8, Z + 16, Z + 16, 10, PANEL); g.imageSmoothingEnabled = false; g.drawImage(A.pix, X, Y, Z, Z);
  const ps = seg(t, 0, .55), n = Math.min(S * S - 1, Math.floor(ps * S * S)), row = (n / S) | 0, col = n % S;
  g.strokeStyle = OR; g.lineWidth = 3; g.strokeRect(X + (col - 1) * cs, Y + (row - 1) * cs, 3 * cs, 3 * cs);
  cap(`Filter ${f + 1}`, 365, 50, OR);
  for (let y = 0; y < 3; y++) for (let x = 0; x < 3; x++) {
    const v = (W[f * 27 + y * 3 + x] + W[f * 27 + 9 + y * 3 + x] + W[f * 27 + 18 + y * 3 + x]) / 3, a = Math.min(1, Math.abs(v) * 1.2);
    g.fillStyle = v >= 0 ? `rgba(11,122,135,${.12 + a * .7})` : `rgba(217,100,11,${.12 + a * .7})`; g.fillRect(365 + x * 46, 100 + y * 46, 44, 44);
    txt(v.toFixed(1), 365 + x * 46 + 22, 100 + y * 46 + 28, 13, 700, a > .5 ? '#fff' : NAVY, 'center');
  }
  txt('Fenster × Filter', 365, 262, 13, 700, SLATE); txt('= ein Wert pro Stelle', 365, 280, 13, 400, SLATE);
  arrow(500, 170, 540, TEAL);
  const MX = 560; cap('Feature Map (48 × 48)', MX, 50); rr(MX - 8, Y - 8, Z + 16, Z + 16, 10, PANEL);
  g.fillStyle = '#fff'; g.fillRect(MX, Y, Z, Z); reveal(A.m1[f], MX, Y, Z, ps);
  if (ps < 1) { g.strokeStyle = OR; g.lineWidth = 3; g.strokeRect(MX + (col - 1) * cs, Y + (row - 1) * cs, 3 * cs, 3 * cs); }
  const val = A.a1[f * 2304 + row * S + col]; cap('Wert hier', 900, 90); txt(val.toFixed(1), 900, 140, 40, 800, val > .3 ? TEAL : SLATE);
  txt(val > .3 ? 'Treffer!' : 'kein Treffer', 900, 166, 14, 700, val > .3 ? TEAL : SLATE);
  cap(`Alle ${A.m1.length} Filter von Schicht 1`, 31, 408 - 14);
  const pr = seg(t, .55, 1);
  A.m1.forEach((cv, i) => { const x = 31 + i * 124, y = 404, a = lin(pr, i / 10, i / 10 + .35); g.fillStyle = '#F8FAFC'; g.fillRect(x, y, 110, 110); if (a > 0) { g.globalAlpha = a; g.imageSmoothingEnabled = false; g.drawImage(cv, x, y, 110, 110); g.globalAlpha = 1; } frame(x, y, 110, i === f ? OR : LINE, i === f ? 3 : 1); txt(String(i + 1), x + 6, y + 16, 12, 700, a > 0 ? '#fff' : SLATE); });
}
function s2(t) {
  const Z = 300, X = 40, Y = 70, f = A.f0, cs = Z / 48;
  cap('Feature Map 48 × 48', X, 50); rr(X - 8, Y - 8, Z + 16, Z + 16, 10, PANEL); g.imageSmoothingEnabled = false; g.drawImage(A.m1[f], X, Y, Z, Z);
  const ps = seg(t, 0, .5), n = Math.min(575, Math.floor(ps * 576)), r = (n / 24) | 0, c = n % 24;
  g.strokeStyle = OR; g.lineWidth = 3; g.strokeRect(X + c * 2 * cs, Y + r * 2 * cs, 2 * cs, 2 * cs);
  const vals = [0, 1, 2, 3].map(i => A.a1[f * 2304 + (2 * r + (i >> 1)) * 48 + 2 * c + (i & 1)]), mx = Math.max(...vals);
  cap('Max-Pooling', 380, 50, OR);
  vals.forEach((v, i) => { const x = 380 + (i & 1) * 62, y = 100 + (i >> 1) * 62, best = v === mx; g.fillStyle = best ? OR : PANEL; g.fillRect(x, y, 58, 58); txt(v.toFixed(1), x + 29, y + 36, 16, 700, best ? '#fff' : NAVY, 'center'); });
  arrow(512, 160, 552, TEAL); txt('größter', 395, 250, 13, 400, SLATE); txt('Wert bleibt', 395, 268, 13, 400, SLATE);
  const PX = 570, PS = 150; cap('Nach Pooling 24 × 24', PX, 50); rr(PX - 8, 120 - 8, PS + 16, PS + 16, 10, PANEL); g.fillStyle = '#fff'; g.fillRect(PX, 120, PS, PS); reveal(A.q1[f], PX, 120, PS, ps);
  txt('Halb so groß,', 770, 160, 18, 800, NAVY); txt('die Kanten bleiben.', 770, 186, 18, 800, NAVY); txt('Das spart Rechenzeit.', 770, 216, 14, 400, SLATE);
  cap('Alle Karten nach dem Pooling', 31, 390); const pr = seg(t, .5, 1);
  A.q1.forEach((cv, i) => { const x = 31 + i * 124, y = 404, a = lin(pr, i / 10, i / 10 + .35); g.fillStyle = '#F8FAFC'; g.fillRect(x, y, 110, 110); if (a > 0) { g.globalAlpha = a; g.imageSmoothingEnabled = false; g.drawImage(cv, x + 27, y + 27, 55, 55); g.globalAlpha = 1; } frame(x, y, 110, LINE); });
}
function s3(t) {
  cap('8 Karten aus Schicht 1', 40, 50); A.q1.forEach((cv, i) => { const x = 40 + (i % 2) * 68, y = 70 + ((i / 2) | 0) * 68; g.imageSmoothingEnabled = false; g.drawImage(cv, x, y, 60, 60); frame(x, y, 60, LINE); });
  arrow(180, 200, 232, TEAL); txt('16 Filter', 206, 186, 12, 700, TEAL, 'center');
  cap('16 Karten aus Schicht 2 (nach Pooling, 12 × 12)', 245, 50);
  tiles(A.q2, 8, 245, 70, 86, 10, 0, .7, t);
  cap('Wie viel sieht eine Zelle vom Bild?', 245, 290, OR);
  const p = A.patch, cx = p.x + 4, cy = p.y + 4;
  [[3, 'Schicht 1', '3 × 3 Pixel'], [8, 'Schicht 2', '8 × 8 Pixel'], [18, 'Schicht 3', '18 × 18 Pixel']].forEach(([rf, nm, d], i) => {
    const x = 245 + i * 250, y = 306, a = seg(t, .55 + i * .12, .7 + i * .12); g.globalAlpha = Math.max(.15, a);
    g.imageSmoothingEnabled = false; g.drawImage(A.pix, x, y, 150, 150); g.strokeStyle = OR; g.lineWidth = 3;
    const s = 150 / S, rx = Math.min(S - rf, Math.max(0, cx - rf / 2)); g.strokeRect(x + rx * s, y + Math.min(S - rf, Math.max(0, cy - rf / 2)) * s, rf * s, rf * s);
    txt(nm, x + 162, y + 70, 15, 800, NAVY); txt(d, x + 162, y + 92, 13, 400, SLATE); g.globalAlpha = 1;
  });
}
function contribInfo() { const c = A.contrib[A.pred], mx = Math.max(1e-6, ...c.map(o => Math.abs(o.contrib))); return { c, mx }; }
function s4(t) {
  const { c, mx } = contribInfo();
  cap('Bild', 30, 50); g.imageSmoothingEnabled = true; g.drawImage(A.orig, 30, 62, 120, 120); frame(30, 62, 120, LINE);
  txt('32 Karten', 30, 215, 15, 800); txt('Jede zeigt, wo ein', 30, 236, 12, 400, SLATE); txt('Teilmuster liegt.', 30, 252, 12, 400, SLATE);
  cap('Schicht 3 · Objektteile (12 × 12)', 175, 50);
  tiles(A.m3, 8, 175, 62, 92, 10, 0, .65, t);
  const a = seg(t, .7, .95), order = c.map((o, i) => i).sort((p, q) => c[q].contrib - c[p].contrib);
  if (a > 0) {
    g.globalAlpha = a;
    c.forEach((o, i) => { const x = 175 + (i % 8) * 102, y = 62 + ((i / 8) | 0) * 102; if (o.contrib > .15 * mx) frame(x, y, 92, GREEN, 5); else if (o.contrib < -.15 * mx) frame(x, y, 92, OR, 5); });
    order.slice(0, 3).forEach((i, r) => { const x = 175 + (i % 8) * 102, y = 62 + ((i / 8) | 0) * 102; g.fillStyle = GREEN; g.beginPath(); g.arc(x + 80, y + 12, 10, 0, 7); g.fill(); txt(String(r + 1), x + 80, y + 17, 13, 800, '#fff', 'center'); });
    g.globalAlpha = 1;
  }
  const ly = 490; g.fillStyle = GREEN; g.fillRect(175, ly - 12, 22, 14); txt(`spricht für ${cname(A.pred)}`, 204, ly, 13, 700, NAVY);
  g.fillStyle = OR; g.fillRect(400, ly - 12, 22, 14); txt('spricht dagegen', 429, ly, 13, 700, NAVY); txt('(Ziffern: die 3 stärksten Beweise)', 590, ly, 12, 400, SLATE);
}
function s5(t) {
  const { c, mx } = contribInfo(), top = c.map((o, i) => i).sort((p, q) => c[q].contrib - c[p].contrib).slice(0, 6);
  rr(30, 40, 520, 470, 12, PANEL); cap(`Die stärksten Beweise für ${cname(A.pred)}`, 50, 68);
  top.forEach((i, r) => {
    const y = 88 + r * 68, a = lin(t, r * .06, r * .06 + .2); g.globalAlpha = a;
    g.imageSmoothingEnabled = false; g.drawImage(A.m3[i], 50, y, 56, 56); frame(50, y, 56, LINE);
    txt(`Karte ${i + 1}`, 120, y + 22, 14, 800); txt(`Durchschnitt ${c[i].gap.toFixed(2)} × Gewicht ${c[i].w.toFixed(2)}`, 120, y + 42, 12, 400, SLATE);
    const bw = 150 * Math.max(0, c[i].contrib) / mx * seg(t, .25, .55); g.fillStyle = GREEN; g.fillRect(380, y + 12, Math.max(2, bw), 24); txt('+' + c[i].contrib.toFixed(2), 380 + Math.max(2, bw) + 8, y + 30, 13, 800, GREEN); g.globalAlpha = 1;
  });
  cap('Punktzahl → Wahrscheinlichkeit', 590, 68);
  CLS.forEach((cl, k) => {
    const y = 100 + k * 86, on = k === A.pred, v = A.probs[k] * seg(t, .55, .95), a = seg(t, .45, .6);
    g.globalAlpha = a; txt(NAME[cl], 590, y + 14, 20, 800, on ? NAVY : SLATE); txt(`Punktzahl ${A.z[k].toFixed(1)}`, 590 + 400, y + 14, 12, 400, SLATE, 'right');
    rr(590, y + 26, 400, 28, 8, PANEL); if (v > .002) rr(590, y + 26, Math.max(10, 400 * v), 28, 8, on ? OR : '#9AA9BC'); txt(pct(v), 590 + 400 * Math.max(.02, v) + (v > .85 ? -8 : 10), y + 46, 15, 800, v > .85 ? '#fff' : NAVY, v > .85 ? 'right' : 'left'); g.globalAlpha = 1;
  });
  if (t > .9) { const w = 270, x = 590 + (400 - w) / 2, a = seg(t, .9, 1); g.globalAlpha = a; rr(x, 380, w, 52, 26, '#fff', OR, 3); txt(`${cname(A.pred)} · ${pct(A.probs[A.pred])}`, x + w / 2, 414, 24, 800, NAVY, 'center'); g.globalAlpha = 1; }
  txt('Softmax: macht aus den Punkten Anteile, die zusammen 100 % ergeben.', 590, 470, 12, 400, SLATE);
}
let heatClass = 0;
function s6(t) {
  const X = 40, Y = 50, Z = 440, k = heatClass, info = A.camInfo, on = k === A.pred;
  rr(X - 8, Y - 8, Z + 16, Z + 16, 12, PANEL); g.imageSmoothingEnabled = true; g.drawImage(A.orig, X, Y, Z, Z);
  g.globalAlpha = seg(t, 0, .35); g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high'; g.drawImage(A.heat[k], X, Y, Z, Z); g.globalAlpha = 1;
  if (on && info.box) {
    const b = info.box, q = Z / 12, a = seg(t, .35, .6), x0 = X + b.x0 * q, y0 = Y + b.y0 * q, w = (b.x1 - b.x0) * q, h = (b.y1 - b.y0) * q;
    g.strokeStyle = OR; g.lineWidth = 4; g.setLineDash([w * a * 2 + h * a * 2, 9999]); g.strokeRect(x0, y0, w, h); g.setLineDash([]);
    if (a > .95) { const lbl = `${cname(k)} · ${pct(A.probs[k])}`; g.font = `800 15px ${FONT}`; const lw = g.measureText(lbl).width + 26; rr(x0, Math.max(Y + 2, y0 - 34), lw, 28, 14, '#fff', OR, 2.5); txt(lbl, x0 + 13, Math.max(Y + 2, y0 - 34) + 20, 15, 800); }
    info.hot.forEach((h2, i) => { const a2 = seg(t, .6 + i * .12, .72 + i * .12), px = X + (h2.x + .5) * q, py = Y + (h2.y + .5) * q; if (a2 > 0) { g.globalAlpha = a2; g.fillStyle = OR; g.beginPath(); g.arc(px, py, 15 * a2 + 2, 0, 7); g.fill(); g.strokeStyle = '#fff'; g.lineWidth = 3; g.stroke(); txt(String(i + 1), px, py + 6, 16, 800, '#fff', 'center'); g.globalAlpha = 1; } });
  }
  const RX = 520; cap(on ? 'Beweis: Stelle abdecken' : `Heatmap für „${cname(k)}“`, RX, 58, OR);
  if (!on) { txt(`${cname(k)} bekommt nur ${pct(A.probs[k])}.`, RX, 96, 18, 800); txt('Die orangen Stellen zeigen, was am ehesten', RX, 126, 14, 400, SLATE); txt(`für ${cname(k)} spricht – das ist wenig.`, RX, 146, 14, 400, SLATE); return; }
  txt(`Wie wichtig ist jede Markierung für ${cname(A.pred)}?`, RX, 92, 15, 800);
  if (!A.occ.length) { txt('Keine klar abgegrenzte Stelle gefunden.', RX, 130, 14, 400, SLATE); return; }
  A.occ.forEach((o, i) => {
    const x = RX + i * 160, y = 112, a = seg(t, .7 + i * .1, .85 + i * .1), drop = A.probs[A.pred] - o.after; g.globalAlpha = a;
    g.imageSmoothingEnabled = false; g.drawImage(o.cv, x, y, 146, 146); frame(x, y, 146, LINE);
    g.fillStyle = OR; g.beginPath(); g.arc(x + 16, y + 16, 12, 0, 7); g.fill(); txt(String(i + 1), x + 16, y + 21, 14, 800, '#fff', 'center');
    txt(`${cname(A.pred)}: ${pct(o.after)}`, x, y + 172, 16, 800, drop > .1 ? OR : NAVY); txt(`statt ${pct(A.probs[A.pred])}`, x, y + 192, 13, 400, SLATE);
    txt(drop > .1 ? `−${Math.round(drop * 100)} Punkte` : 'kaum Änderung', x, y + 212, 13, 700, drop > .1 ? OR : SLATE); g.globalAlpha = 1;
  });
  txt('Die Stelle wurde mit der Hintergrundfarbe übermalt.', RX, 400, 13, 400, SLATE); txt('Sinkt die Sicherheit stark, war die Stelle wichtig für die Erkennung.', RX, 420, 13, 400, SLATE);
}
const STEPS = [
  { n: 'Pixel', d: 7000, f: s0 }, { n: 'Faltung', d: 8000, f: s1 }, { n: 'Pooling', d: 7000, f: s2 }, { n: 'Formen', d: 7000, f: s3 },
  { n: 'Objektteile', d: 7000, f: s4 }, { n: 'Entscheidung', d: 7500, f: s5 }, { n: 'Heatmap', d: 8000, f: s6 }
];

/* ====================== Ablauf, Texte, Bedienung ====================== */
let cur = 0, t = 0, playing = true, hold = 0, lastTs = 0;
const TYP = {
  cat: 'spitze Ohren, senkrechte Pupillen, Schnurrhaare, eine kleine rosa Nase',
  dog: 'hängende Ohren, eine große dunkle Nase, eine helle Schnauze',
  bird: 'ein Schnabel, Flügel, Federn und dünne Beine'
};
function explainHTML(s) {
  const c = CLS[A.pred], p = A.probs[A.pred], nm = NAME[c], ci = contribInfo();
  const pro = ci.c.filter(o => o.contrib > .15 * ci.mx).length, con = ci.c.filter(o => o.contrib < -.15 * ci.mx).length;
  const unsure = p < .6 ? `<div class="why">Das Netz ist hier <b>unsicher</b> (nur ${pct(p)}). Das Bild ist anders als die Trainingsbilder.</div>` : '';
  switch (s) {
    case 0: return `<h4>1 · Das Bild wird zu Zahlen</h4><p>Das Netz bekommt das Bild auf <b>48 × 48 Pixel</b> verkleinert. Für den Computer ist jedes Pixel nur eine <b>Zahl</b> von 0 (schwarz) bis 255 (weiß). Bei Farbbildern sind es drei Zahlen: Rot, Grün, Blau. Rechts siehst du einen 8 × 8 Ausschnitt mit den echten Werten.</p>`;
    case 1: return `<h4>2 · Faltung: Filter suchen Muster</h4><p>Ein Filter ist ein kleines <b>3 × 3 Fenster mit Zahlen</b>. Es wird über das ganze Bild geschoben. Bei jedem Schritt wird gerechnet: Fenster × Filter. Passt das Muster, ist der Wert <b>hoch</b> (dunkelblau). So entsteht eine <b>Feature Map</b>, die zeigt, <i>wo</i> das Muster liegt.</p><p>Schicht 1 hat 8 verschiedene Filter. Sie haben beim Training gelernt, Kanten und Farbübergänge zu finden.</p>`;
    case 2: return `<h4>3 · Pooling: Nur das Wichtigste bleibt</h4><p>Aus jedem 2 × 2 Feld bleibt nur der <b>größte Wert</b>. Die Karte wird <b>halb so groß</b> (48 → 24), die Kanten bleiben erhalten. Das macht die Rechnung schneller. Kleine Verschiebungen im Bild stören dann auch nicht mehr.</p>`;
    case 3: return `<h4>4 · Schicht 2: Aus Kanten werden Formen</h4><p>Jeder der 16 Filter schaut auf <b>alle 8 Karten gleichzeitig</b> und kombiniert die Kanten zu Ecken, Kurven und Formen. Nach erneutem Pooling sind die Karten nur noch 12 × 12 groß. Dafür „sieht“ jede Zelle jetzt ein <b>größeres Stück</b> des Bildes (unten: das Sichtfeld).</p>`;
    case 4: return `<h4>5 · Schicht 3: Teile des Objekts</h4><p>Die 32 Filter der dritten Schicht melden, wo bestimmte <b>Teilmuster</b> liegen. Bei diesem Bild sprechen <b>${pro} Karten für ${nm}</b> (grün)${con ? ` und ${con} dagegen (orange)` : ''}. Welche das sind, hat das Netz im Training gelernt.</p>`;
    case 5: return `<h4>6 · Die Entscheidung</h4><p>Von jeder Karte wird der <b>Durchschnitt</b> gebildet. Den multipliziert das Netz mit einem gelernten <b>Gewicht</b> pro Klasse (Plus = spricht dafür, Minus = spricht dagegen). Die Summe ist die Punktzahl. Softmax macht daraus Wahrscheinlichkeiten.</p><div class="why"><b>Ergebnis: ${nm} mit ${pct(p)}.</b></div>${unsure}`;
    default: {
      const info = A.camInfo, hot = info.hot, lines = hot.map((h, i) => { const o = A.occ[i], d = Math.round((A.probs[A.pred] - o.after) * 100); return `<li><b>Stelle ${i + 1}</b> (${region(h.x, h.y)}): ohne sie ${d > 10 ? `sinkt ${nm} von ${pct(A.probs[A.pred])} auf ${pct(o.after)}` : 'ändert sich fast nichts'}.</li>`; }).join('');
      return `<h4>7 · Woran hat das Netz ${nm === 'Katze' ? 'die Katze' : nm === 'Hund' ? 'den Hund' : 'den Vogel'} erkannt?</h4>
      <p>Die <b>orange Heatmap</b> zeigt, welche Stellen in Schicht 3 am stärksten für „${NAME[CLS[heatClass]]}“ gesprochen haben. Der Rahmen umschließt die wichtigste Fläche, die Ziffern markieren die stärksten Punkte.</p>
      ${hot.length ? `<ol>${lines}</ol>` : ''}
      <div class="why"><b>Warum ${nm}?</b> Das Netz kennt keine Wörter wie „Ohr“. Es hat gelernt, dass Muster wie ${TYP[c]} bei ${nm === 'Katze' ? 'Katzen' : nm === 'Hund' ? 'Hunden' : 'Vögeln'} oft vorkommen. Genau dort leuchtet die Heatmap.</div>${unsure}
      <div class="classbtns">Heatmap anzeigen für: ${CLS.map((cl, k) => `<button class="chip ${k === heatClass ? 'on' : ''}" data-heat="${k}">${NAME[cl]} ${pct(A.probs[k])}</button>`).join('')}</div>`;
    }
  }
}
function renderExplain() {
  const el = $('#explain');
  if (!A) { el.innerHTML = '<h4>So geht’s</h4><p>Wähle ein Testbild. Das Programm zeigt dann Schritt für Schritt, wie das Netz rechnet und woran es erkennt, was auf dem Bild ist.</p>'; return; }
  el.innerHTML = (state.net.epochs ? '' : '<div class="notice">Das Netz ist noch nicht trainiert. Das Ergebnis ist Zufall. Trainiere es zuerst im Reiter „Training“ oder lade das vortrainierte Modell.</div>') + explainHTML(cur);
  el.querySelectorAll('[data-heat]').forEach(b => b.onclick = () => { heatClass = +b.dataset.heat; t = Math.max(t, .45); hold = 0; renderExplain(); });
}
function buildStepper() {
  const st = $('#stepper'); st.innerHTML = STEPS.map((s, i) => `<button data-s="${i}"><i>${i + 1}</i>${s.n}</button>`).join('');
  st.querySelectorAll('button').forEach(b => b.onclick = () => goto(+b.dataset.s));
}
function updateStepper() { document.querySelectorAll('#stepper button').forEach((b, i) => { b.classList.toggle('on', i === cur); b.classList.toggle('done', i < cur); }); }
function updatePlayBtn() { $('#bPlay').textContent = playing ? '❚❚ Pause' : '▶ Abspielen'; }
function goto(i) { if (!A) return; cur = Math.max(0, Math.min(STEPS.length - 1, i)); t = 0; hold = 0; updateStepper(); renderExplain(); }
$('#bPrev').onclick = () => goto(cur - 1);
$('#bNext').onclick = () => goto(cur + 1);
$('#bRestart').onclick = () => goto(cur);
$('#bPlay').onclick = () => { playing = !playing; updatePlayBtn(); };
document.addEventListener('keydown', e => {
  if (!document.querySelector('#tab-erkennung.on') || /INPUT|SELECT|TEXTAREA/.test(e.target.tagName)) return;
  if (e.key === 'ArrowRight') goto(cur + 1); else if (e.key === 'ArrowLeft') goto(cur - 1);
  else if (e.key === ' ') { e.preventDefault(); playing = !playing; updatePlayBtn(); }
});
function loop(ts) {
  const dt = Math.min(60, ts - lastTs); lastTs = ts;
  if (A) {
    const s = STEPS[cur]; if (t < 1) t = Math.min(1, t + dt / s.d); else if (playing && cur < STEPS.length - 1) { hold += dt; if (hold > 2200) goto(cur + 1); }
    g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, 1040, 540); g.fillStyle = '#fff'; g.fillRect(0, 0, 1040, 540);
    try { s.f(t); } catch (e) { console.error(e); }
  }
  requestAnimationFrame(loop);
}

/* ====================== Testbilder, Upload ====================== */
const gal = { cls: 'all', uploads: [], sel: null };
function renderGallery() {
  $('#galChips').innerHTML = [['all', 'Alle'], ...CLS.map(c => [c, NAME[c]])].map(([k, n]) => `<button class="chip ${gal.cls === k ? 'on' : ''}" data-c="${k}">${n}</button>`).join('');
  document.querySelectorAll('#galChips .chip').forEach(b => b.onclick = () => { gal.cls = b.dataset.c; gal.items = null; renderGallery(); });
  if (!gal.items) gal.items = state.data.test.filter(i => gal.cls === 'all' || i.cls === gal.cls).sort(() => Math.random() - .5).slice(0, 12).map(i => i.url);
  const list = [...gal.uploads, ...gal.items].slice(0, 15);
  $('#gal').innerHTML = list.map(u => `<img src="${u}" data-u="${u}" class="${u === gal.sel ? 'sel' : ''}">`).join('');
  document.querySelectorAll('#gal img').forEach(im => im.onclick = () => pick(im.dataset.u));
}
function pick(u) { gal.sel = u; document.querySelectorAll('#gal img').forEach(i => i.classList.toggle('sel', i.dataset.u === u)); analyze(u); }
function addFiles(files) {
  const f = [...files].filter(x => x.type.startsWith('image/')); if (!f.length) return;
  f.reverse().forEach(x => gal.uploads.unshift(URL.createObjectURL(x))); renderGallery(); pick(gal.uploads[0]);
}
const drop = $('#drop');
drop.onclick = () => $('#file').click();
$('#file').onchange = e => addFiles(e.target.files);
['dragenter', 'dragover'].forEach(ev => document.addEventListener(ev, e => { e.preventDefault(); if (document.querySelector('#tab-erkennung.on')) drop.classList.add('over'); }));
['dragleave', 'drop'].forEach(ev => document.addEventListener(ev, e => { e.preventDefault(); if (ev === 'dragleave' && e.relatedTarget) return; drop.classList.remove('over'); }));
document.addEventListener('drop', e => { if (e.dataTransfer && e.dataTransfer.files.length) { showTab('erkennung'); addFiles(e.dataTransfer.files); } });
document.addEventListener('paste', e => { const fs = [...(e.clipboardData?.files || [])]; if (fs.length) { showTab('erkennung'); addFiles(fs); } });
$('#btnRandom').onclick = () => { const l = state.data.test; pick(l[Math.floor(Math.random() * l.length)].url); };

/* ====================== Start ====================== */
(async function init() {
  buildStepper(); renderExplain(); requestAnimationFrame(loop);
  state.net = new CNN.Net({ seed: 7 });
  try { state.data = await loadDataset(); }
  catch (e) {
    const b = $('#loadError'); b.style.display = 'block';
    b.innerHTML = 'Die Bilder konnten nicht geladen werden. Starte die Seite über den kleinen Server: <code>python3 server.py</code> (Windows: Doppelklick auf <code>start.bat</code>, Mac: <code>start.command</code>) und öffne dann <code>http://localhost:8000</code>. Falls noch kein Ordner <code>dataset</code> existiert: <code>python gen_dataset.py</code>.';
    $('#modelStatus').textContent = 'Keine Daten'; return;
  }
  renderData(); renderGallery();
  let loaded = false;
  try { const s = localStorage.getItem('cnn-labor-model'); if (s) { adoptModel(JSON.parse(s), 'gespeichert'); loaded = true; } } catch (e) { }
  if (!loaded) { try { const r = await fetch('model.json', { cache: 'no-store' }); if (r.ok) { adoptModel(await r.json(), 'vortrainiert'); loaded = true; } } catch (e) { } }
  if (!loaded) { setModelStatus(); drawCharts(); }
  const h = location.hash.slice(1); if (['daten', 'training', 'erkennung'].includes(h)) showTab(h);
  window.__ready = true;
})();
