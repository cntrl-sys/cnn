/* cnn.js – ein kleines Convolutional Neural Network, komplett von Hand geschrieben.
   Keine Bibliothek, kein Framework. Laeuft im Browser UND in Node.
   Aufbau:  Bild 48x48x3 -> Faltung(3x3)+ReLU -> Pooling -> Faltung+ReLU -> Pooling
            -> Faltung+ReLU -> Mittelwert je Feature Map -> Vollverbunden -> Softmax            */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.CNN = factory();
})(typeof self !== 'undefined' ? self : this, function () {

  const CLASSES = ['cat', 'dog', 'bird'];

  /* ---------- Zufall (reproduzierbar) ---------- */
  function rng(seed) {
    let s = seed >>> 0 || 1;
    const r = () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; };
    r.gauss = () => { let u = 0, v = 0; while (!u) u = r(); v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
    return r;
  }

  /* ---------- Faltung 3x3, Padding 1 ---------- */
  function convF(inp, ci, H, W, w, b, co, out) {
    const HW = H * W;
    for (let o = 0; o < co; o++) {
      const ob = o * HW;
      out.fill(b[o], ob, ob + HW);
      for (let c = 0; c < ci; c++) {
        const ib = c * HW, wb = (o * ci + c) * 9;
        for (let ky = 0; ky < 3; ky++) {
          const dy = ky - 1, y0 = Math.max(0, -dy), y1 = Math.min(H, H - dy);
          for (let kx = 0; kx < 3; kx++) {
            const dx = kx - 1, wv = w[wb + ky * 3 + kx], x0 = Math.max(0, -dx), x1 = Math.min(W, W - dx);
            for (let y = y0; y < y1; y++) {
              let oi = ob + y * W + x0, ii = ib + (y + dy) * W + x0 + dx;
              for (let x = x0; x < x1; x++, oi++, ii++) out[oi] += wv * inp[ii];
            }
          }
        }
      }
    }
  }
  function convB(inp, ci, H, W, w, co, dout, dw, db, din) {
    const HW = H * W;
    for (let o = 0; o < co; o++) {
      const ob = o * HW;
      let sb = 0; for (let i = 0; i < HW; i++) sb += dout[ob + i]; db[o] += sb;
      for (let c = 0; c < ci; c++) {
        const ib = c * HW, wb = (o * ci + c) * 9;
        for (let ky = 0; ky < 3; ky++) {
          const dy = ky - 1, y0 = Math.max(0, -dy), y1 = Math.min(H, H - dy);
          for (let kx = 0; kx < 3; kx++) {
            const dx = kx - 1, wv = w[wb + ky * 3 + kx], x0 = Math.max(0, -dx), x1 = Math.min(W, W - dx);
            let s = 0;
            for (let y = y0; y < y1; y++) {
              let oi = ob + y * W + x0, ii = ib + (y + dy) * W + x0 + dx;
              if (din) for (let x = x0; x < x1; x++, oi++, ii++) { const g = dout[oi]; s += g * inp[ii]; din[ii] += wv * g; }
              else for (let x = x0; x < x1; x++, oi++, ii++) s += dout[oi] * inp[ii];
            }
            dw[wb + ky * 3 + kx] += s;
          }
        }
      }
    }
  }
  function relu(a) { for (let i = 0; i < a.length; i++) if (a[i] < 0) a[i] = 0; }
  function poolF(a, C, H, W, out, idx) {
    const h = H >> 1, w = W >> 1;
    for (let c = 0; c < C; c++) for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const i0 = c * H * W + 2 * y * W + 2 * x;
      let bi = i0, bv = a[i0];
      if (a[i0 + 1] > bv) { bv = a[i0 + 1]; bi = i0 + 1; }
      if (a[i0 + W] > bv) { bv = a[i0 + W]; bi = i0 + W; }
      if (a[i0 + W + 1] > bv) { bv = a[i0 + W + 1]; bi = i0 + W + 1; }
      const o = c * h * w + y * w + x; out[o] = bv; idx[o] = bi;
    }
  }

  /* ---------- Das Netz ---------- */
  class Net {
    constructor(cfg = {}) {
      this.S = cfg.size || 48;
      this.f = cfg.f || [8, 16, 32];
      this.nc = cfg.classes || 3;
      const [f1, f2, f3] = this.f, S = this.S;
      this.dims = { s1: S, s2: S >> 1, s3: S >> 2 };
      const sz = { w1: f1 * 3 * 9, b1: f1, w2: f2 * f1 * 9, b2: f2, w3: f3 * f2 * 9, b3: f3, wd: this.nc * f3, bd: this.nc };
      this.p = {}; this.g = {}; this.m = {}; this.v = {};
      for (const k in sz) { this.p[k] = new Float32Array(sz[k]); this.g[k] = new Float32Array(sz[k]); this.m[k] = new Float32Array(sz[k]); this.v[k] = new Float32Array(sz[k]); }
      this.t = 0; this.epochs = 0;
      const r = rng(cfg.seed || 42);
      const he = (k, fanIn) => { const s = Math.sqrt(2 / fanIn); for (let i = 0; i < this.p[k].length; i++) this.p[k][i] = r.gauss() * s; };
      he('w1', 27); he('w2', f1 * 9); he('w3', f2 * 9); he('wd', f3);
      for (const k of ['b1', 'b2', 'b3', 'bd']) this.p[k].fill(0.0);
      const { s1, s2, s3 } = this.dims;
      this.c = {
        a1: new Float32Array(f1 * s1 * s1), p1: new Float32Array(f1 * s2 * s2), i1: new Int32Array(f1 * s2 * s2),
        a2: new Float32Array(f2 * s2 * s2), p2: new Float32Array(f2 * s3 * s3), i2: new Int32Array(f2 * s3 * s3),
        a3: new Float32Array(f3 * s3 * s3), gap: new Float32Array(f3), z: new Float32Array(this.nc), probs: new Float32Array(this.nc),
        dp2: new Float32Array(f2 * s3 * s3), da2: new Float32Array(f2 * s2 * s2), dp1: new Float32Array(f1 * s2 * s2), da1: new Float32Array(f1 * s1 * s1), da3: new Float32Array(f3 * s3 * s3)
      };
    }

    /* Vorwaertsrechnung. x: Float32Array(3*S*S), Werte ca. -0.5 .. 0.5 */
    forward(x) {
      const { p, c } = this, { s1, s2, s3 } = this.dims, [f1, f2, f3] = this.f;
      convF(x, 3, s1, s1, p.w1, p.b1, f1, c.a1); relu(c.a1);
      poolF(c.a1, f1, s1, s1, c.p1, c.i1);
      convF(c.p1, f1, s2, s2, p.w2, p.b2, f2, c.a2); relu(c.a2);
      poolF(c.a2, f2, s2, s2, c.p2, c.i2);
      convF(c.p2, f2, s3, s3, p.w3, p.b3, f3, c.a3); relu(c.a3);
      const n3 = s3 * s3;
      for (let k = 0; k < f3; k++) { let s = 0; for (let i = 0; i < n3; i++) s += c.a3[k * n3 + i]; c.gap[k] = s / n3; }
      let mx = -1e9;
      for (let k = 0; k < this.nc; k++) { let s = p.bd[k]; for (let j = 0; j < f3; j++) s += p.wd[k * f3 + j] * c.gap[j]; c.z[k] = s; if (s > mx) mx = s; }
      let sum = 0; for (let k = 0; k < this.nc; k++) { c.probs[k] = Math.exp(c.z[k] - mx); sum += c.probs[k]; }
      for (let k = 0; k < this.nc; k++) c.probs[k] /= sum;
      return c;
    }

    /* Ein Lernschritt fuer einen Mini-Batch. Gibt {loss, correct} zurueck. */
    trainBatch(xs, ys, lr = 0.003) {
      const { p, g, c } = this, { s1, s2, s3 } = this.dims, [f1, f2, f3] = this.f, n3 = s3 * s3;
      for (const k in g) g[k].fill(0);
      let loss = 0, correct = 0;
      for (let n = 0; n < xs.length; n++) {
        this.forward(xs[n]);
        const y = ys[n];
        loss += -Math.log(Math.max(1e-9, c.probs[y]));
        let am = 0; for (let k = 1; k < this.nc; k++) if (c.probs[k] > c.probs[am]) am = k;
        if (am === y) correct++;
        // Rueckwaerts
        const dz = new Float32Array(this.nc);
        for (let k = 0; k < this.nc; k++) dz[k] = c.probs[k] - (k === y ? 1 : 0);
        c.da3.fill(0);
        for (let k = 0; k < this.nc; k++) { g.bd[k] += dz[k]; for (let j = 0; j < f3; j++) g.wd[k * f3 + j] += dz[k] * c.gap[j]; }
        for (let j = 0; j < f3; j++) {
          let dg = 0; for (let k = 0; k < this.nc; k++) dg += dz[k] * p.wd[k * f3 + j];
          dg /= n3;
          for (let i = 0; i < n3; i++) if (c.a3[j * n3 + i] > 0) c.da3[j * n3 + i] = dg;
        }
        c.dp2.fill(0);
        convB(c.p2, f2, s3, s3, p.w3, f3, c.da3, g.w3, g.b3, c.dp2);
        c.da2.fill(0);
        for (let i = 0; i < c.dp2.length; i++) { const j = c.i2[i]; if (c.a2[j] > 0) c.da2[j] += c.dp2[i]; }
        c.dp1.fill(0);
        convB(c.p1, f1, s2, s2, p.w2, f2, c.da2, g.w2, g.b2, c.dp1);
        c.da1.fill(0);
        for (let i = 0; i < c.dp1.length; i++) { const j = c.i1[i]; if (c.a1[j] > 0) c.da1[j] += c.dp1[i]; }
        convB(xs[n], 3, s1, s1, p.w1, f1, c.da1, g.w1, g.b1, null);
      }
      // Adam-Update
      this.t++;
      const b1 = 0.9, b2 = 0.999, B = xs.length, t = this.t;
      const c1 = 1 - Math.pow(b1, t), c2 = 1 - Math.pow(b2, t);
      for (const k in p) {
        const P = p[k], G = g[k], M = this.m[k], V = this.v[k];
        for (let i = 0; i < P.length; i++) {
          const gr = G[i] / B;
          M[i] = b1 * M[i] + (1 - b1) * gr; V[i] = b2 * V[i] + (1 - b2) * gr * gr;
          P[i] -= lr * (M[i] / c1) / (Math.sqrt(V[i] / c2) + 1e-8);
        }
      }
      return { loss: loss / B, correct };
    }

    predict(x) { const c = this.forward(x); return Array.from(c.probs); }

    /* Erklaerung: Klassen-Aktivierungskarte (CAM) fuer Klasse k.
       Weil das Netz am Ende nur den Mittelwert jeder Feature Map benutzt, ist
       logit_k = bias + Summe_j  w[k,j] * mean(Map_j).  Gewichtet man die Maps
       mit w[k,j] und addiert sie, sieht man pro Stelle, wie viel sie zum Ergebnis beitraegt. */
    cam(k) {
      const { p, c } = this, n3 = this.dims.s3 ** 2, f3 = this.f[2], out = new Float32Array(n3);
      for (let j = 0; j < f3; j++) { const w = p.wd[k * f3 + j]; for (let i = 0; i < n3; i++) out[i] += w * c.a3[j * n3 + i]; }
      return out; // kann negativ sein (spricht dagegen)
    }
    /* Beitrag jeder Feature Map der letzten Schicht zum Wert der Klasse k */
    contributions(k) {
      const { p, c } = this, f3 = this.f[2], out = [];
      for (let j = 0; j < f3; j++) out.push({ ch: j, gap: c.gap[j], w: p.wd[k * f3 + j], contrib: p.wd[k * f3 + j] * c.gap[j] });
      return out;
    }

    toJSON() {
      const o = { size: this.S, f: this.f, classes: this.nc, epochs: this.epochs, params: {} };
      for (const k in this.p) o.params[k] = Array.from(this.p[k], v => Math.round(v * 1e5) / 1e5);
      return o;
    }
    static fromJSON(o) {
      const n = new Net({ size: o.size, f: o.f, classes: o.classes });
      for (const k in o.params) n.p[k].set(o.params[k]);
      n.epochs = o.epochs || 0;
      return n;
    }
  }

  /* ---------- Hilfen ---------- */
  // Datenaugmentierung: spiegeln, leicht verschieben, Helligkeit
  function augment(x, S, r) {
    const out = new Float32Array(x.length), flip = r() < 0.5;
    const dx = Math.round((r() - 0.5) * 8), dy = Math.round((r() - 0.5) * 8), br = (r() - 0.5) * 0.12;
    for (let c = 0; c < 3; c++) for (let y = 0; y < S; y++) for (let xx = 0; xx < S; xx++) {
      let sx = xx - dx, sy = y - dy;
      sx = Math.min(S - 1, Math.max(0, sx)); sy = Math.min(S - 1, Math.max(0, sy));
      if (flip) sx = S - 1 - sx;
      out[c * S * S + y * S + xx] = x[c * S * S + sy * S + sx] + br;
    }
    return out;
  }
  function shuffle(a, r) { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; }
  // Bild (RGBA Uint8, S*S*4) -> Eingabe
  function toInput(rgba, S) {
    const x = new Float32Array(3 * S * S);
    for (let i = 0; i < S * S; i++) for (let c = 0; c < 3; c++) x[c * S * S + i] = rgba[i * 4 + c] / 255 - 0.5;
    return x;
  }
  return { Net, CLASSES, rng, augment, shuffle, toInput };
});
