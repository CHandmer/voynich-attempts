/* Browser port of the langbank fingerprint (scripts/langbank/features.py, tok.py, multilang_stats.H/density).
   Exact for every statistic except R2, which shuffles with a different random generator (10 draws; expect +-0.01).
   Tokeniser: NFKD, lower case, words = runs of letters and marks, then combining marks removed. Python keeps marks of
   combining class 0 (some Indic vowel signs); JS cannot read the class, so all non-spacing marks are removed: exact for
   Latin, Greek, Cyrillic, Hebrew and Arabic script. */
(function (G) {
  const CH = 172, WK = ["R2", "types", "hapax", "zipf", "top1", "top10", "redup"], CK = ["h1", "h2", "h3", "h2_over_h1", "wlen", "wlen_sd", "density"];
  function words(text) {
    const t = text.normalize("NFKD").toLowerCase(), out = []; let cur = "";
    for (const c of t) {
      if (/\p{L}|\p{Mc}/u.test(c)) cur += c;
      else if (/\p{Mn}|\p{Me}/u.test(c)) { if (cur === "" ) {} }
      else if (cur) { out.push(cur); cur = ""; }
    }
    if (cur) out.push(cur);
    return out;
  }
  function count(it) { const m = new Map(); for (const x of it) m.set(x, (m.get(x) || 0) + 1); return m; }
  function H(m) { let n = 0; for (const v of m.values()) n += v; let h = 0; for (const v of m.values()) { const p = v / n; h -= p * Math.log2(p); } return h; }
  function rng(seed) { return function () { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
  function pairs(docs) {
    const g = new Set(); for (const d of docs) for (let i = 0; i + 1 < d.length; i++) g.add(d[i] + "\u0001" + d[i + 1]);
    let n = 0; for (const k of g) { const [a, b] = k.split("\u0001"); if (a !== b && g.has(b + "\u0001" + a)) n++; } return n / 2;
  }
  function R2(ws) {
    const docs = []; for (let i = 0; i < ws.length; i += CH) docs.push(ws.slice(i, i + CH));
    const r = rng(408), o = pairs(docs); let s = 0;
    for (let k = 0; k < 10; k++) s += pairs(docs.map(d => { const a = d.slice(); for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; }));
    s /= 10; return s ? o / s : NaN;
  }
  function density(ws, nt = 1500) {
    const c = count(ws), types = [...c.entries()].filter(e => e[1] >= 2).sort((a, b) => b[1] - a[1]).slice(0, nt).map(e => e[0]);
    const S = new Set(types), al = new Set([...types.join("")]); let hit = 0;
    for (const w0 of types) {
      const w = [...w0]; let f = false;
      if (w.length > 1) for (let i = 0; i < w.length && !f; i++) if (S.has(w.slice(0, i).join("") + w.slice(i + 1).join(""))) f = true;
      if (!f) outer: for (let i = 0; i <= w.length; i++) for (const a of al) {
        const pre = w.slice(0, i).join("");
        if (S.has(pre + a + w.slice(i).join("")) || (i < w.length && a !== w[i] && S.has(pre + a + w.slice(i + 1).join("")))) { f = true; break outer; }
      }
      hit += f;
    }
    return hit / Math.max(1, types.length);
  }
  function feats(ws) {
    const N = ws.length, cw = count(ws), f = [...cw.values()].sort((a, b) => b - a);
    let xs = [], ys = []; for (let r = 5; r <= Math.min(1000, f.length); r++) { xs.push(Math.log(r)); ys.push(Math.log(f[r - 1])); }
    const mx = xs.reduce((a, b) => a + b, 0) / xs.length, my = ys.reduce((a, b) => a + b, 0) / ys.length;
    let sxy = 0, sxx = 0; for (let i = 0; i < xs.length; i++) { sxy += (xs[i] - mx) * (ys[i] - my); sxx += (xs[i] - mx) ** 2; }
    let top10 = 0; for (let i = 0; i < Math.min(10, f.length); i++) top10 += f[i];
    let red = 0; for (let i = 0; i + 1 < N; i++) red += ws[i] === ws[i + 1];
    let hap = 0; for (const v of cw.values()) hap += v === 1;
    const s = [...ws.join(" ")], c1 = count(s), c2 = count(s.slice(1).map((x, i) => s[i] + "\u0001" + x)), c3 = count(s.slice(2).map((x, i) => s[i] + "\u0001" + s[i + 1] + "\u0001" + x));
    const h1 = H(c1), H2 = H(c2), H3 = H(c3), L = ws.map(w => [...w].length), mL = L.reduce((a, b) => a + b, 0) / N;
    const W = { R2: R2(ws), types: cw.size, hapax: hap / cw.size, zipf: sxy / sxx, top1: f[0] / N, top10: top10 / N, redup: red / (N - 1) };
    const C = { h1, h2: H2 - h1, h3: H3 - H2, h2_over_h1: (H2 - h1) / h1, wlen: mL, wlen_sd: Math.sqrt(L.reduce((a, b) => a + (b - mL) ** 2, 0) / N), density: density(ws) };
    return WK.map(k => W[k]).concat(CK.map(k => C[k]));
  }
  function z(v, T) { return v.map((x, i) => (x - T.med[i]) / T.mad[i]); }
  function dist(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2; return Math.sqrt(s); }
  function nearest(v, T, k = 5) {
    const zv = z(v, T); return T.texts.map((t, i) => [dist(zv, z(t.v, T)), i]).sort((a, b) => a[0] - b[0]).slice(0, k);
  }
  G.VF = { words, feats, z, dist, nearest, H, count, WK, CK };
})(typeof window !== "undefined" ? window : globalThis);
