/* Explore tab: reader, word search, word anatomy, next-glyph predictor, fingerprint-your-text.
   Data: data/text.json (our machine transcription), data/bank.json (langbank v1.1 fingerprints); fp.js does the statistics.
   Loaded on first visit to the tab. */
(function () {
  const $ = s => document.querySelector(s), esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const fmt = (n, d = 0) => Number(n).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
  const SEC = ["herbal", "astronomical", "cosmological", "zodiac", "biological", "pharmaceutical", "stars/recipes", "text only"];
  const SECL = { herbal: "Herbal", astronomical: "Astronomical", cosmological: "Cosmological", zodiac: "Zodiac", biological: "Bathing (biological)", pharmaceutical: "Pharmaceutical", "stars/recipes": "Starred paragraphs", "text only": "Text only" };
  // word slots (scripts/core_syllable.py dec): longest listed prefix, then longest listed suffix, never the whole word
  const PRE = ["qo", "q", "o", "ch", "sh", "d", "y", "s", "l"], SUF = ["aiiin", "aiin", "ain", "eedy", "edy", "dy", "eey", "ey", "y", "ol", "al", "or", "ar", "am", "an", "in", "s", "r", "l", "m", "o"];
  function dec(w) { const p = PRE.find(x => w.startsWith(x) && w.length > x.length) || ""; const r = w.slice(p.length); const s = SUF.find(x => r.endsWith(x) && r.length > x.length) || ""; return [p, r.slice(0, r.length - s.length), s]; }
  let T, TOK, TYPES, SECN, LANGN, POSN, ready = null, B = null;
  function load() {
    if (ready) return ready;
    ready = fetch("data/text.json").then(r => r.json()).then(t => {
      T = t; TOK = []; TYPES = new Map(); SECN = {}; LANGN = {}; POSN = { first: 0, last: 0, all: 0 };
      T.forEach((p, fi) => p.lines.forEach((l, li) => {
        const ws = l[1].split(/\s+/).filter(Boolean);
        ws.forEach((w, k) => {
          const whole = /^\d+$/.test(l[0]); TOK.push({ w, fi, li, k, n: ws.length, whole }); TYPES.set(w, (TYPES.get(w) || 0) + 1);
          SECN[p.sec] = (SECN[p.sec] || 0) + 1; LANGN[p.lang] = (LANGN[p.lang] || 0) + 1;
          if (whole) { POSN.all++; if (k === 0) POSN.first++; if (k === ws.length - 1) POSN.last++; }
        });
      }));
      initReader(); initSearch(); initAnatomy(); initNext(); initFP();
      $("#exStats").textContent = `${fmt(T.length)} folios · ${fmt(T.reduce((a, p) => a + p.lines.length, 0))} lines · ${fmt(TOK.length)} words · ${fmt(TYPES.size)} distinct words`;
    });
    return ready;
  }
  // ---------- reader
  let cur = 0;
  function initReader() {
    const s = $("#rdSel"); SEC.forEach(sec => { const g = document.createElement("optgroup"); g.label = SECL[sec];
      T.forEach((p, i) => { if (p.sec === sec) g.appendChild(new Option("f" + p.f, i)); }); if (g.children.length) s.appendChild(g); });
    s.onchange = () => show(+s.value); $("#rdPrev").onclick = () => show(Math.max(0, cur - 1)); $("#rdNext").onclick = () => show(Math.min(T.length - 1, cur + 1));
    $("#rdText").addEventListener("click", e => { const w = e.target.closest("[data-w]"); if (w) { search(w.dataset.w, true); $("#exSearch").scrollIntoView({ behavior: "smooth" }); } });
    show(T.findIndex(p => p.f === "3r"), null, true);
  }
  function show(i, hl, quiet) {
    cur = i; const p = T[i]; $("#rdSel").value = i; if (!quiet) history.replaceState(null, "", "#explore/f" + p.f);
    $("#rdImg").src = `scans/${p.scan}.jpg`; $("#rdImg").alt = `Scan of folio ${p.f}`;
    $("#rdMeta").innerHTML = `<b>f${esc(p.f)}</b> · ${esc(SECL[p.sec] || p.sec)} · Currier ${esc(p.lang || "?")} · hand ${esc(p.hand || "?")} · quire ${esc(p.quire || "?")}` +
      (p.lines.some(l => l[2]) ? ` · <span title="The recogniser never trained on this folio">held-out folio</span>` : "");
    $("#rdText").innerHTML = p.lines.length ? p.lines.map(l => `<div class="ln"><span class="lno">${esc(l[0])}</span>${l[1].split(/\s+/).map(w => `<span class="w${hl && hl.test(w) ? " hit" : ""}" data-w="${esc(w)}">${esc(w)}</span>`).join(" ")}</div>`).join("")
      : `<p class="muted">No machine reading for this folio (labels or damaged text only).</p>`;
  }
  // ---------- search
  function pat(q) {
    q = q.trim().toLowerCase(); if (!q) return null;
    if (/[\^$.*+?()[\]|]/.test(q)) { try { return new RegExp(q.startsWith("^") || q.endsWith("$") ? q : "^" + q.replace(/\*/g, ".*").replace(/\?/g, ".") + "$"); } catch (e) { return null; } }
    return new RegExp("^" + q.replace(/[^a-z]/g, "") + "$");
  }
  function initSearch() {
    $("#sq").addEventListener("input", () => search($("#sq").value));
    document.querySelectorAll("[data-sq]").forEach(b => b.onclick = () => search(b.dataset.sq, true));
    $("#sOut").addEventListener("click", e => { const a = e.target.closest("[data-fi]"); if (a && document.body.classList.contains("emb")) { e.preventDefault(); e.stopPropagation(); parent.postMessage({ voyNav: "#explore/f" + T[+a.dataset.fi].f }, "*"); return; } if (a) { e.preventDefault(); show(+a.dataset.fi, pat($("#sq").value)); $("#exReader").scrollIntoView({ behavior: "smooth" }); } });
  }
  function search(q, set) {
    if (set) $("#sq").value = q; const re = pat(q), out = $("#sOut");
    if (!re) { out.innerHTML = `<p class="muted">Type a word in EVA (daiin), or a pattern: qo* starts with qo, *dy ends with dy, ch?y one glyph between.</p>`; return; }
    const hits = TOK.filter(t => re.test(t.w)); if (!hits.length) { out.innerHTML = `<p>No matches.</p>`; return; }
    const ty = new Map(), sec = {}, lang = {}, fol = new Set(); let first = 0, last = 0, nw = 0;
    hits.forEach(h => { ty.set(h.w, (ty.get(h.w) || 0) + 1); const p = T[h.fi]; sec[p.sec] = (sec[p.sec] || 0) + 1; lang[p.lang] = (lang[p.lang] || 0) + 1; fol.add(h.fi); if (h.whole) { nw++; if (h.k === 0) first++; if (h.k === h.n - 1) last++; } });
    const tys = [...ty].sort((a, b) => b[1] - a[1]);
    const rate = (n, d) => d ? n / d * 1000 : 0, mx = Math.max(...SEC.map(s => rate(sec[s] || 0, SECN[s] || 0)));
    const bars = SEC.filter(s => SECN[s]).map(s => { const r = rate(sec[s] || 0, SECN[s]); return `<div class="hb"><span>${SECL[s]}</span><i style="width:${mx ? r / mx * 100 : 0}%"></i><b>${fmt(r, 1)}</b></div>`; }).join("");
    const pc = (a, b) => fmt(100 * a / b, 0) + "%";
    out.innerHTML = `<p><b>${fmt(hits.length)}</b> occurrences of ${fmt(tys.length)} word${tys.length > 1 ? "s" : ""} on ${fol.size} folios.` +
      (tys.length > 1 ? ` Most common: ${tys.slice(0, 8).map(([w, n]) => `<a href="#" class="sw" data-sw="${esc(w)}">${esc(w)}</a> ${n}`).join(", ")}.` : "") + `</p>` +
      `<div class="two"><div><h4>Per 1,000 words, by section</h4>${bars}</div><div><h4>Where in the line</h4>` +
      `<p class="kvp">Starts a line: <b>${nw ? pc(first, nw) : "–"}</b> <span class="muted">(all words ${pc(POSN.first, POSN.all)})</span><br>Ends a line: <b>${nw ? pc(last, nw) : "–"}</b> <span class="muted">(all words ${pc(POSN.last, POSN.all)})</span><br><span class="muted">Whole lines only (${fmt(nw)} of the hits).</span></p>` +
      `<h4>Currier language</h4><p class="kvp">A: <b>${fmt(rate(lang.A || 0, LANGN.A), 1)}</b> per 1,000 words · B: <b>${fmt(rate(lang.B || 0, LANGN.B), 1)}</b></p></div></div>` +
      `<h4>In context${hits.length > 80 ? " (first 80)" : ""}</h4><div class="kwic">${hits.slice(0, 80).map(h => {
        const p = T[h.fi], l = p.lines[h.li], ws = l[1].split(/\s+/);
        return `<div><a href="#" data-fi="${h.fi}">f${esc(p.f)}.${esc(l[0])}</a> ${esc(ws.slice(Math.max(0, h.k - 4), h.k).join(" "))} <mark>${esc(ws[h.k])}</mark> ${esc(ws.slice(h.k + 1, h.k + 5).join(" "))}</div>`;
      }).join("")}</div>`;
    out.querySelectorAll("[data-sw]").forEach(a => a.onclick = e => { e.preventDefault(); search(a.dataset.sw, true); });
  }
  // ---------- anatomy
  function ed1(w) { // existing words one edit away
    const al = "acdefghiklmnopqrstxy", out = new Map();
    const add = v => { if (v !== w && TYPES.has(v)) out.set(v, TYPES.get(v)); };
    for (let i = 0; i <= w.length; i++) { if (i < w.length) add(w.slice(0, i) + w.slice(i + 1)); for (const a of al) { add(w.slice(0, i) + a + w.slice(i)); if (i < w.length) add(w.slice(0, i) + a + w.slice(i + 1)); } }
    return [...out].sort((a, b) => b[1] - a[1]);
  }
  function initAnatomy() { $("#aw").addEventListener("input", anatomy); document.querySelectorAll("[data-aw]").forEach(b => b.onclick = () => { $("#aw").value = b.dataset.aw; anatomy(); }); $("#aw").value = "qokeedy"; anatomy(); }
  function anatomy() {
    const w = $("#aw").value.trim().toLowerCase().replace(/[^a-z]/g, ""), out = $("#aOut"); if (!w) { out.innerHTML = ""; return; }
    const [p, c, s] = dec(w), n = TYPES.get(w) || 0, nb = ed1(w);
    const same = (f, v) => [...TYPES].filter(([x]) => x !== w && f(dec(x)) === v).sort((a, b) => b[1] - a[1]);
    const coreSib = same(d => d[1], c), stemSib = same(d => d[0] + "|" + d[1], p + "|" + c);
    const list = a => a.slice(0, 12).map(([x, k]) => `<a href="#" data-aw2="${esc(x)}">${esc(x)}</a> <span class="muted">${k}</span>`).join(", ") || "<span class='muted'>none</span>";
    out.innerHTML = `<div class="slots"><span class="sl s-p"><small>start</small>${esc(p) || "–"}</span><span class="sl s-c"><small>middle</small>${esc(c) || "–"}</span><span class="sl s-s"><small>ending</small>${esc(s) || "–"}</span></div>` +
      `<p><b>${esc(w)}</b> occurs <b>${fmt(n)}</b> time${n === 1 ? "" : "s"}${n ? ` (${fmt(n / TOK.length * 1000, 2)} per 1,000 words)` : " in our transcription"}.</p>` +
      `<p><b>${nb.length}</b> other words in the text are one glyph away: ${list(nb)}</p>` +
      `<p>Same start and middle, other endings: ${list(stemSib)}</p><p>Same middle, any start or ending: ${list(coreSib)}</p>`;
    out.querySelectorAll("[data-aw2]").forEach(a => a.onclick = e => { e.preventDefault(); $("#aw").value = a.dataset.aw2; anatomy(); });
  }
  // ---------- next glyph
  let C1, C2, H2text;
  function initNext() {
    C1 = new Map(); C2 = new Map(); const c0 = new Map();
    T.forEach(p => p.lines.forEach(l => { const s = " " + l[1] + " "; for (let i = 1; i < s.length; i++) {
      const a = s[i - 1], b = s[i], ab = (i > 1 ? s[i - 2] : " ") + a;
      if (!C1.has(a)) C1.set(a, new Map()); C1.get(a).set(b, (C1.get(a).get(b) || 0) + 1);
      if (!C2.has(ab)) C2.set(ab, new Map()); C2.get(ab).set(b, (C2.get(ab).get(b) || 0) + 1); c0.set(a, (c0.get(a) || 0) + 1); } }));
    let n = 0, h = 0; for (const [a, m] of C1) { const t = [...m.values()].reduce((x, y) => x + y, 0); n += t; h += t * VF.H(m); } H2text = h / n;
    $("#ng").addEventListener("input", next); document.querySelectorAll("[name=ngo]").forEach(r => r.onchange = next);
    $("#ngOut").addEventListener("click", e => { const b = e.target.closest("[data-g]"); if (b) { $("#ng").value += b.dataset.g; next(); } });
    $("#ngClr").onclick = () => { $("#ng").value = ""; next(); }; $("#ng").value = "qok"; next();
  }
  function next() {
    const v = $("#ng").value.toLowerCase().replace(/[^a-z ]/g, ""), o = +document.querySelector("[name=ngo]:checked").value;
    const s = " " + v, key = o === 1 ? s.slice(-1) : s.slice(-2), m = (o === 1 ? C1 : C2).get(key), out = $("#ngOut");
    if (!m) { out.innerHTML = `<p class="muted">“${esc(key)}” never occurs in the text.</p>`; return; }
    const t = [...m.values()].reduce((a, b) => a + b, 0), rows = [...m].sort((a, b) => b[1] - a[1]).slice(0, 12), h = VF.H(m);
    out.innerHTML = `<p>After “${esc(key.replace(/ /g, "␣"))}” (${fmt(t)} times): <b>${fmt(h, 2)} bits</b> of uncertainty about the next glyph. Averaged over the whole text it is ${fmt(H2text, 2)} bits; Latin is about 3.3.</p>` +
      rows.map(([g, k]) => `<button class="hb hbb" data-g="${g === " " ? " " : esc(g)}"><span>${g === " " ? "␣ (word ends)" : esc(g)}</span><i style="width:${k / rows[0][1] * 100}%"></i><b>${fmt(100 * k / t, 1)}%</b></button>`).join("");
  }
  // ---------- fingerprint
  function initFP() {
    $("#fpGo").onclick = () => runFP($("#fpIn").value);
    $("#fpFile").onchange = e => { const f = e.target.files[0]; if (f) f.text().then(t => { $("#fpIn").value = t.slice(0, 2e6); runFP(t); }); };
    $("#fpVms").onclick = () => { const t = T.map(p => p.lines.map(l => l[1]).join("\n")).join("\n"); $("#fpIn").value = t; runFP(t, "Voynich (our machine transcription)", true); };
  }
  async function bank() { if (!B) { B = await fetch("data/bank.json").then(r => r.json()); for (const t of ["full", "short"]) { const T2 = B[t]; T2.Z = T2.texts.map(x => VF.z(x.v, T2)); } } return B; }
  function runFP(text, label, isV) {
    const out = $("#fpOut"); out.innerHTML = `<p class="muted">Computing…</p>`;
    setTimeout(async () => {
      const ws = VF.words(text || ""), Bk = await bank();
      if (ws.length < 5000) { out.innerHTML = `<p>That is ${fmt(ws.length)} words. The fingerprint needs at least 5,000 (better 34,863, the length of the Voynich sample): shorter texts all look odd.</p>`; return; }
      const letters = [...ws.join("")], ind = letters.filter(c => /[ऀ-෿฀-໿က-႟ក-៿]/.test(c)).length / letters.length;
      const tier = ws.length >= 34863 ? "full" : "short", Tt = Bk[tier], N = Tt.N, v = VF.feats(ws.slice(0, N)), zv = VF.z(v, Tt);
      const nn = Tt.Z.map((zt, i) => [VF.dist(zv, zt), i]).sort((a, b) => a[0] - b[0]).slice(0, 6), vv = Tt.vms["VMS:zl"], dV = VF.dist(zv, VF.z(vv, Tt));
      if (!Tt.nnd) Tt.nnd = Tt.Z.map((a, i) => { let b = 1e9; Tt.Z.forEach((c, j) => { if (j !== i) { const d = VF.dist(a, c); if (d < b) b = d; } }); return b; }).sort((a, b) => a - b);
      const pct = 100 * Tt.nnd.filter(d => d < nn[0][0]).length / Tt.nnd.length, p95 = Tt.nnd[Math.floor(.95 * Tt.nnd.length)];
      const K = ["Word pairs also seen reversed (R2)*", "Distinct words", "Once-only words (share)", "Zipf slope", "Top word share", "Top 10 words share", "Same word twice in a row", "Letter entropy h1", "Next-letter entropy h2", "Two-letter context h3", "h2 / h1", "Mean word length", "Word length spread", "Near-identical words"];
      const f = x => Math.abs(x) >= 100 ? fmt(x) : fmt(x, 3);
      out.innerHTML = `<p><b>${esc(label || "Your text")}</b>: ${fmt(ws.length)} words, scored on the first ${fmt(N)}, against ${tier === "full" ? `the ${fmt(Tt.texts.length)} natural texts at least that long` : `the first 5,000 words of ${fmt(Tt.texts.length)} natural texts`}.` +
        (isV ? ` The Findings tab's 6.57 uses the ZL transcription; the recogniser's misreadings move the numbers a little.` : "") + (ind > .2 ? ` <b>Warning:</b> Indic or Southeast Asian script; vowel signs are tokenised differently here, so letter statistics will not match the bank.` : "") + `</p>` +
        `<div class="tiles"><div class="tile"><b>${fmt(nn[0][0], 2)}</b><span>to the nearest text in the bank (95% of real texts: within ${fmt(p95, 2)})</span></div>` +
        `<div class="tile"><b>${fmt(dV, 2)}</b><span>to the Voynich</span></div><div class="tile"><b>${fmt(pct, 1)}%</b><span>of bank texts have a nearer neighbour than yours</span></div></div>` +
        `<div class="two"><div><h4>Nearest texts</h4><table class="inv">${nn.map(([d, i]) => { const x = Tt.texts[i]; return `<tr><td>${esc(x.n)}<div class="o">${esc(x.fam)} · ${esc(x.g)} · ${esc(x.s)}</div></td><td class="d">${fmt(d, 2)}</td></tr>`; }).join("")}</table></div>` +
        `<div><h4>The 14 numbers</h4><table class="inv"><tr><th></th><th>yours</th><th>typical</th><th>Voynich</th></tr>${K.map((k, i) => `<tr${Math.abs(zv[i]) > 2 ? ' class="odd"' : ""}><td>${k}</td><td class="d">${f(v[i])}</td><td class="d">${f(Tt.med[i])}</td><td class="d">${f(vv[i])}</td></tr>`).join("")}</table>` +
        `<p class="cap">Highlighted: more than 2 robust standard deviations from the typical language. *R2 uses random shuffles, so it varies by about 1% from the published figures.</p></div></div>`;
    }, 30);
  }
  window.EXPLORE = { load, show: f => load().then(() => { const i = T.findIndex(p => p.f === f); if (i >= 0) show(i); }) };
})();
