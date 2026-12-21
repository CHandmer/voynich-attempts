/* Voynich Workbench: manuscript viewer (tab 1), findings, notes. Data: data/pages.json, data/findings.json. */
"use strict";
const $ = (s, r = document) => r.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const ST = { pages: [], i: 2, src: "zl", s: 1, tx: 0, ty: 0, fit: true, full: false, big: false };
const store = { get(k, d) { try { return localStorage.getItem(k) ?? d; } catch { return d; } }, set(k, v) { try { localStorage.setItem(k, v); } catch {} } };
window.VOY = ST;
/* public build (site/public/voynich, scripts/writeup/build_public_site.py) sets window.VOY_PUBLIC: no chat, audio or agent tabs; full-size scans from Yale's IIIF server */
const PUBLIC = !!window.VOY_PUBLIC, HOME = PUBLIC ? "overview" : "news";
let IIIF = null; if (PUBLIC) fetch("data/iiif.json").then(r => r.json()).then(d => { IIIF = d; if (ST.pages.length) $("#fullLink").href = fullURL(cur()); }).catch(() => {});
const fullURL = p => PUBLIC ? ((IIIF || {})[p.i] || "https://collections.library.yale.edu/catalog/2002046") : `img/full/${String(p.i).padStart(3, "0")}.jpg`;

/* ---------- tabs ---------- */
const CAT_LAST = {};
function showTab(t) {
  const btn = document.querySelector(`.tabs button[data-tab="${t}"]`) || document.querySelector(`.tabs button[data-tab="${HOME}"]`); t = btn.dataset.tab;
  const cat = btn.dataset.cat; CAT_LAST[cat] = t; store.set("voy.cat." + cat, t);
  document.querySelectorAll(".cats button").forEach(b => b.setAttribute("aria-current", b.dataset.cat === cat ? "true" : "false"));
  document.querySelectorAll(".tabs button").forEach(b => { b.hidden = b.dataset.cat !== cat; });
  document.querySelector(".tabs").hidden = document.querySelectorAll(`.tabs button[data-cat="${cat}"]`).length < 2;
  document.querySelectorAll(".tabs button").forEach(b => b.setAttribute("aria-selected", b.dataset.tab === t));
  document.querySelectorAll(".tab").forEach(s => s.classList.toggle("active", s.id === "tab-" + t));
  ST.tab = t; store.set(PUBLIC ? "voy.pub.tab" : "voy.tab", t);
  if (t === "news") loadNews();
  const fr = document.querySelector(`#tab-${t} iframe[data-src]`); if (fr && !fr.src) fr.src = fr.dataset.src;
  if (t === "people") loadPeople();
  if (t === "plants") plantsReady.then(P => { const el = $("#plantsDoc"); if (!el || el.dataset.done) return; el.dataset.done = 1; el.innerHTML = P ? renderPlants(P).replace(/<h2([^>]*)>\s*\d+\.\s*/, "<h2$1>") : `<p class="empty">No plant data.</p>`; });
  if (t === "notes") loadNotes();
  if (t === "gpt" || t === "gemini") loadCollab(t);
  if (t === "findings") loadFindings();
  if (t === "ledger") loadLedger();
  if (t === "census") loadCensus();
  if (t === "entropy") loadEntropy();
  if (t === "compress") loadCompress();
  if (t === "context") loadContext();
  if (t === "script") loadScript();
  if (t === "sheets") loadSheets();
  if (t === "words") loadWords();
  if (t === "affixes") loadAffixes();
  if (t === "grammar") loadGrammar();
  if (t === "glossmap") loadGlossmap();
  if (t === "numbers") loadNumbers();
  if (t === "wordmap") loadWordmap();
  if (t === "ms") requestAnimationFrame(() => ST.fit && fit());
}
document.querySelectorAll(".tabs button").forEach(b => b.onclick = () => showTab(b.dataset.tab));
document.querySelectorAll(".cats button").forEach(b => b.onclick = () => {
  const c = b.dataset.cat, first = document.querySelector(`.tabs button[data-cat="${c}"]`).dataset.tab;
  showTab(CAT_LAST[c] || store.get("voy.cat." + c, first));
});

/* ---------- viewer ---------- */
const stage = $("#stage"), img = $("#pageImg"), scrub = $("#scrubImg"), slider = $("#slider");
const boxLayer = $("#boxLayer");
/* text <-> scan linking (chat #7): line boxes from our own OCR line-finder, data/boxes.json from scripts/build_boxes.py */
const BX = { data: null, p: null };
fetch("data/boxes.json", { cache: "no-cache" }).then(r => r.ok ? r.json() : {}).then(d => { BX.data = d; drawBoxes(); }).catch(() => { BX.data = {}; });
function drawBoxes() {
  const p = cur(); if (!p || !BX.data) return;
  const B = BX.data[String(p.i)] || [];
  boxLayer.innerHTML = B.map(([f, l, x0, y0, x1, y1]) => `<div class="bx" data-f="${esc(f)}" data-l="${esc(l)}" style="left:${x0}px;top:${y0}px;width:${x1 - x0}px;height:${y1 - y0}px"></div>`).join("");
  boxLayer.hidden = img.hidden;
}
function linkHi(f, l, from) {
  boxLayer.querySelectorAll(".bx.on").forEach(b => b.classList.remove("on"));
  document.querySelectorAll("#panelBody .txt.linked").forEach(t => t.classList.remove("linked"));
  if (f == null) return;
  const sel = `[data-f="${CSS.escape(f)}"][data-l="${CSS.escape(l)}"]`;
  boxLayer.querySelectorAll(".bx" + sel).forEach(b => b.classList.add("on"));
  const t = document.querySelector("#panelBody .txt" + sel);
  if (t) { t.classList.add("linked"); if (from === "img") t.scrollIntoView({ block: "nearest" }); }
}
boxLayer.addEventListener("pointerover", e => { const b = e.target.closest(".bx"); if (b) linkHi(b.dataset.f, b.dataset.l, "img"); });
boxLayer.addEventListener("pointerout", e => { if (e.target.closest(".bx") && !e.relatedTarget?.closest?.(".bx")) linkHi(null); });
const pad = n => String(n).padStart(3, "0");
const cur = () => ST.pages[ST.i];

function apply() {
  const p = cur(); if (!p) return;
  for (const el of [img, boxLayer]) {
    el.style.width = p.w + "px"; el.style.height = p.h + "px";
    el.style.transform = `translate(${ST.tx}px,${ST.ty}px) scale(${ST.s})`;
  }
  // past the 2000px derivative's native resolution, swap in the Beinecke full-size scan
  // (in the full-screen "Full res" view, always use it, including after ← / → page changes)
  const need = ST.big || ST.s * Math.max(p.w, p.h) > 2000 * 1.15;
  if (need && !ST.full) {
    ST.full = true; $("#resNote").hidden = false;
    const hi = new Image(); const want = ST.i;
    hi.onload = () => { if (ST.i === want && ST.full) { img.src = hi.src; } $("#resNote").hidden = true; };
    hi.onerror = () => { $("#resNote").hidden = true; };
    if (PUBLIC && !IIIF) { $("#resNote").hidden = true; ST.full = false; return; }
    hi.src = fullURL(p);
  }
}
function fit() {
  const p = cur(); if (!p) return;
  const W = stage.clientWidth, H = stage.clientHeight;
  ST.s = Math.min(W / p.w, H / p.h) * 0.98; ST.tx = (W - p.w * ST.s) / 2; ST.ty = (H - p.h * ST.s) / 2; ST.fit = true; apply();
}
function zoomAt(f, cx, cy) {
  const p = cur(); if (!p) return;
  const W = stage.clientWidth, H = stage.clientHeight;
  const minS = Math.min(W / p.w, H / p.h) * 0.5, maxS = 3;
  const ns = Math.max(minS, Math.min(maxS, ST.s * f));
  cx ??= W / 2; cy ??= H / 2;
  ST.tx = cx - (cx - ST.tx) * ns / ST.s; ST.ty = cy - (cy - ST.ty) * ns / ST.s; ST.s = ns; ST.fit = false; apply();
}

function go(i, opts = {}) {
  i = Math.max(0, Math.min(ST.pages.length - 1, i));
  const changed = i !== ST.i || !img.src;
  ST.i = i; slider.value = i; const p = cur();
  if (changed) {
    ST.full = false; $("#resNote").hidden = true;
    img.src = `img/pages/${pad(p.i)}.jpg`;
    fit();
    for (const d of [1, -1, 2]) { const q = ST.pages[i + d]; if (q) new Image().src = `img/pages/${pad(q.i)}.jpg`; }
  }
  scrub.hidden = true; img.hidden = false;
  if (changed) audioLoad(p);
  label(p); renderPanel(); markStrip(); drawBoxes();
  $("#fullLink").href = fullURL(p);
  if (!opts.noHash) history.replaceState(null, "", "#" + (p.folios[0] || "p" + p.i));
  store.set("voy.page", String(i)); store.set("voy.pageI", String(p.i));
}
function label(p) {
  $("#pageLabel").textContent = p.label;
  const bits = [p.section, p.lang && "Currier " + p.lang, p.hand && p.hand !== "@" && "hand " + p.hand, p.quire && "quire " + p.quire,
    `${ST.pages.indexOf(p) + 1}/${ST.pages.length}`].filter(Boolean);
  const o = ST.order === "sheets" && ST.ord && ST.ord[p.i];
  if (o && o.sheet) bits.unshift(`sheet ${o.sheet}${o.pos ? ` (#${o.pos})` : ""} · ${o.part}`);
  $("#pageMeta").textContent = bits.join(" · ");
}

function findFolio(q) {   /* "f68r" also finds foldout sub-pages f68r1..f68r3 */
  let k = ST.pages.findIndex(p => p.folios.includes(q));
  if (k < 0) k = ST.pages.findIndex(p => p.folios.some(f => f.startsWith(q) && /^\d+$/.test(f.slice(q.length))));
  return k;
}
/* scrubbing: show the thumbnail instantly while the slider moves, load the page when it settles */
let scrubT;
slider.addEventListener("input", () => {
  const i = +slider.value, p = ST.pages[i]; if (!p) return;
  label(p);
  scrub.src = `img/thumbs/${pad(p.i)}.jpg`;
  const W = stage.clientWidth, H = stage.clientHeight, s = Math.min(W / p.w, H / p.h) * 0.98;
  Object.assign(scrub.style, { width: p.w * s + "px", height: p.h * s + "px", transform: `translate(${(W - p.w * s) / 2}px,${(H - p.h * s) / 2}px)` });
  scrub.hidden = false; img.hidden = true; boxLayer.hidden = true;
  clearTimeout(scrubT); scrubT = setTimeout(() => go(i), 180);
});
slider.addEventListener("change", () => { clearTimeout(scrubT); go(+slider.value); });
$("#prev").onclick = () => go(ST.i - 1);
$("#next").onclick = () => go(ST.i + 1);
$("#zoomIn").onclick = () => zoomAt(1.4);
$("#zoomOut").onclick = () => zoomAt(1 / 1.4);
$("#zoomFit").onclick = fit;

/* "Full res": full-screen, full-resolution view inside the app, so page keys keep working.
   Uses the Fullscreen API where available; otherwise (e.g. iPhone) a fixed full-window overlay. */
function setBig(on) {
  if (on === ST.big) return;
  ST.big = on; stage.classList.toggle("big", on);
  $("#bigToggle").textContent = on ? "Exit" : "Full res";
  if (on && stage.requestFullscreen && !document.fullscreenElement) stage.requestFullscreen().catch(() => {});
  if (!on && document.fullscreenElement) document.exitFullscreen().catch(() => {});
  requestAnimationFrame(fit);
}
$("#bigToggle").onclick = () => setBig(!ST.big);
$("#bigPrev").onclick = () => go(ST.i - 1);
$("#bigNext").onclick = () => go(ST.i + 1);
document.addEventListener("fullscreenchange", () => { if (!document.fullscreenElement && ST.big) setBig(false); else requestAnimationFrame(fit); });
$("#jump").onsubmit = e => {
  e.preventDefault();
  const q = $("#jumpIn").value.trim().toLowerCase().replace(/^f?/, "f");
  const k = findFolio(q);
  if (k >= 0) go(k); else $("#jumpIn").select();
};

document.addEventListener("keydown", e => {
  if (ST.tab !== "ms" || e.target.closest("input,textarea")) return;
  if (e.key === "Escape" && ST.big) { setBig(false); return; }
  if (e.key === "f") { setBig(!ST.big); return; }
  if (e.key === "ArrowRight" || e.key === "PageDown") { go(ST.i + 1); e.preventDefault(); }
  else if (e.key === "ArrowLeft" || e.key === "PageUp") { go(ST.i - 1); e.preventDefault(); }
  else if (e.key === "Home") go(0); else if (e.key === "End") go(ST.pages.length - 1);
  else if (e.key === "+" || e.key === "=") zoomAt(1.4); else if (e.key === "-") zoomAt(1 / 1.4);
  else if (e.key === "0") fit(); else if (e.key === "t") togglePanel();
});

/* pan / wheel zoom / pinch */
const ptrs = new Map(); let pinch0 = null;
stage.addEventListener("wheel", e => {
  e.preventDefault(); const r = stage.getBoundingClientRect();
  if (e.ctrlKey || Math.abs(e.deltaY) > Math.abs(e.deltaX)) zoomAt(Math.exp(-e.deltaY * (e.ctrlKey ? 0.01 : 0.0015)), e.clientX - r.left, e.clientY - r.top);
}, { passive: false });
stage.addEventListener("pointerdown", e => { if (e.target.closest(".stage-hud")) return; stage.setPointerCapture(e.pointerId); ptrs.set(e.pointerId, [e.clientX, e.clientY]); stage.classList.add("dragging"); });
stage.addEventListener("pointermove", e => {
  if (!ptrs.has(e.pointerId)) return;
  const [x0, y0] = ptrs.get(e.pointerId);
  if (ptrs.size === 2) {
    ptrs.set(e.pointerId, [e.clientX, e.clientY]);
    const [a, b] = [...ptrs.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]), r = stage.getBoundingClientRect();
    if (pinch0) zoomAt(d / pinch0, (a[0] + b[0]) / 2 - r.left, (a[1] + b[1]) / 2 - r.top);
    pinch0 = d; return;
  }
  ST.tx += e.clientX - x0; ST.ty += e.clientY - y0; ST.fit = false; ptrs.set(e.pointerId, [e.clientX, e.clientY]); apply();
});
const up = e => { ptrs.delete(e.pointerId); pinch0 = null; if (!ptrs.size) stage.classList.remove("dragging"); };
stage.addEventListener("pointerup", up); stage.addEventListener("pointercancel", up);
stage.addEventListener("dblclick", e => { if (e.target.closest(".stage-hud")) return; const r = stage.getBoundingClientRect(); ST.fit ? zoomAt(2.5, e.clientX - r.left, e.clientY - r.top) : fit(); });
new ResizeObserver(() => ST.fit && fit()).observe(stage);

/* filmstrip */
function buildStrip() {
  const strip = $("#strip");
  let lastPart = null;
  strip.innerHTML = ST.pages.map((p, k) => {
    const o = ST.order === "sheets" && ST.ord && ST.ord[p.i], tag = o && o.sheet ? o.sheet + " · " : "";
    const head = o && o.part !== lastPart && !["front", "back"].includes(o.part) ? `<div class="strip-part">${esc(o.part)}</div>` : ""; if (o) lastPart = o.part;
    return head + `<button data-k="${k}" title="${esc(tag + p.label)}"><img loading="lazy" src="img/thumbs/${pad(p.i)}.jpg" alt=""><span>${esc((tag + p.label.replace(/\s*\(.*$/, "")).slice(0, 16))}</span></button>`;
  }).join("");
  strip.onclick = e => { const b = e.target.closest("button[data-k]"); if (b) go(+b.dataset.k); };
}
function markStrip() {
  const strip = $("#strip"); strip.querySelector(".cur")?.classList.remove("cur");
  const b = strip.querySelector(`[data-k="${ST.i}"]`); if (!b) return;
  b.classList.add("cur");
  // works for both the horizontal strip (phones) and the vertical sidebar (wide screens)
  const sr = strip.getBoundingClientRect(), br = b.getBoundingClientRect();
  strip.scrollTo({
    left: strip.scrollLeft + br.left - sr.left - strip.clientWidth / 2 + br.width / 2,
    top: strip.scrollTop + br.top - sr.top - strip.clientHeight / 2 + br.height / 2,
    behavior: "smooth" });
}

/* transliteration panel */
function togglePanel() { const p = $("#panel"); p.hidden = !p.hidden; store.set("voy.panel", p.hidden ? "0" : "1"); requestAnimationFrame(() => ST.fit && fit()); }
$("#panelToggle").onclick = togglePanel;
$("#srcSeg").onclick = e => {
  const b = e.target.closest("button[data-src]"); if (!b) return;
  ST.src = b.dataset.src; store.set("voy.src", ST.src);
  document.querySelectorAll("#srcSeg button").forEach(x => x.classList.toggle("on", x === b)); renderPanel();
};
/* ---------- highlight the manuscript's most common words (counted per transliteration over all pages) ---------- */
const HL = { on: store.get("voy.hl", "0") === "1", n: +store.get("voy.hlN", "50"), rank: {} };
const SEP = /([.,\s|]+)/;
const wkey = w => w.replace(/<[^>]*>/g, "").replace(/[{}'"!*]/g, "");
const okWord = k => k && /^[a-z]+$/i.test(k);
function lineTexts(p, src) {
  const out = [];
  for (const f of p.folios || []) {
    if (src === "ocr") for (const [, hyp] of ((p.ocr || {})[f] || [])) out.push(hyp);
    else for (const [, , t] of ((p[src] || {})[f] || [])) out.push(t);
  }
  return out;
}
function hlRanks(src) {
  if (HL.rank[src]) return HL.rank[src];
  const c = new Map();
  for (const p of ST.pages) for (const t of lineTexts(p, src)) for (const w of t.split(SEP)) { const k = wkey(w); if (okWord(k)) c.set(k, (c.get(k) || 0) + 1); }
  const r = new Map(); [...c.entries()].sort((a, b) => b[1] - a[1]).slice(0, 100).forEach(([w, n], i) => r.set(w, [i + 1, n]));
  return (HL.rank[src] = r);
}
function hlText(t) {
  if (!HL.on) return esc(t);
  const R = hlRanks(ST.src);
  return t.split(SEP).map(w => {
    const r = R.get(wkey(w)); if (!r || r[0] > HL.n) return esc(w);
    return `<mark class="hw${r[0] <= 10 ? " t10" : r[0] > 50 ? " t100" : ""}" title="#${r[0]} most common (${r[1]}×)">${esc(w)}</mark>`;
  }).join("");
}
function hlCoverage(p) {
  const R = hlRanks(ST.src); let n = 0, h = 0, run = 0, best = 0;
  for (const t of lineTexts(p, ST.src)) for (const w of t.split(SEP)) {
    const k = wkey(w); if (!okWord(k)) continue; n++;
    const r = R.get(k); if (r && r[0] <= HL.n) { h++; best = Math.max(best, ++run); } else run = 0;
  }
  return n ? `Top-${HL.n} words: ${h} of ${n} words on this page (${Math.round(100 * h / n)}%); longest unbroken run ${best}.` : "";
}
$("#hlOn").checked = HL.on; $("#hlN").value = String(HL.n);
$("#hlOn").onchange = e => { HL.on = e.target.checked; store.set("voy.hl", HL.on ? "1" : "0"); renderPanel(); };
$("#hlN").onchange = e => { HL.n = +e.target.value; store.set("voy.hlN", String(HL.n)); renderPanel(); };
function renderPanel() {
  const p = cur(), body = $("#panelBody"); if (!p) return;
  const meta = [p.section, p.lang && "Currier " + p.lang, p.hand && p.hand !== "@" && "Davis hand " + p.hand, p.quire && "quire " + p.quire].filter(Boolean);
  let h = `<div class="meta">${meta.map(m => `<span>${esc(m)}</span>`).join("")}</div>` + plantBlock(p);
  if (!p.folios.length) { body.innerHTML = h + `<p class="empty">No text on this image (binding, cover or flyleaf).</p>`; return; }
  let ak = 0;
  for (const f of p.folios) {
    h += `<div class="folio-h">${esc(f)}${f === "fRos" ? ` <span class="fine" style="border:none;padding:0">ZL's name for the Rosettes foldout (85v–86r)</span>` : ""}</div>`;
    const zn = (p.notes || {})[f], nzl = ((p.zl || {})[f] || []).length;
    if (zn) h += `<details class="zlnotes"${nzl <= 3 ? " open" : ""}><summary>ZL notes${nzl <= 3 ? ": most writing on this page is not transcribed as Voynich text" : ""}</summary><div>${zn.map(t => esc(t)).join("<br>")}</div></details>`;
    if (ST.src === "ocr") {
      const o = (p.ocr || {})[f];
      if (!o || !o.length) { h += `<p class="empty">No machine reading for this folio yet. The recogniser only covers aligned paragraph pages so far; see Findings.</p>`; continue; }
      h += `<div class="tl">` + o.map(([loc, hyp, held]) => `<span class="loc" title="${held ? "held-out folio: not seen in training" : "training folio"}">${esc(loc)}${held ? "*" : ""}</span><span class="txt" data-f="${esc(f)}" data-l="${esc(loc)}"${/[a-z]/i.test(hyp) ? ` data-a="${ak++}"` : ""}>${hlText(hyp)}</span>`).join("") + `</div>`;
      continue;
    }
    const L = (p[ST.src] || {})[f] || [];
    if (!L.length) { h += `<p class="empty">${f === "fRos" && ST.src === "it" ? "Takahashi's transcription does not cover the Rosettes foldout. Switch to ZL for its 160 lines." : ST.src === "it" && ((p.zl || {})[f] || []).length ? "Takahashi's transcription has no lines for this folio. Switch to ZL." : "No lines in this transliteration."}</p>`; continue; }
    h += `<div class="tl">` + L.map(([loc, typ, t]) => {
      const lab = typ[0] !== "P", para = typ.startsWith("P") && false;
      return `<span class="loc${lab ? " lab" : ""}" title="${esc(typ)}">${esc(loc)}</span><span class="txt${para ? " para" : ""}" data-f="${esc(f)}" data-l="${esc(loc)}">${hlText(t)}</span>`;
    }).join("") + `</div>`;
  }
  const nb = BX.data ? (BX.data[String(p.i)] || []).length : 0;
  if (p.folios.length) h += `<p class="fine" style="border:none;padding:0;margin-top:10px">${nb ? `Hover a line to see where it is on the scan, or hover the scan to find its line (${nb} line pieces located by our own OCR; on diagram and circular pages some are misplaced or missing).` : "No line positions for this page yet."}</p>`;
  body.innerHTML = h; markLine(true);
  const note = $("#hlNote"); note.hidden = !HL.on; if (HL.on) note.textContent = hlCoverage(p);
}

$("#panelBody").addEventListener("pointerover", e => { const t = e.target.closest(".txt[data-f]"); if (t) linkHi(t.dataset.f, t.dataset.l, "text"); });
$("#panelBody").addEventListener("pointerleave", () => linkHi(null));

/* ---------- read aloud: data/audio via site/audio/NNN.m4a + NNN.json (line timings), made by scripts/read_aloud.py ---------- */
const aud = $("#aud"), playBtn = $("#playBtn"); const AU = { i: -1, tim: null, k: -1, autoplay: false };
function audioLoad(p) {
  if (PUBLIC) return;
  const want = p.i; AU.i = want; AU.tim = null; AU.k = -1; aud.pause(); aud.removeAttribute("src"); playBtn.disabled = true; playBtn.innerHTML = "&#9654; Listen";
  $("#listenNote").textContent = p.folios.length ? "" : "";
  fetch(`audio/${pad(p.i)}.json`, { cache: "no-cache" }).then(r => r.ok ? r.json() : null).then(t => {
    if (AU.i !== want) return;
    if (!t) { $("#listenNote").textContent = p.folios.length ? "no audio for this page yet" : ""; if (AU.autoplay) skipAhead(); return; }
    AU.tim = t.lines; aud.src = `audio/${pad(p.i)}.m4a`; playBtn.disabled = false;
    $("#listenNote").textContent = `${Math.round(t.duration)} s`;
    if (AU.autoplay) { AU.autoplay = false; playNow(); }
  }).catch(() => {});
}
function playNow() {
  if (ST.src !== "ocr") { ST.src = "ocr"; store.set("voy.src", "ocr"); document.querySelectorAll("#srcSeg button").forEach(x => x.classList.toggle("on", x.dataset.src === "ocr")); renderPanel(); }
  if ($("#panel").hidden) togglePanel();
  aud.play().catch(() => {});
}
let skips = 0;
function skipAhead() { if (++skips > 6 || ST.i >= ST.pages.length - 1) { skips = 0; return; } AU.autoplay = true; go(ST.i + 1); }
playBtn.onclick = () => aud.paused ? playNow() : aud.pause();
aud.onplay = () => { playBtn.innerHTML = "&#10074;&#10074; Pause"; skips = 0; };
aud.onpause = () => { playBtn.innerHTML = "&#9654; Listen"; };
aud.ontimeupdate = () => markLine(false);
aud.onended = () => { markLine(true, -1); if ($("#autoNext").checked) skipAhead(); };
$("#autoNext").checked = store.get("voy.autonext") === "1";
$("#autoNext").onchange = e => store.set("voy.autonext", e.target.checked ? "1" : "0");
function markLine(force, kk) {
  if (!AU.tim) return; const t = aud.currentTime;
  const k = kk ?? (aud.paused && !t ? -1 : AU.tim.findIndex(l => t >= l.t0 - 0.05 && t < l.t1 + 0.3));
  if (k === AU.k && !force) return; AU.k = k;
  document.querySelectorAll("#panelBody .txt.now").forEach(e => e.classList.remove("now"));
  const el = k >= 0 && document.querySelector(`#panelBody .txt[data-a="${k}"]`);
  if (el) { el.classList.add("now"); if (!aud.paused) el.scrollIntoView({ block: "nearest" }); }
}

/* ---------- herbal drawings: visual classification (data/plants.json, optional) ---------- */
let PLANTS = null;
const plantsReady = fetch("data/plants.json", { cache: "no-cache" }).then(r => r.ok ? r.json() : null)
  .then(d => { PLANTS = d; if (d && cur()) renderPanel(); return d; }).catch(() => null);
const nice = s => String(s ?? "").replace(/_/g, " ");
function plantBlock(p) { try { return plantBlock0(p); } catch { return ""; } }
const NEW_WORLD = /helianthus|sunflower/i;
const nwNote = n => NEW_WORLD.test(n) ? ` <span class="basis">(a New World plant, so it cannot be right for a manuscript dated 1404–1438; this shows how loose the resemblance is)</span>` : "";
function plantBlock0(p) {
  const e = PLANTS && PLANTS.canvases && PLANTS.canvases[p.i]; if (!e || !e.plants) return "";
  return `<div class="plant"><div class="plant-h">Drawing <span>visual description, not an identification</span></div>` + e.plants.map(q => {
    const chips = [q.habit, q.leaf_shape && q.leaf_shape + " leaves", q.inflorescence !== "none_visible" && q.inflorescence, q.root && q.root + " root", q.style]
      .filter(Boolean).map(c => `<span>${esc(nice(c))}</span>`).join("");
    const cands = (q.candidates || []).map(c => `<li>resembles <b>${esc(c.name)}</b> <span class="conf ${esc(c.confidence)}">${esc(c.confidence)}</span> <span class="basis">${esc(c.basis)}</span>${nwNote(c.name)}</li>`).join("");
    return `${e.plants.length > 1 ? `<div class="where">${esc(q.where)}</div>` : ""}<div class="meta">${chips}</div><p>${esc(q.description)}</p>` +
      (cands ? `<ul class="cands">${cands}</ul>` : `<p class="fine0">No plausible match named.</p>`);
  }).join("") + `<p class="fine0">One model pass over the scan, ${esc(PLANTS.updated)}. Not checked against period herbals and not evidence about the text. <a href="#" data-plants>Method and agreement</a></p></div>`;
}
function renderPlants(P) {
  const ent = Object.entries(P.canvases || {}).map(([k, e]) => ({ k: +k, ...e, label: ST.pages.find(p => p.i === +k)?.label || e.label })).sort((a, b) => a.k - b.k);
  const plants = ent.flatMap(e => e.plants.map(q => ({ ...q, e })));
  const withC = plants.filter(q => (q.candidates || []).length), med = plants.filter(q => (q.candidates || []).some(c => c.confidence === "med"));
  const tally = f => { const m = {}; for (const q of plants) m[q[f]] = (m[q[f]] || 0) + 1; return Object.entries(m).sort((a, b) => b[1] - a[1]).map(([v, n]) => `${esc(nice(v))} ${n}`).join(" · "); };
  let h = `<h2 id="plants">3. Herbal drawings: visual classification</h2><p>${esc(P.method)}</p><div class="callout">${esc(P.caveat)}</div><div class="tiles">` +
    [[ent.length, "herbal-section scans"], [plants.length, "plants described"], [withC.length, "with any resemblance named"], [med.length, "with a medium-confidence resemblance"]]
      .map(([v, l]) => `<div class="tile"><div class="k">${v}</div><div class="lbl">${esc(l)}</div></div>`).join("") + `</div>`;
  if (P.agreement) h += `<h3>How repeatable is this?</h3><p>${esc(P.agreement.caption)}</p>` +
    table([["field", r => r.field], ["agree", r => r.agree], ["of", r => r.of]], P.agreement.rows);
  h += `<h3>Tallies</h3><ul>` + [["drawing style", "style"], ["growth habit", "habit"], ["leaf shape", "leaf_shape"], ["flower", "inflorescence"], ["root", "root"]]
    .map(([l, f]) => `<li><b>${l}:</b> ${tally(f)}</li>`).join("") + `</ul>`;
  h += `<h3>All pages</h3><table class="plants-t"><thead><tr><th>page</th><th>habit</th><th>leaves</th><th>flower</th><th>root</th><th>style</th><th>resembles</th></tr></thead><tbody>` +
    plants.map(q => `<tr><td><a href="#p${q.e.k}" data-k="${q.e.k}">${esc(q.e.label)}</a>${q.e.plants.length > 1 ? ` <span class="mut">${esc(q.where)}</span>` : ""}</td><td>${esc(nice(q.habit))}</td><td>${esc(nice(q.leaf_shape))}</td><td>${esc(nice(q.inflorescence))}</td><td>${esc(nice(q.root))}</td><td>${esc(nice(q.style))}</td><td>${(q.candidates || []).map(c => `${esc(c.name)} <span class="conf ${esc(c.confidence)}">${esc(c.confidence)}</span>`).join("<br>") || `<span class="mut">–</span>`}</td></tr>`).join("") + `</tbody></table>`;
  return h;
}
$("#findings")?.addEventListener("click", e => {
  const ta = e.target.closest('a[href^="#tried-"]');
  if (ta) { const d = document.querySelector(ta.getAttribute("href")); if (d) d.open = true; }
  const tb = e.target.closest("[data-tst]");
  if (tb) { const st = tb.dataset.tst; document.querySelectorAll(".tried-f [data-tst]").forEach(b => b.setAttribute("aria-pressed", b === tb));
    document.querySelectorAll(".tried-i[data-st]").forEach(r => r.hidden = st !== "all" && r.dataset.st !== st);
    if (st !== "all") document.querySelectorAll("details.tried-t").forEach(d => d.open = !!d.querySelector(`.tried-i[data-st="${st}"]`));
    return; }
  const a = e.target.closest("a[data-k]"); if (!a) return; e.preventDefault();
  const k = ST.pages.findIndex(p => p.i === +a.dataset.k); if (k >= 0) { go(k); showTab("ms"); }
});

$("#plantsDoc")?.addEventListener("click", e => {   // public site: plant table under Manuscript
  const a = e.target.closest("a[data-k]"); if (!a) return; e.preventDefault();
  const k = ST.pages.findIndex(p => p.i === +a.dataset.k); if (k >= 0) { go(k); showTab("ms"); }
});

/* ---------- words: top-50 word tallies, VMS vs English (data/words.json from scripts/build_words_tab.py) ---------- */
let wordsP = null;
function loadWords() {
  return wordsP ??= (async () => {
    const el = $("#words");
    try {
      const W = await (await fetch("data/words.json", { cache: "no-cache" })).json(); const pc = v => (100 * v).toFixed(1) + "%";
      let h = `<h1>The commonest words</h1><p>The 50 most frequent words in ${W.n.toLocaleString()} words of each text, in descending order. Left: the Voynich text as our own recogniser reads it, with scan images of each word. Middle: an English remedy and recipe book. Right: a Chinese novel of 1592, with pinyin and English glosses.</p>`;
      h += `<table class="wsum"><thead><tr><th></th>${W.sides.map(s => `<th>${esc(s.name)}</th>`).join("")}</tr></thead><tbody>` +
        [["different words", s => s.types.toLocaleString()], ["share of the text NOT covered by the top 50", s => pc(s.uncovered_share)],
         ["running words not covered by the top 50", s => s.uncovered_tokens.toLocaleString()], ["different words not listed", s => s.unlisted_types.toLocaleString()],
         ["words seen only once", s => s.hapax.toLocaleString()]].map(([k, f]) => `<tr><td>${esc(k)}</td>${W.sides.map(s => `<td class="n">${f(s)}</td>`).join("")}</tr>`).join("") + `</tbody></table>`;
      const word = r => {
        const x = r[3];
        let extra = "";
        if (Array.isArray(x)) extra = `<div class="wimgs">${x.map(e => `<img loading="lazy" src="${esc(e.img)}" alt="${esc(r[0])}" title="${esc(e.label)} · recogniser confidence ${e.conf}">`).join("")}</div>`;
        else if (x) extra = `<div class="zh"><span class="py">${esc(x.pinyin)}</span> <span class="mut">${esc(x.en)}</span></div>`;
        return `<td class="wc"><span class="w${x && !Array.isArray(x) ? " han" : ""}">${esc(r[0])}</span>${extra}</td><td class="n">${r[1]}</td><td class="n sh">${pc(r[2])}</td>`;
      };
      h += W.sides.map((s, k) => `<p class="fine" style="border:none;padding:0"><b>${esc(s.name)}.</b> ${esc(s.note)}</p>`).join("");
      h += `<div class="wscroll"><table class="wt"><thead><tr><th>#</th>${W.sides.map(s => `<th class="grp" colspan="3">${esc(s.name)}</th>`).join("")}</tr>` +
        `<tr><th></th>${W.sides.map(() => `<th class="grp">word</th><th>count</th><th>share</th>`).join("")}</tr></thead><tbody>` +
        W.sides[0].top.map((_, i) => `<tr><td class="rk">${i + 1}</td>${W.sides.map(s => s.top[i] ? word(s.top[i]) : "<td></td><td></td><td></td>").join("")}</tr>`).join("") + `</tbody></table></div>`;
      h += `<p>The Voynich text spreads its words more thinly than English (its top 50 cover about a third of the text, against more than half), but less thinly than Chinese, where the top 50 cover under a quarter. Chinese gets there by packing meaning into many distinct one- and two-character words, including names (Wukong, the Jade Emperor) that a story repeats. The Voynich top-50 has no short, frequent function words the way both other languages do, and many of its top words are near-copies of each other (chedy, shedy, qokeedy, qokedy).</p>` +
        `<p class="fine" style="border:none;padding:0">Hover a Voynich image for the page and our recogniser's confidence in that reading.</p>`;
      el.innerHTML = h;
    } catch (e) { el.innerHTML = `<p class="empty">Could not load the word lists (${esc(e.message)}).</p>`; wordsP = null; }
  })();
}
/* ---------- script: the glyphs and their EVA transcription (data/script.json from scripts/build_script_tab.py) ---------- */
let scriptP = null;
function loadScript() {
  return scriptP ??= (async () => {
    const el = $("#script");
    try {
      const S = await (await fetch("data/script.json", { cache: "no-cache" })).json(); const pc = v => (100 * v).toFixed(v < 0.01 ? 1 : 0) + "%";
      let h = `<h1>The script and how it is transcribed</h1>` + S.intro.map(p => `<p>${esc(p)}</p>`).join("");
      h += `<p class="fine" style="border:none;padding:0">Counts from our own reading of ${S.words.toLocaleString()} words. The bar shows where in a word each glyph falls: <span class="pb s"></span>start <span class="pb m"></span>middle <span class="pb e"></span>end <span class="pb a"></span>whole word. "Read aloud as" is the fixed made-up pronunciation used by the Listen button, not a sound value.</p>`;
      h += `<div class="glyphs">` + S.rows.map(r => `<div class="gcard"><div class="ghead"><span class="eva">${esc(r.eva)}</span><span class="gname">${esc(r.name)}</span><span class="gfreq">${pc(r.share)} of glyphs</span></div>
        <div class="gex">${r.examples.map(e => `<figure><img loading="lazy" src="${esc(e.img)}" alt="${esc(e.word)}"><figcaption>${esc(e.word)}</figcaption></figure>`).join("")}</div>
        <div class="pbar">${["start", "middle", "end", "alone"].map((k, i) => `<span class="pb ${"smea"[i]}" style="width:${(100 * r.pos[k]).toFixed(1)}%" title="${k}: ${pc(r.pos[k])}"></span>`).join("")}</div>
        <p><b>Looks like:</b> ${esc(r.looks)}</p><p><b>Where:</b> ${esc(r.where)}</p><p class="fine" style="border:none;padding:0">Read aloud as “${esc(r.say)}”</p></div>`).join("") + `</div>`;
      h += `<h2>Common combinations</h2>` + table([["pattern", r => r[0]], ["shape", r => r[1]], ["note", r => r[2]]], S.patterns);
      try {   // rare numbered signs in ZL (data/script_rare.json from scripts/build_rare_glyphs.py)
        const Q = await (await fetch("data/script_rare.json", { cache: "no-cache" })).json();
        const rd = v => !v || !v.length ? "–" : v.map(x => `<b>${esc(x.r)}</b>${v.length > 1 || x.n > 1 ? ` <span class="rn">${x.n}×</span>` : ""}`).join(", ");
        h += `<h2>Rare signs in the ZL transcription</h2><p>ZL gives ${Q.distinct} rare signs a number instead of a letter (written @NNN), ${Q.total} times in all. Each card shows the sign cut from the scan where we could find it, and the closest ordinary glyph three ways. ${esc(Q.note)}</p>
          <div class="rglyphs">` + Q.rows.map(r => `<div class="rcard"><div class="ghead"><span class="eva">@${r.code}</span><span class="gfreq">${r.n}× · ${r.pages.slice(0, 4).map(esc).join(", ")}${r.pages.length > 4 ? ` +${r.pages.length - 4}` : ""}</span></div>
            ${r.examples.length ? `<div class="gex">${r.examples.map(e => `<figure><img loading="lazy" src="${esc(e.img)}" alt="@${r.code} at ${esc(e.where)}"><figcaption>${esc(e.where)}</figcaption></figure>`).join("")}</div>` : `<p class="fine" style="border:none;padding:0">No crop: this line was not matched to our line images (rings, labels, margins, or a weak OCR match).</p>`}
            <table class="rclose"><tr><th>ZL alt</th><td>${rd(r.zl)}</td></tr><tr><th>Takahashi</th><td>${rd(r.it)}</td></tr><tr><th>our OCR</th><td>${rd(r.ocr)}</td></tr></table>
            <p class="rctx">${r.ctx.map(c => esc(c)).join(" · ")}</p></div>`).join("") + `</div>`;
      } catch (e) { h += `<p class="empty">Rare-sign list did not load (${esc(e.message)}).</p>`; }
      el.innerHTML = h;
    } catch (e) { el.innerHTML = `<p class="empty">Could not load the script page (${esc(e.message)}).</p>`; scriptP = null; }
  })();
}

/* ---------- sheets: were the quires gathered later? (data/sheets.json from scripts/build_sheets_tab.py) ---------- */
let sheetsP = null;
function loadSheets() {
  return sheetsP ??= (async () => {
    const el = $("#sheets");
    try {
      const S = await (await fetch("data/sheets.json", { cache: "no-cache" })).json();
      const pad3 = n => String(n).padStart(3, "0");
      let h = `<h1>${esc(S.title)}</h1>` + S.intro.map(p => `<p>${esc(p)}</p>`).join("");
      h += `<h2>Evidence that scribes worked sheet by sheet</h2><ul>${S.evidence.map(p => `<li>${esc(p)}</li>`).join("")}</ul>`;
      h += `<h3>Quires that mix scribes, leaf by leaf in binding order</h3><div class="sh-mix">` + S.mixed.map(q => `<div class="sh-q"><b>Quire ${esc(q.quire)}</b>${q.leaves.map(l => `<span class="sh-leaf h${esc(l.hand)}" title="${esc(l.leaf)}: sheet ${esc(l.bif)}, hand ${esc(l.hand)}, Currier ${esc(l.lang)}">${esc(l.leaf.slice(1))}<small>S${esc(l.bif)} · H${esc(l.hand)}</small></span>`).join("")}</div>`).join("") + `</div>
        <p class="fine" style="border:none;padding:0">Each box is a leaf, labelled with its folio number, its sheet (S1 = outermost) and its scribe (Davis hand). Colour = scribe.</p>`;
      h += `<h2>Proposed sheet order within each scribe</h2><p>${esc(S.method)}</p>`;
      for (const H of S.hands) {
        h += `<h3>${esc(H.title)}</h3><p>${esc(H.note)} <span class="fine" style="border:none;padding:0">Half-lines recognise their own sheet ${esc(H.gates.recog)}; odd vs even order tau ${H.gates.tau} (shuffled 95th percentile ${H.gates.null95}).</span></p>
          <div class="sh-row">` + H.sheets.map(x => `<figure class="sh-card"><div class="sh-th">${x.pages.slice(0, 4).map(p => `<img loading="lazy" src="img/thumbs/${pad3(p.i)}.jpg" alt="${esc(p.f)}" title="${esc(p.f)}">`).join("")}</div>
            <figcaption><b>${x.pos}. ${esc(x.id)}</b> <span>range ${x.ci[0]}–${x.ci[1]}</span><span>${x.pages.map(p => esc(p.f)).join(" ")}</span></figcaption></figure>`).join("") + `</div>`;
      }
      if (S.published) h += `<h2>Published reorderings</h2><p>${esc(S.published.intro)}</p>` + table([["comparison", r => r[0]], ["orders", r => r[1]], ["result", r => r[2]]], S.published.rows) + `<p>${esc(S.published.note)}</p>`;
      if (S.patterns) h += `<h2>Paging through the proposed order, and what changes along it</h2>` + S.patterns.map(p => `<p>${esc(p)}</p>`).join("");
      if (S.offsets) h += `<h2>Physical check: paint offsets</h2>` + S.offsets.map(p => `<p>${esc(p)}</p>`).join("");
      h += `<h2>Caveats</h2><ul>${S.caveats.map(p => `<li>${esc(p)}</li>`).join("")}</ul>`;
      el.innerHTML = h;
    } catch (e) { el.innerHTML = `<p class="empty">Could not load the sheets page (${esc(e.message)}).</p>`; sheetsP = null; }
  })();
}

/* ---------- grammar: the named model's rules (data/grammar.json from scripts/build_grammar.py) ---------- */
let grammarP = null;
function loadGrammar() {
  return grammarP ??= (async () => {
    const el = $("#grammar");
    try {
      const G = await (await fetch("data/grammar.json", { cache: "no-cache" })).json();
      const x = v => v == null ? "–" : (v >= 10 ? v.toFixed(0) : v.toFixed(v < 0.1 ? 2 : 1)) + "×";
      const pct = v => v == null ? "–" : (100 * v).toFixed(v < 0.01 ? 1 : 0) + "%";
      const cost = u => u.loss == null ? "" : `<span class="fine" style="border:none;padding:0">Removing it costs ${u.loss.toFixed(3)} bits/word [${u.ci95[0].toFixed(3)}, ${u.ci95[1].toFixed(3)}]</span>`;
      let h = `<h1>${esc(G.title)}</h1><p class="fine" style="border:none;padding:0">Updated ${esc(G.updated)}</p>` + G.intro.map(p => `<p>${p}</p>`).join("");
      h += `<h2>The rule families at a glance</h2>` + table([["family", r => r.title], ["what it covers", r => r.plain], ["cost of removing the whole family (bits/word)", r => r.loss == null ? "pending" : `${r.loss.toFixed(3)} [${r.ci95[0].toFixed(3)}, ${r.ci95[1].toFixed(3)}]`]], G.families);
      h += `<p class="fine" style="border:none;padding:0">${G.ablation_note}</p>`;
      for (const F of G.families) {
        h += `<h2>${esc(F.title)}</h2><p>${esc(F.plain)}</p>`;
        for (const u of F.units) {
          h += `<h3>${esc(u.label)} <code>${esc(u.id)}</code></h3><p>${esc(u.how)} ${cost(u)}</p>`;
          if (u.rules?.length) h += `<table class="wide"><thead><tr><th>rule (‹ › = EVA glyph)</th><th>rate</th><th>expected</th><th>ratio</th><th>held-out ratio</th><th>contexts</th></tr></thead><tbody>` +
            u.rules.map(r => `<tr><td>${esc(r.rule)}${r.holds ? "" : " <b>(does not hold on held-out pages)</b>"}</td><td>${pct(r.rate)}</td><td>${pct(r.expected)}</td><td>${x(r.ratio)}</td><td>${x(r.val_ratio)}</td><td>${r.n.toLocaleString()}</td></tr>`).join("") + `</tbody></table>`;
        }
      }
      h += `<h2>Grammar findings outside the model</h2><p>${G.findings_intro}</p>`;
      for (const L of G.findings) h += `<h3>${esc(L.level)}</h3>` + table([["finding", r => r.text], ["status", r => r.status], ["date", r => r.date]], L.items);
      h += `<h2>How to read this page</h2>` + G.caveats.map(p => `<p>${p}</p>`).join("");
      el.innerHTML = h;
    } catch (e) { el.innerHTML = `<p class="empty">Could not load the grammar page (${esc(e.message)}).</p>`; grammarP = null; }
  })();
}

/* ---------- word swap: f78v with the top-100 words replaced rank-for-rank by English (data/glossmap.json, scripts/build_glossmap.py) ---------- */
let glossP = null;
function loadGlossmap() {
  return glossP ??= (async () => {
    const el = $("#glossmap");
    try {
      const G = await (await fetch("data/glossmap.json", { cache: "no-cache" })).json();
      const KEY = "glossmap.v1"; const vtop = G.vms_top.map(x => x.w);
      const store = { get() { try { return JSON.parse(localStorage.getItem(KEY) || "null"); } catch { return null; } }, set(v) { try { localStorage.setItem(KEY, JSON.stringify(v)); } catch {} } };
      const fresh = src => ({ src, map: G.english[src].words.map(x => x.w), tray: [] });
      let S = store.get(); if (!S || !G.english[S.src] || S.map?.length !== vtop.length) S = fresh("general");
      const enN = () => Object.fromEntries(G.english[S.src].words.map(x => [x.w, x.n]));
      /* any page (Casey 12-20): lines come from data/pages.json, ZL where present, else our OCR */
      const withText = ST.bind.filter(q => (q.folios || []).some(f => ((q.zl || {})[f] || (q.ocr || {})[f] || []).length));
      const gmLines = q => { const out = []; for (const f of q.folios || []) {
          const zl = (q.zl || {})[f]; const rows = zl ? zl.map(([loc, ty, t]) => [loc, ty, t]) : ((q.ocr || {})[f] || []).map(([loc, t]) => [loc, "P0", t]);
          for (const [loc, ty, t] of rows) { const words = t.split(/[.,\s|]+/).map(wkey).filter(okWord); if (words.length) out.push({ locus: (q.folios.length > 1 ? f.slice(1) + "." : "") + loc, type: ty, words }); } }
        return out; };
      let gi = Math.max(0, withText.findIndex(q => q.i === (cur() || {}).i));
      if (!(withText[gi] && withText[gi].i === (cur() || {}).i)) { const k = withText.findIndex(q => (q.folios || []).includes(G.page)); if (k >= 0) gi = k; }
      const pageOpts = withText.map((q, k) => `<option value="${k}">${esc(q.label)}</option>`).join("");
      el.innerHTML = `<h1>Word swap</h1>
        <div class="gm-tools" style="margin:0 0 8px"><button id="gmPrev" title="Previous page">‹</button><select id="gmPage" aria-label="Page">${pageOpts}</select><button id="gmNext" title="Next page">›</button><button id="gmView" class="ghost">Open in viewer</button></div><p class="fine" style="border:none;padding:0">${esc(G.note)} Drag an English word onto another Voynich word; the word it displaces waits in the tray until you place it. You can also click a word, then click a slot. Your arrangement is kept in this browser only.</p>
        <div class="gm-grid">
          <div class="gm-col gm-scan"><h3 id="gmHead"></h3><a id="gmFull" target="_blank" rel="noopener"><img id="gmImg" alt="" loading="lazy"></a></div>
          <div class="gm-col"><h3 id="gmSrcHead">Transcription (EVA)</h3><div class="gm-lines" id="gmZL"></div></div>
          <div class="gm-col"><h3>With the top 100 words in English</h3><div class="gm-lines" id="gmEN"></div></div>
          <div class="gm-col"><h3>Top 100: Voynich ↔ English</h3>
            <div class="gm-tools"><label>English source <select id="gmSrc">${Object.entries(G.english).map(([k, v]) => `<option value="${k}" ${k === S.src ? "selected" : ""}>${esc(k)}</option>`).join("")}</select></label><button id="gmReset">Reset to rank order</button></div>
            <p class="fine" id="gmSrcNote" style="border:none;padding:0;margin:0 0 6px"></p>
            <div class="gm-tray" id="gmTray"></div><div class="gm-map" id="gmMap"></div></div>
        </div>`;
      const rank = Object.fromEntries(vtop.map((w, i) => [w, i]));
      const wordSpan = (w, mode) => { const r = rank[w];
        if (mode === "zl") return `<span class="gm-w${r != null ? " top" : ""}" data-r="${r ?? ""}" title="${r != null ? "rank " + (r + 1) : ""}">${esc(w)}</span>`;
        if (r == null) return `<span class="gm-w un">${esc(w)}</span>`;
        const e = S.map[r]; return e ? `<span class="gm-w en" data-r="${r}" title="${esc(w)} (rank ${r + 1})">${esc(e)}</span>` : `<span class="gm-w top" data-r="${r}" title="rank ${r + 1}, unassigned">${esc(w)}</span>`; };
      let PL = [];
      const lines = mode => PL.map(l => `<div class="gm-line"><span class="loc">${esc(l.locus)}${l.type.startsWith("P") ? "" : " " + esc(l.type)}</span><span class="ws">${l.words.map(w => wordSpan(w, mode)).join("")}</span></div>`).join("");
      function setPage(k) {
        gi = (k + withText.length) % withText.length; const q = withText[gi]; PL = gmLines(q); $("#gmPage").value = gi;
        $("#gmHead").textContent = `${q.label} (${[q.section, q.lang && "Currier " + q.lang, q.hand && q.hand !== "@" && "hand " + q.hand].filter(Boolean).join(", ")})`;
        $("#gmImg").src = `img/pages/${String(q.i).padStart(3, "0")}.jpg`; $("#gmImg").alt = "Page " + q.label; $("#gmFull").href = fullURL(q);
        $("#gmSrcHead").textContent = (q.folios || []).some(f => (q.zl || {})[f]) ? "ZL transcription (EVA; Zandbergen and Landini, ZL3b)" : "Our OCR reading (EVA)";
        $("#gmZL").innerHTML = lines("zl"); if (typeof render === "function" && S) render();
      }
      $("#gmPage").onchange = e => setPage(+e.target.value); $("#gmPrev").onclick = () => setPage(gi - 1); $("#gmNext").onclick = () => setPage(gi + 1);
      $("#gmView").onclick = () => { const k = ST.pages.findIndex(q => q.i === withText[gi].i); if (k >= 0) { go(k); showTab("ms"); } };
      const chip = (w, from) => w ? `<span class="gm-chip" draggable="true" data-w="${esc(w)}" data-from="${from}">${esc(w)}<small>${(enN()[w] ?? 0).toLocaleString()}</small></span>` : "";
      let sel = null;
      function render() {
        $("#gmEN").innerHTML = lines("en");
        $("#gmTray").innerHTML = S.tray.map(w => chip(w, "tray")).join("");
        $("#gmMap").innerHTML = vtop.map((w, i) => `<div class="gm-row" data-r="${i}"><span class="rk">${i + 1}</span><span class="vw">${esc(w)}<small>${G.vms_top[i].n.toLocaleString()}</small></span><span class="gm-slot" data-slot="${i}">${chip(S.map[i], i)}</span></div>`).join("");
        $("#gmSrcNote").textContent = `${G.english[S.src].label}; ${G.english[S.src].tokens.toLocaleString()} words. Voynich counts from ${G.vms_tokens.toLocaleString()} words of ZL text.`;
        store.set(S);
      }
      function move(w, from, to) {   // to: slot index or "tray"
        if (from === "tray") S.tray = S.tray.filter(x => x !== w); else S.map[+from] = null;
        if (to === "tray") S.tray.push(w); else { const prev = S.map[+to]; if (prev) S.tray.push(prev); S.map[+to] = w; }
        sel = null; render();
      }
      const panel = $("#gmMap").parentElement;
      panel.addEventListener("dragstart", e => { const c = e.target.closest(".gm-chip"); if (!c) return; e.dataTransfer.setData("text/plain", JSON.stringify({ w: c.dataset.w, from: c.dataset.from })); e.dataTransfer.effectAllowed = "move"; });
      const target = e => e.target.closest(".gm-slot, .gm-tray");
      panel.addEventListener("dragover", e => { const t = target(e); if (t) { e.preventDefault(); t.classList.add("over"); } });
      panel.addEventListener("dragleave", e => { const t = target(e); if (t) t.classList.remove("over"); });
      panel.addEventListener("drop", e => { const t = target(e); if (!t) return; e.preventDefault(); t.classList.remove("over");
        let d; try { d = JSON.parse(e.dataTransfer.getData("text/plain")); } catch { return; }
        const to = t.classList.contains("gm-tray") ? "tray" : t.dataset.slot; if (String(d.from) === String(to)) return; move(d.w, d.from, to); });
      panel.addEventListener("click", e => {   // click-to-move fallback (touch screens)
        const c = e.target.closest(".gm-chip"), t = target(e);
        if (c && !sel) { sel = { w: c.dataset.w, from: c.dataset.from }; c.classList.add("sel"); return; }
        if (sel && c && c.dataset.w === sel.w) { sel = null; c.classList.remove("sel"); return; }
        if (sel && t) { const to = t.classList.contains("gm-tray") ? "tray" : t.dataset.slot; if (String(sel.from) !== String(to)) move(sel.w, sel.from, to); else { sel = null; render(); } }
      });
      const hov = r => { el.querySelectorAll(".hi").forEach(x => x.classList.remove("hi")); if (r === "" || r == null) return; el.querySelectorAll(`.gm-w[data-r="${r}"], .gm-row[data-r="${r}"]`).forEach(x => x.classList.add("hi")); };
      el.addEventListener("pointerover", e => { const x = e.target.closest(".gm-w[data-r], .gm-row"); hov(x ? x.dataset.r : null); });
      $("#gmSrc").addEventListener("change", e => { S = fresh(e.target.value); render(); });
      $("#gmReset").addEventListener("click", () => { S = fresh(S.src); render(); });
      setPage(gi);
    } catch (e) { el.innerHTML = `<p class="empty">Could not load the word-swap page (${esc(e.message)}).</p>`; glossP = null; }
  })();
}

/* ---------- findings ---------- */
let findingsP = null;
const pubNote = d => `<p class="pub-note">A working page from the project as it stood on ${d}. The current verdicts, the full experiment list and later corrections are on the <a href="?tab=overview">Overview</a>.</p>`;
function loadFindings() {
  return findingsP ??= (async () => {
    const el = $("#findings"); let h;
    try {
      const F = await (await fetch("data/findings.json", { cache: "no-cache" })).json();
      h = renderFindings(F);
    } catch (e) { h = `<p class="empty">No findings file yet (${esc(e.message)}).</p>`; findingsP = null; }
    const P = await plantsReady;
    if (P) {
      let ph; try { ph = renderPlants(P); } catch (e) { ph = `<p class="empty">Could not show the plant table (${esc(e.message)}).</p>`; }
      const k = h.lastIndexOf("<h2>Next</h2>"); h = k >= 0 ? h.slice(0, k) + ph + h.slice(k) : h + ph;
    }
    el.innerHTML = (PUBLIC ? pubNote("30 November") : "") + h;
  })();
}
$("#panelBody").addEventListener("click", e => {
  if (!e.target.closest("a[data-plants]")) return; e.preventDefault();
  if (PUBLIC) { showTab("plants"); return; }
  showTab("findings"); loadFindings().then(() => $("#plants")?.scrollIntoView());
});
function table(cols, rows) {
  return `<table><thead><tr>${cols.map(c => `<th>${esc(c[0])}</th>`).join("")}</tr></thead><tbody>` +
    rows.map(r => `<tr>${cols.map(c => { const v = c[1](r); return `<td class="${typeof v === "number" ? "n" : ""}">${typeof v === "number" ? (c[2] ? c[2](v) : v) : esc(v)}</td>`; }).join("")}</tr>`).join("") + `</tbody></table>`;
}
/* ---------- pattern census (data/census.json from scripts/build_census_site.py) ---------- */
function loadCensus() {
  fetch("data/census.json", { cache: "no-cache" }).then(r => r.json()).then(C => {
    const vb = v => `<span class="vb ${/^FLAG/.test(v) ? "v-ex" : /^candidate/.test(v) ? "v-open" : /^BROKEN/.test(v) ? "v-und" : /^not shown/.test(v) ? "v-nf" : ""}">${esc(v)}</span>`;
    let h = (PUBLIC ? pubNote("3 December") : "") + `<h1>Pattern census</h1><p class="fine" style="border:none;padding:0">Updated ${esc(C.updated)} · ${C.n_new} census rows, ${C.n_earlier} earlier results.</p>` + C.intro.map(p => `<p>${esc(p)}</p>`).join("");
    const levels = [...new Set(C.rows.map(r => r.level))];
    h += `<p class="fine" style="border:none;padding:0">Comparison cell: texts sharing / texts in the class (✓ = the class shares it), then the range of their effects. Classes: Bible prose (10), verse with real line breaks (9), Timm port (5), unfitted dice (avoid / perseverate / drift / two tables), grilles at three settings, FITTED chains (affix pairs, edge glyphs; these only locate an effect), ideal dice (5 each).</p>`;
    h += `<table class="census"><colgroup><col style="width:4.5em"><col><col style="width:15%"><col style="width:20%"><col style="width:24%"></colgroup><thead><tr><th>id</th><th>pattern · null</th><th>Voynich effect</th><th>verdict</th><th>comparison texts</th></tr></thead><tbody>`;
    for (const L of levels) {
      h += `<tr class="lvl"><td colspan="5">${esc(L)}</td></tr>`;
      for (const r of C.rows.filter(r => r.level === L)) {
        const cmp = r.cmp ? C.class_keys.map((k, i) => `<div><span class="cl">${esc(C.classes[i])}</span> ${esc(r.cmp[k])}</div>`).join("")
          : esc([r.earlier.naturals && "naturals: " + r.earlier.naturals, r.earlier.timm && "generators: " + r.earlier.timm, r.earlier.dice && "dice: " + r.earlier.dice].filter(Boolean).join(" · ")) + `<div class="cl">${esc(r.src)}</div>`;
        h += `<tr><td>${esc(r.id)}</td><td>${esc(r.pattern)}<div class="cl">null: ${esc(r.null)}</div></td><td>${esc(r.vms)}</td><td>${vb(r.verdict)}</td><td class="cmp">${cmp}</td></tr>`;
      }
    }
    $("#census").innerHTML = h + `</tbody></table>`;
  }).catch(e => { $("#census").textContent = "Could not load the census: " + e; });
}
/* ---------- hypotheses ledger (data/ledger.json) ---------- */
/* hypothesis review (data/review.json, scripts/build_review.py), shown above the 2026-11-23 ledger */
const RV_CLS = { supported: "v-sup", excluded: "v-ex", disfavoured: "v-dis", param: "v-nf", underpowered: "v-nf", novalid: "v-und", untested: "v-open" };
function renderReview(V) {
  const G = Object.fromEntries(V.grades.map(g => [g.key, g])), badge = k => `<span class="vb ${RV_CLS[k]}">${esc(G[k].label)}</span>`;
  const cite = t => esc(t).replace(/\[(\d+)\]/g, (m, i) => V.rows[i] ? `<abbr title="${esc(V.rows[i].t)} (${esc(V.rows[i].s)})">[${i}]</abbr>` : m);
  let h = `<h1>Hypothesis review</h1><p class="fine" style="border:none;padding:0">${esc(V.date)}. Review only, no new experiments. Each hypothesis cites rows of the Findings tab's list of everything tried (hover a number for its title); all ${Object.keys(V.rows).length} rows are assigned. Where a grade here differs from that list's status, the grade here supersedes it.</p>`;
  h += `<div class="callout">${V.summary.map(p => `<p>${esc(p)}</p>`).join("")}</div>`;
  h += `<h2>Grades</h2><ul class="rv-g">${V.grades.map(g => `<li>${badge(g.key)} ${esc(g.desc)}</li>`).join("")}</ul>`;
  h += `<h2>Overview</h2><div class="standing" style="overflow-x:auto"><table class="ent-t rv-o" style="min-width:720px"><thead><tr><th>leaf</th><th>hypothesis</th><th>grade</th><th class="n">instruments applied</th><th>what limits it</th><th>elasticity</th></tr></thead><tbody>`;
  V.groups.forEach(g => { h += `<tr class="rv-gr"><td colspan="6"><b>${esc(g.id)}. ${esc(g.title)}</b></td></tr>` + V.leaves.filter(l => l.group === g.id).map(l =>
    `<tr><td><a href="#rv-${esc(l.id)}">${esc(l.id)}</a></td><td>${esc(l.name)}</td><td>${badge(l.grade)}</td><td class="n">${l.lines.length}</td><td>${esc(V.limits[l.limit])}</td><td>${esc(l.elasticity)}</td></tr>`).join(""); });
  h += `</tbody></table></div>`;
  h += `<h2>Where more effort pays</h2><p>A ranked menu, for Casey to choose from; nothing here has been started.</p><ol class="rv-m">` + V.menu.map(m =>
    `<li><b>${esc(m.name)}</b> <span class="fine">(${esc(V.limits[m.limit])}; ${m.leaves.map(x => `<a href="#rv-${x}">${x}</a>`).join(", ")})</span><dl><dt>Cost</dt><dd>${cite(m.cost)}</dd><dt>What would move the verdict</dt><dd>${cite(m.moves)}</dd><dt>Track record</dt><dd>${cite(m.track)}</dd><dt>Why this rank</dt><dd>${cite(m.why)}</dd></dl></li>`).join("") + `</ol>`;
  h += `<p><b>Low elasticity (saturated):</b></p><ul>${V.saturated.map(([a, b]) => `<li><b>${esc(a)}.</b> ${cite(b)}</li>`).join("")}</ul>`;
  h += `<h2>Each hypothesis</h2>`;
  V.groups.forEach(g => { h += `<h3>${esc(g.id)}. ${esc(g.title)}</h3><p class="fine" style="border:none;padding:0">${esc(g.desc)}</p>`;
    V.leaves.filter(l => l.group === g.id).forEach(l => { h += `<details class="rv-l" id="rv-${esc(l.id)}"><summary><b>${esc(l.id)}</b> ${esc(l.name)} ${badge(l.grade)}</summary><dl>` +
      (l.lines.length ? `<dt>Instruments applied to the Voynich (${l.lines.length})</dt><dd><ul>${l.lines.map(x => `<li>${cite(x)}</li>`).join("")}</ul></dd>` : "") +
      `<dt>For</dt><dd>${cite(l.for_)}</dd><dt>Against</dt><dd>${cite(l.against)}</dd><dt>Power</dt><dd>${cite(l.power)}</dd><dt>Caveat</dt><dd>${cite(l.caveat)}</dd>` +
      `<dt>${esc(V.limits[l.limit])}: next step</dt><dd>${cite(l.next)} <br><i>Cost:</i> ${esc(l.cost)} <i>Payoff:</i> ${esc(l.payoff)}</dd>` +
      `<dt>Rows</dt><dd class="fine">${[...new Set(l.entries)].sort((a, b) => a - b).map(i => cite(`[${i}]`)).join(" ")}</dd></dl></details>`; }); });
  h += `<h2>Method lessons</h2><ul>${V.lessons.map(x => `<li>${cite(x)}</li>`).join("")}</ul><hr><p class="fine" style="border:none;padding:0">Below: the earlier ledger (2026-11-23), kept for reference; the review above supersedes its verdicts.</p>`;
  return h;
}
/* compact scheme map (data/schemes.json, scripts/build_schemes.py) */
function renderSchemes(S) {
  const badge = (k, lab) => `<span class="vb ${RV_CLS[k] || ""}">${esc(lab)}</span>`;
  let h = `<h1>${esc(S.title)}</h1><p class="fine" style="border:none;padding:0">Updated ${esc(S.updated)}.</p>` + S.intro.map(p => `<p>${esc(p)}</p>`).join("");
  h += `<div class="standing" style="overflow-x:auto"><table class="ent-t rv-o" style="min-width:720px"><thead><tr><th>leaf</th><th>scheme</th><th>how tested</th><th>verdict now</th></tr></thead><tbody>`;
  for (const f of S.families) {
    h += `<tr class="rv-gr"><td colspan="4"><b>${esc(f.family)}</b> <span class="fine">${esc(f.desc)}</span></td></tr>`;
    h += f.leaves.map(l => `<tr><td><a href="#rv-${esc(l.id)}">${esc(l.id)}</a></td><td>${esc(l.name)}</td><td>${esc(l.how)}</td><td>${badge(l.grade, l.label)}${l.was ? ` <span class="fine">(was ${esc(l.was)})</span>` : ""}${l.change ? `<br><span class="fine">${esc(l.change)}</span>` : ""}</td></tr>`).join("");
  }
  h += `<tr class="rv-gr"><td colspan="4"><b>Facts every scheme must explain</b></td></tr>` + S.facts.map(([id, t, g]) => `<tr><td><a href="#rv-${esc(id)}">${esc(id)}</a></td><td colspan="2">${esc(t)}</td><td>${badge(g, S.grades.find(x => x.key === g).label)}</td></tr>`).join("");
  h += `</tbody></table></div><p class="fine" style="border:none;padding:0">Tally: ${Object.entries(S.tally).map(([k, v]) => `${esc(k)} ${v}`).join(" · ")}</p><hr>`;
  return h;
}
function loadLedger() {
  Promise.all([fetch("data/ledger.json", { cache: "no-cache" }).then(r => r.json()), fetch("data/review.json", { cache: "no-cache" }).then(r => r.ok ? r.json() : null).catch(() => null),
    fetch("data/review_update.json", { cache: "no-cache" }).then(r => r.ok ? r.json() : null).catch(() => null),
    fetch("data/schemes.json", { cache: "no-cache" }).then(r => r.ok ? r.json() : null).catch(() => null)]).then(([L, V, U, S]) => {
    const vcls = v => /^Excluded/.test(v) ? "v-ex" : /^Disfavoured/.test(v) ? "v-dis" : /^Untested|^Open|^Unresolved/.test(v) ? "v-open" : /^Undecidable/.test(v) ? "v-und" : /^Not found|^Partly/.test(v) ? "v-nf" : "";
    const badge = v => `<span class="vb ${vcls(v)}">${esc(v)}</span>`;
    let h = `<h1${V ? ' style="font-size:1.3em"' : ""}>Earlier ledger: every possible conclusion, and how each is settled</h1><p class="fine" style="border:none;padding:0">Updated ${esc(L.updated)}.</p>` + L.intro.map(p => `<p>${esc(p)}</p>`).join("");
    h += `<h2>The deciding questions</h2><div class="standing"><table class="ledger-q"><colgroup><col style="width:3em"><col style="width:20%"><col style="width:24%"><col><col style="width:16%"></colgroup><thead><tr><th></th><th>question</th><th>test</th><th>what we have</th><th>verdict</th></tr></thead><tbody>` +
      L.splits.map(s => `<tr><td><b>${esc(s.id)}</b></td><td>${esc(s.q)}</td><td>${esc(s.test)}</td><td>${esc(s.answer)}</td><td>${badge(s.verdict)}</td></tr>`).join("") + `</tbody></table></div>`;
    h += `<h2>Every named theory, as a leaf</h2><div class="standing"><table class="ledger-l"><colgroup><col style="width:24%"><col style="width:16%"><col><col style="width:20%"></colgroup><thead><tr><th>theory</th><th>predicts</th><th>evidence</th><th>verdict</th></tr></thead><tbody>` +
      L.leaves.map(r => `<tr><td>${esc(r[0])}</td><td>${esc(r[1])}</td><td>${esc(r[2])}</td><td>${badge(r[3])}</td></tr>`).join("") + `</tbody></table></div>`;
    if (L.unicity) h += `<h2>How much text each key needs (Shannon unicity)</h2><p>${esc(L.unicity_intro)}</p><div class="standing"><table class="ledger-u"><thead><tr><th>key</th><th>key size, bits</th><th>scope</th><th>text ÷ text needed</th></tr></thead><tbody>` +
      L.unicity.map(u => `<tr><td>${esc(u.key)}</td><td>${esc(u.bits)}</td><td>${esc(u.scope)}</td><td>${esc(u.nu)}${u.flag === "enough text" ? "" : `<br><span class="vb ${u.flag === "undecidable" ? "v-und" : "v-open"}">${esc(u.flag)}</span>`}</td></tr>`).join("") +
      `</tbody></table></div><p>${esc(L.unicity_note)}</p>`;
    h += `<h2>Programme, in order of decisive value</h2><ol>${L.programme.map(p => `<li>${esc(p)}</li>`).join("")}</ol><h2>Limits</h2><ul>${L.limits.map(p => `<li>${esc(p)}</li>`).join("")}</ul>`;
    const up = U && U.updates.length ? U.updates.map(u => `<section class="rv-up">${u.html}<p class="fine" style="border:none;padding:0">Source: ${esc(u.file)}. This update supersedes the grades below where they differ.</p></section>`).join("") + "<hr>" : "";
    $("#ledger").innerHTML = (S ? renderSchemes(S) : "") + up + (V ? renderReview(V) : "") + h;
  }).catch(e => { $("#ledger").textContent = "Could not load the ledger: " + e; });
}
/* everything tried: inventory of all experiments (reports/tried_inventory.json via scripts/build_findings.py) */
const TRIED_ST = ["positive", "partial", "negative", "inconclusive", "void", "descriptive", "built"];
function renderTried(T) {
  const n = {}; T.rows.forEach(r => { n[r.theme] ??= {}; n[r.theme][r.status] = (n[r.theme][r.status] || 0) + 1; });
  const tot = {}; T.rows.forEach(r => tot[r.status] = (tot[r.status] || 0) + 1);
  let h = `<h2 id="tried">Everything we have tried</h2><p>${esc(T.intro)}</p>`;
  h += `<div class="ctl tried-f" role="group" aria-label="Filter by status"><b>show:</b> <button class="eb" data-tst="all" aria-pressed="true">all ${T.rows.length}</button>` +
    TRIED_ST.map(s => `<button class="eb" data-tst="${s}" aria-pressed="false"><span class="tst tst-${s}">${s}</span> ${tot[s] || 0}</button>`).join("") + `</div>`;
  h += `<div class="standing" style="overflow-x:auto"><table class="ent-t tried-m" style="min-width:820px"><thead><tr><th>theme</th>${TRIED_ST.map(s => `<th class="n">${s}</th>`).join("")}<th class="n">total</th></tr></thead><tbody>` +
    T.themes.map(t => `<tr><td><a href="#tried-${T.themes.indexOf(t)}">${esc(t)}</a></td>${TRIED_ST.map(s => `<td class="n">${n[t]?.[s] || ""}</td>`).join("")}<td class="n">${Object.values(n[t] || {}).reduce((a, b) => a + b, 0)}</td></tr>`).join("") + `</tbody></table></div>`;
  T.themes.forEach((t, i) => {
    const R = T.rows.filter(r => r.theme === t);
    h += `<details class="tried-t" id="tried-${i}"><summary>${esc(t)} <span class="fine">(${R.length})</span></summary><p class="tried-s">${esc(T.summary[t] || "")}</p>` +
      `<ol class="tried-l">` + R.map(r => `<li class="tried-i" data-st="${r.status}"><div class="tried-h"><span class="tst tst-${r.status}">${esc(r.status)}</span> <b>${esc(r.title)}</b> <span class="tried-d">${esc(r.date)} · ${esc(r.kind)}</span></div>` +
        `<div class="tried-o">${esc(r.outcome)}</div><div class="tried-q">${esc(r.question)} ${esc(r.method)} <span class="tried-src">${esc(r.source)}</span></div></li>`).join("") + `</ol></details>`;
  });
  return h;
}
function renderFindings(F) {
  const f2 = v => v.toFixed(2), pc = v => (100 * v).toFixed(1) + "%";
  let h = `<h1>Findings</h1><p class="fine" style="border:none;padding:0">Updated ${esc(F.updated)}. Everything here can be reproduced from the scripts in the repo; nothing on this page is a decipherment.</p>`;
  if (F.headline) h += `<div class="callout">${F.headline.map(esc).join("<br>")}</div>`;
  if (F.standing) h += `<h2>Where we stand</h2><p>${esc(F.standing.intro)}</p><div class="standing">` + table([["hypothesis", r => r[0]], ["status", r => r[1]], ["evidence", r => r[2]]], F.standing.rows) + `</div>` +
    `<ul>${F.standing.verdict.map(v => `<li>${esc(v)}</li>`).join("")}</ul>`;
  if (F.tried) h += renderTried(F.tried);
  if (F.baseline) {
    h += `<h2>1. Known statistics, reproduced</h2><p>${esc(F.baseline.caption)}</p>`;
    h += table([["text", r => r.name], ["tokens", r => r.tokens], ["types", r => r.types], ["Zipf slope", r => r.zipf_slope, f2], ["mean word len", r => r.mean_len_tok, f2],
      ["h1", r => r.h1, f2], ["h2 (conditional)", r => r.h2, f2], ["h3", r => r.h3, f2]], F.baseline.rows);
  }
  if (F.glyphs) {
    h += `<h3>Is that an artefact of the EVA alphabet?</h3><p>${esc(F.glyphs.caption)}</p>` +
      table([["inventory", r => r.name], ["symbols", r => r.alphabet], ["h1", r => r.h1, f2], ["h2", r => r.h2, f2], ["h3", r => r.h3, f2]], F.glyphs.rows) +
      `<div class="callout">${esc(F.glyphs.verdict)}</div>`;
  }
  if (F.lines) {
    h += `<h3>The line is a unit</h3><p>${esc(F.lines.caption)}</p>` +
      table([["text", r => r.name], ["line start vs middle (first glyph)", r => r.start, v => v.toFixed(3)], ["line end vs middle (last glyph)", r => r.end, v => v.toFixed(3)]], F.lines.rows) +
      `<div class="callout">${esc(F.lines.verdict)}</div>`;
  }
  if (F.longrange) {
    h += `<h2>Long-range structure</h2><p>${esc(F.longrange.caption)}</p>` +
      table([["corpus", r => r.name], ["best n-gram bpc", r => r.ng, v => v.toFixed(3)], ["n", r => r.n], ["transformer bpc", r => r.tf, v => v.toFixed(3)], ["G", r => r.G, v => (v >= 0 ? "+" : "") + v.toFixed(3)]], F.longrange.rows) +
      `<ul>${F.longrange.verdict.map(v => `<li>${esc(v)}</li>`).join("")}</ul>`;
  }
  if (F.ablation) {
    h += `<h3>How much context helps</h3><p>Held-out bits per character for the same transformer given 4 to 256 characters of context. Lower is better.</p>` +
      table([["corpus", r => r.name], ["4", r => r.c4, v => v.toFixed(3)], ["8", r => r.c8, v => v.toFixed(3)], ["16", r => r.c16, v => v.toFixed(3)], ["64", r => r.c64, v => v.toFixed(3)], ["256", r => r.c256, v => v.toFixed(3)]], F.ablation.rows) +
      `<p>Drift along the line: how different word starts are in the first and last fifth of a line (middle words only; a shuffle gives about 0.0015), and mean word length at each end.</p>` +
      table([["text", r => r.name + (r.name === "Italian" ? " (verse)" : "")], ["divergence", r => r.j, v => v.toFixed(4)], ["shuffled", r => r.null, v => v.toFixed(4)], ["word length, start of line", r => r.l0, f2], ["end of line", r => r.l4, f2]], F.ablation.gradient);
  }
  if (F.wordorder) {
    h += `<h2>Word order</h2><p>${esc(F.wordorder.caption)}</p>` +
      table([["corpus", r => r.name], ["bits/word lost by shuffling", r => r.D, v => (v >= 0 ? "+" : "") + v.toFixed(3)], ["± σ", r => r.s, v => v.toFixed(3)], ["shuffle C (between lines)", r => r.C == null ? "–" : r.C, v => (v >= 0 ? "+" : "") + v.toFixed(3)]], F.wordorder.rows) +
      `<ul>${F.wordorder.verdict.map(v => `<li>${esc(v)}</li>`).join("")}</ul>`;
  }
  if (F.compress) {
    const X = F.compress, f3 = v => v.toFixed(3);
    h += `<h2>Compression</h2><p>${esc(X.caption)}</p>` +
      table([["corpus", r => r.name], ["single glyphs", r => r.uni, f3], ["bigram", r => r.bigram, f3], ["best n-gram", r => r.kn, f3], ["bzip2", r => r.bz, f3], ["16-state model", r => r.h16, f3], ["transformer", r => r.tf, f3], ["bigram share", r => r.cb, v => v.toFixed(2)]], X.rows) +
      `<ul>${X.verdict.map(v => `<li>${esc(v)}</li>`).join("")}</ul>`;
  }
  if (F.shootout) {
    const S = F.shootout;
    h += `<h2>Generator shootout</h2><p>${esc(S.caption)}</p><table class="wide"><thead><tr><th>generator</th><th>score</th>${S.cols.map(c => `<th>${esc(c)}</th>`).join("")}</tr></thead><tbody>` +
      `<tr><td><b>held-out Voynich</b></td><td></td>${S.ref.map(v => `<td class="n"><b>${v.toFixed(3)}</b></td>`).join("")}</tr>` +
      S.rows.map(r => `<tr><td>${esc(r.name)}</td><td class="n">${r.score}/12</td>${r.vals.map((v, i) => `<td class="n${r.ok[i] ? "" : " err"}">${v.toFixed(3)}</td>`).join("")}</tr>`).join("") +
      `</tbody></table><p class="fine" style="border:none;padding:0">Highlighted cells fall outside tolerance.</p><ul>${S.verdict.map(v => `<li>${esc(v)}</li>`).join("")}</ul>`;
  }
  if (F.ocr) {
    const o = F.ocr;
    h += `<h2>2. Machine transliteration (HTR)</h2><p>${esc(o.caption)}</p><div class="tiles">` +
      o.tiles.map(t => `<div class="tile"><div class="k">${esc(t.v)}</div><div class="lbl">${esc(t.l)}</div></div>`).join("") + `</div>`;
    if (o.by_freq) h += `<h3>Does it read the pixels or its prior?</h3><p>${esc(o.by_freq_caption)}</p>` +
      table([["ZL corpus frequency of word", r => r.band], ["words", r => r.n], ["glyph accuracy", r => r.acc, pc]], o.by_freq);
    if (o.notes) h += `<ul>${o.notes.map(n => `<li>${esc(n)}</li>`).join("")}</ul>`;
    if (o.samples) h += `<h3>Held-out samples</h3><div class="samples">` + o.samples.map(s =>
      `<div class="s"><img loading="lazy" src="${esc(s.img)}" alt=""><code>ZL : ${esc(s.ref)}\nOCR: ${esc(s.hyp)}${s.it ? "\nTak: " + esc(s.it) : ""}</code></div>`).join("") + `</div>`;
  }
  for (const S of F.sections || []) {
    h += `<h2>${esc(S.title)}</h2>` + (S.caption ? `<p>${esc(S.caption)}</p>` : "");
    if (S.cols && S.rows) h += table(S.cols.map((c, i) => [c, r => r[i]]), S.rows);
    if (S.verdict) h += `<ul>${S.verdict.map(v => `<li>${esc(v)}</li>`).join("")}</ul>`;
  }
  if (F.next) h += `<h2>Next</h2><ul>${F.next.map(n => `<li>${esc(n)}</li>`).join("")}</ul>`;
  return h;
}

/* ---------- collaborators: GPT and Gemini summarise their own differential findings (data/collab.json, scripts/build_collab.py) ---------- */
async function loadCollab(name) {
  const el = $("#collab-" + name);
  try {
    const C = await (await fetch("data/collab.json", { cache: "no-cache" })).json(); const a = C.agents.find(x => x.name === name);
    let h = `<h1>${esc(a.label)}: differential findings</h1><p>Written by ${esc(a.label)} itself: what it found that differs from, adds to, or contradicts the lead's (Claude's) results. Unedited; the lead's checks of its claims are in Notes.</p>`;
    h += `<p class="meta">Source: <code>reports/${esc(name)}_differential.md</code> on <code>collab/${esc(name)}</code> · ${esc(a.source)}${a.commit ? " · commit " + esc(a.commit) + " · " + esc(a.date) : ""} · page built ${esc(C.built)}</p>`;
    h += a.markdown.trim() ? md(a.markdown.replace(/^# .*\n/, "")) : `<p class="empty">No summary posted yet.</p>`;
    el.innerHTML = h;
  } catch (e) { el.innerHTML = `<p class="empty">Could not load data/collab.json.</p>`; }
}
/* ---------- notes (small markdown renderer) ---------- */
async function loadNotes() {
  const el = $("#notes");
  try { el.innerHTML = md(await (await fetch("api/notes", { cache: "no-cache" })).text()); }
  catch (e) { el.innerHTML = `<p class="empty">Could not load NOTES.md.</p>`; }
}
function inline(s) {
  return esc(s).replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>").replace(/(^|\W)\*([^*]+)\*/g, "$1<i>$2</i>")
    .replace(/\[([^\]]+)\]\((https?:[^)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
}
function md(src) {
  const L = src.split("\n"); let h = "", i = 0;
  while (i < L.length) {
    const l = L[i];
    if (/^#{1,4} /.test(l)) { const n = l.match(/^#+/)[0].length; h += `<h${n}>${inline(l.slice(n + 1))}</h${n}>`; i++; }
    else if (/^\s*\|/.test(l)) {
      const rows = []; while (i < L.length && /^\s*\|/.test(L[i])) rows.push(L[i++]);
      const cells = r => r.trim().replace(/^\||\|$/g, "").split("|").map(c => c.trim());
      h += "<table><thead><tr>" + cells(rows[0]).map(c => `<th>${inline(c)}</th>`).join("") + "</tr></thead><tbody>" +
        rows.slice(2).map(r => "<tr>" + cells(r).map(c => `<td>${inline(c)}</td>`).join("") + "</tr>").join("") + "</tbody></table>";
    }
    else if (/^\s*[-*] /.test(l) || /^\s*\d+\. /.test(l)) {
      const ol = /^\s*\d+\. /.test(l); let items = [];
      while (i < L.length && (/^\s*([-*]|\d+\.) /.test(L[i]) || (/^\s{2,}\S/.test(L[i]) && items.length))) {
        if (/^\s*([-*]|\d+\.) /.test(L[i])) items.push(L[i].replace(/^\s*([-*]|\d+\.) /, "")); else items[items.length - 1] += " " + L[i].trim(); i++;
      }
      h += `<${ol ? "ol" : "ul"}>` + items.map(x => `<li>${inline(x)}</li>`).join("") + `</${ol ? "ol" : "ul"}>`;
    }
    else if (!l.trim()) i++;
    else { let p = []; while (i < L.length && L[i].trim() && !/^(#|\s*\||\s*[-*] |\s*\d+\. )/.test(L[i])) p.push(L[i++]); h += `<p>${inline(p.join(" "))}</p>`; }
  }
  return h;
}

/* ---------- page order: binding, or grouped by scribe with sheets in the proposed order (Casey 2026-12-17; data/sheets.json "viewer") ---------- */
async function loadOrder() {
  if (ST.seq) return true;
  try {
    const V = (await (await fetch("data/sheets.json", { cache: "no-cache" })).json()).viewer;
    const byI = Object.fromEntries(ST.bind.map(p => [p.i, p]));
    ST.ord = Object.fromEntries(V.pages.map(v => [v.i, v])); ST.seq = V.pages.map(v => byI[v.i]).filter(Boolean); return true;
  } catch { return false; }
}
$("#orderSel").onchange = async e => {
  const want = e.target.value, here = cur()?.i;
  if (want === "sheets" && !(await loadOrder())) { e.target.value = "bind"; return; }
  ST.order = want; store.set("voy.order", want); ST.pages = want === "sheets" ? ST.seq : ST.bind;
  slider.max = ST.pages.length - 1; buildStrip(); ST.i = -1; go(Math.max(0, ST.pages.findIndex(p => p.i === here)), { noHash: true });
};

/* ---------- boot ---------- */
(async function boot() {
  ST.bind = ST.pages = await (await fetch("data/pages.json", { cache: "no-cache" })).json();
  ST.order = new URLSearchParams(location.search).get("order") || store.get("voy.order", "bind"); if (!["bind", "sheets"].includes(ST.order)) ST.order = "bind";
  if (ST.order === "sheets" && !(await loadOrder())) ST.order = "bind";
  if (ST.order === "sheets") ST.pages = ST.seq;
  $("#orderSel").value = ST.order;
  slider.max = ST.pages.length - 1; buildStrip();
  ST.src = store.get("voy.src", "zl");
  document.querySelectorAll("#srcSeg button").forEach(x => x.classList.toggle("on", x.dataset.src === ST.src));
  if (store.get("voy.panel", window.innerWidth > 820 ? "1" : "0") === "0") $("#panel").hidden = true;
  const hsh = decodeURIComponent(location.hash.slice(1)).toLowerCase();
  let k = -1;
  if (/^p\d+$/.test(hsh)) k = ST.pages.findIndex(p => p.i === +hsh.slice(1));
  else if (hsh) k = findFolio(hsh);
  if (k < 0) { const pi = store.get("voy.pageI", null); k = pi != null ? ST.pages.findIndex(p => p.i === +pi) : -1; }
  if (k < 0) k = +store.get("voy.page", "2") || 2;
  ST.i = -1; go(k, { noHash: !hsh });
  showTab(new URLSearchParams(location.search).get("tab") || store.get(PUBLIC ? "voy.pub.tab" : "voy.tab", HOME));
})();

/* ---------- word map: how word types fit together (data/wordmap.json from scripts/word_structure.py) ---------- */
let wmP = null;
const WM_COL = ["#c2410c", "#2563eb", "#059669", "#9333ea", "#ca8a04", "#db2777", "#0891b2", "#8a8a8a"];
function loadWordmap() {
  return wmP ??= (async () => {
    const el = $("#wordmap");
    try {
      const W = await (await fetch("data/wordmap.json", { cache: "no-cache" })).json();
      const cls = { end: ["-y", "-dy", "-edy", "-ey", "-aiin/-ain", "-ol/-or", "-al/-ar", "other"], pre: ["qo-", "o-", "ch-", "sh-", "d-", "y-", "other"] };
      let mode = "end";
      const T1 = W.T1, T2 = W.T2, T3 = W.T3.VMS;
      let h = `<h1>How the words fit together</h1>
<p>Each dot is one of the ${W.nodes.length} commonest word types in our own reading of the text (${W.n_tokens.toLocaleString()} words, ${W.n_types.toLocaleString()} different types), sized by how often it occurs. A line joins two words that differ by a single glyph (one added, dropped or swapped). Words that share many neighbours are pulled together. Tap or hover a word to see its neighbours. The buttons switch to the same map, built the same way, for five comparison texts.</p>
<div class="wm-ctl" role="group" aria-label="Text">${["Voynich", ...Object.keys(W.langs || {})].map((k, j) => `<button data-l="${esc(k)}" aria-pressed="${j === 0}">${esc(k)}</button>`).join("")}</div>
<div class="wm-ctl" role="group" aria-label="Words shown" id="wmScope"><button data-s="top" aria-pressed="true">Commonest 400</button><button data-s="all" aria-pressed="false">All word types</button></div>
<div class="wm-ctl" role="group" aria-label="Colour by"><button data-m="end" aria-pressed="true">Colour by ending</button><button data-m="pre" aria-pressed="false">Colour by beginning</button></div>
<p class="fine" id="wmNote" style="border:none;padding:0;margin:4px 0"></p>
<div class="wm-key" id="wmKey"></div>
<div class="wm-wrap"><div class="wm-info" id="wmInfo">${W.nodes.length} words, ${W.edges.length.toLocaleString()} one-glyph links. Every word is linked to the rest: there are no islands.</div><canvas id="wmCan" style="display:none;width:100%;touch-action:manipulation;cursor:crosshair"></canvas><svg id="wmSvg" viewBox="0 0 1000 720" role="img" aria-label="Network of the commonest Voynich words, linked when one glyph apart"></svg></div>
<h2>What the map shows</h2>
<ul><li><b>One connected web.</b> All ${W.nodes.length} common words join into a single network through one-glyph steps (${W.edges.length.toLocaleString()} links). The 400 commonest words of natural languages do not: in Latin only 121 join the largest network and 158 have no one-letter neighbour at all (Italian 167 and 121, German 215 and 131, with 350–600 links).</li>
<li><b>Both ends organise it.</b> Linked words tend to share an ending (assortativity 0.61) and, nearly as strongly, a beginning (0.52; 0 would mean fully mixed). Switch the colouring to see both: regions of -dy/-edy words, of -aiin/-ain, of -ol/-or/-al/-ar, and within them bands of qo-, o-, ch- and sh- words. A word's neighbours are mostly the same word with one slot changed.</li></ul>
<h2>Beginnings × endings: which combinations are used</h2>
<p>Token counts for each beginning (row) and ending (column). Every beginning occurs with every ending: there is no empty cell. The rules that make gaps act on the core, as below.</p>`;
      const g = W.grid, mx = Math.max(...g.n.flat());
      h += `<table class="grid"><thead><tr><th></th>${g.suf.map(s => `<th>${s === "-" ? "(none)" : "-" + esc(s)}</th>`).join("")}</tr></thead><tbody>` +
        g.pre.map((p, i) => `<tr><th>${p === "-" ? "(none)" : esc(p) + "-"}</th>${g.n[i].map(v => v ? `<td style="background:color-mix(in srgb, var(--acc) ${Math.round(8 + 70 * Math.sqrt(v / mx))}%, transparent)">${v}</td>` : `<td class="gap">0</td>`).join("")}</tr>`).join("") + `</tbody></table>`;
      if (W.islands) {
        const I = W.islands, pc = v => Math.round(100 * v) + "%";
        h += `<h2>Are there islands?</h2><p>Extending the network to every word type that occurs at least twice: how many words are joined into one web by one-glyph steps, and how many stand alone?</p>
<table><thead><tr><th>Text (35,000 words)</th><th>repeated word types</th><th>in the main web</th><th>share of running text in it</th><th>isolated words</th><th>separate islands</th></tr></thead><tbody>` +
          Object.entries(I).map(([k, r]) => `<tr><td>${esc(k)}</td><td class="n">${r.types.toLocaleString()}</td><td class="n">${pc(r.giant / r.types)}</td><td class="n">${pc(r.giant_tok)}</td><td class="n">${r.isolated.toLocaleString()}</td><td class="n">${r.islands.toLocaleString()}</td></tr>`).join("") + `</tbody></table>
<p>The Voynich vocabulary has almost no islands. Nearly every repeated word can be reached from every other by changing one glyph at a time. The ${I.Voynich.isolated} loners are rare forms such as <code>${I.Voynich.iso_words.slice(0, 6).map(esc).join("</code>, <code>")}</code>. In the European languages most words stand alone or in small families (pater, patris, patrem), because related words differ by more than one letter and unrelated words rarely happen to be one letter apart. A letter-for-letter cipher keeps those one-letter links exactly, so enciphering Latin, Italian or German this way would keep their islands. Of about 125 texts we measured, only Vietnamese and Chinese pinyin written syllable by syllable came this close, and both fail other tests.</p>`;
      }
      h += `<h2>Gaps: words the alphabet allows but the text never writes</h2>
<p>Cutting every word into beginning + core + ending (9 beginnings, the 40 commonest cores, 21 endings) gives ${T3.combos.toLocaleString()} possible combinations. The text uses ${T3.used.toLocaleString()} of them (${Math.round(100 * T3.share_used)}%). Of the ${T3.expected_ge5.toLocaleString()} combinations that should each appear at least 5 times if the three parts were chosen independently, ${T3.expected_ge5_absent.toLocaleString()} never appear.</p>
<p>The gaps are not random holes. They follow rules. The most-expected missing words are <code>${T3.top_absent.slice(0, 12).map(x => esc(x[0])).join("</code>, <code>")}</code>. For example, a gallows (k, t) is almost never followed straight by -dy, -r or -in. In our reading, <code>kdy</code> occurs 7 times against 1,203 for <code>kedy</code>/<code>keedy</code>, <code>kr</code> 2 times, and <code>kin</code> 2 times against 1,433 for <code>kain</code>/<code>kaiin</code>. A glyph such as e or a always sits between. So the word space is far from uniform. It is a small set of slots, with firm rules about which pieces may touch.</p>
<h2>Two tests of how the parts behave</h2>
<p><b>Are the beginnings and endings keys that shift the middle of the word?</b> If they were (say, o- = 2 and -dy = 5, so roll the core back 10), the middle glyphs of words with different beginning/ending pairs would be the same alphabet in a different order. Measured against plain Latin and against Latin enciphered that way, the Voynich text behaves like plain Latin: the ratio is ${T2.VMS[0].toFixed(1)} for the Voynich text, ${T2.Latin[0].toFixed(1)} for plain Latin, and ${T2.Latin_shifted[0].toFixed(1)} for shifted Latin. No sign of a key-driven shift.</p>
<p><b>Do the zodiac figure labels count?</b> If each sign's 30 labels were numbered by a small varying part, such as the number of i-strokes, that part would rise or fall around the ring. It does not: i-strokes p = ${T1.i_count.p.toFixed(2)}, e-count p = ${T1.e_count.p.toFixed(2)}, though the test would catch such a counter every time (power ${T1.i_count.power.toFixed(2)}). Label length did trend (p = ${T1.length.p.toFixed(4)}), but mostly because outer-ring labels are longer than inner-ring ones. Within a single ring the trend is weak (p = 0.015, checked after the fact).</p>`;
      el.innerHTML = h;
      const svg = $("#wmSvg"), info = $("#wmInfo"), note = $("#wmNote"), NS = "http://www.w3.org/2000/svg";
      let D = W, C0 = cls, N, nb, lines, dots, labs, lang = "Voynich";
      const X = n => 20 + n.x * 960, Y = n => 20 + n.y * 680;
      const summary = () => `${N.length} words, ${D.edges.length.toLocaleString()} one-${lang === "Voynich" ? "glyph" : "letter"} links. ` +
        (D.isolated === 0 && D.giant === N.length ? "Every word is linked to the rest: there are no islands." : `${D.giant} words join the largest network; ${D.isolated} have no neighbour at all.`);
      const draw = () => {
        svg.innerHTML = ""; N = D.nodes; nb = N.map(() => []); D.edges.forEach(([a, b]) => { nb[a].push(b); nb[b].push(a); });
        lines = D.edges.map(([a, b]) => { const l = document.createElementNS(NS, "line"); l.setAttribute("x1", X(N[a])); l.setAttribute("y1", Y(N[a])); l.setAttribute("x2", X(N[b])); l.setAttribute("y2", Y(N[b])); svg.appendChild(l); return l; });
        const sc = Math.sqrt(Math.max(...N.map(n => n.n)) / Math.max(...W.nodes.map(n => n.n)));
        dots = N.map((n, i) => { const c = document.createElementNS(NS, "circle"); c.setAttribute("cx", X(n)); c.setAttribute("cy", Y(n)); c.setAttribute("r", (2.2 + Math.sqrt(n.n) / 4.5 / sc).toFixed(1)); c.dataset.i = i; svg.appendChild(c); return c; });
        labs = N.map((n, i) => { if (i >= 70) return null; const t = document.createElementNS(NS, "text"); t.setAttribute("x", X(n) + 5); t.setAttribute("y", Y(n) - 4); t.textContent = n.w; svg.appendChild(t); return t; });
        svg.setAttribute("aria-label", `Network of the commonest ${lang} words, linked when one ${lang === "Voynich" ? "glyph" : "letter"} apart`);
        info.innerHTML = summary();
        note.textContent = lang === "Voynich" ? "" : `${lang}: the 400 commonest of ${D.n_types.toLocaleString()} word types in the first ${D.n_tokens.toLocaleString()} words, built the same way as the Voynich map. Colours here are the word's last or first letter.` +
          (lang.startsWith("Chinese") ? " Written one syllable per word, so it has only a few hundred types and nearly all are one letter apart." : "");
        paint();
      };
      const paint = () => {
        const C = C0[mode]; dots.forEach((d, i) => d.setAttribute("fill", WM_COL[Math.max(0, C.indexOf(N[i][mode]))] ?? WM_COL[7]));
        $("#wmKey").innerHTML = C.map((c, k) => `<span><i style="background:${WM_COL[k]}"></i>${esc(c)}</span>`).join("");
      };
      const focus = i => {
        const set = new Set(i == null ? [] : [i, ...nb[i]]);
        dots.forEach((d, k) => d.classList.toggle("dim", i != null && !set.has(k)));
        labs.forEach((t, k) => t && t.classList.toggle("dim", i != null && !set.has(k)));
        lines.forEach((l, k) => { const [a, b] = D.edges[k]; l.classList.toggle("hi", i != null && (a === i || b === i)); });
        info.innerHTML = i == null ? summary() :
          `<b>${esc(N[i].w)}</b> · ${N[i].n.toLocaleString()} times · ${nb[i].length} neighbours<br><span style="color:var(--mut)">${nb[i].sort((a, b) => N[b].n - N[a].n).slice(0, 14).map(k => esc(N[k].w)).join(", ")}</span>`;
      };
      svg.addEventListener("pointerover", e => { const c = e.target.closest("circle"); if (c) focus(+c.dataset.i); });
      svg.addEventListener("pointerleave", () => focus(null));
      svg.addEventListener("click", e => { const c = e.target.closest("circle"); focus(c ? +c.dataset.i : null); });
      el.querySelectorAll(".wm-ctl button[data-m]").forEach(b => b.onclick = () => { mode = b.dataset.m; el.querySelectorAll(".wm-ctl button[data-m]").forEach(x => x.setAttribute("aria-pressed", x === b)); paint(); if (can.style.display === "block" && A) { $("#wmKey").innerHTML = C0[mode].map((c, k) => `<span><i style="background:${WM_COL[k]}"></i>${esc(c)}</span>`).join(""); renderAll(); } });
      el.querySelectorAll(".wm-ctl button[data-l]").forEach(b => b.onclick = () => {
        lang = b.dataset.l; D = lang === "Voynich" ? W : W.langs[lang]; C0 = lang === "Voynich" ? cls : D.cls;
        el.querySelectorAll(".wm-ctl button[data-l]").forEach(x => x.setAttribute("aria-pressed", x === b)); showScope();
      });
      const can = $("#wmCan"), scopeEl = $("#wmScope"); let scope = "top", A = null, Ai = null;
      const showScope = () => {
        const all = scope === "all" && lang === "Voynich";
        scopeEl.style.display = lang !== "Voynich" ? "none" : ""; svg.style.display = all ? "none" : ""; can.style.display = all ? "block" : "none";
        if (!all) { draw(); return; }
        drawAll();
      };
      const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
      let hot = null;
      const allSummary = () => `All ${A.nodes.length.toLocaleString()} word types (${A.n_tokens.toLocaleString()} words), ${A.edges.length.toLocaleString()} one-glyph links. ` +
        `${A.giant.toLocaleString()} types (${Math.round(100 * A.giant / A.nodes.length)}%, carrying ${Math.round(100 * A.giant_tok)}% of the running text) join one web; ` +
        `${A.isolated.toLocaleString()} stand alone and ${A.islands} small islands exist. Hover or tap a dot.`;
      const renderAll = () => {
        const w = can.clientWidth || 1000, h = Math.round(w * 0.72), dpr = window.devicePixelRatio || 1;
        if (can.width !== Math.round(w * dpr)) { can.width = Math.round(w * dpr); can.height = Math.round(h * dpr); can.style.height = h + "px"; }
        const g = can.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
        const px = n => 12 + n[2] * (w - 24), py = n => 12 + n[3] * (h - 24), N = A.nodes, C = C0[mode];
        const nbset = hot == null ? null : new Set([hot, ...Ai[hot]]);
        g.lineWidth = 0.5; g.strokeStyle = css("--line"); g.globalAlpha = hot == null ? 0.55 : 0.15; g.beginPath();
        for (const [a, b] of A.edges) { g.moveTo(px(N[a]), py(N[a])); g.lineTo(px(N[b]), py(N[b])); } g.stroke();
        if (hot != null) { g.globalAlpha = 1; g.lineWidth = 1.2; g.strokeStyle = css("--ink"); g.beginPath(); for (const b of Ai[hot]) { g.moveTo(px(N[hot]), py(N[hot])); g.lineTo(px(N[b]), py(N[b])); } g.stroke(); }
        for (let i = N.length - 1; i >= 0; i--) {
          const n = N[i]; g.globalAlpha = nbset && !nbset.has(i) ? 0.12 : 0.9;
          g.fillStyle = WM_COL[Math.max(0, C.indexOf(n[mode === "end" ? 4 : 5]))] ?? WM_COL[7];
          g.beginPath(); g.arc(px(n), py(n), 0.9 + Math.sqrt(n[1]) / 5, 0, 6.2832); g.fill();
        }
        g.globalAlpha = 1; g.font = "10px ui-monospace,SFMono-Regular,Menlo,monospace"; g.lineWidth = 2.5; g.strokeStyle = css("--card"); g.fillStyle = css("--ink");
        const lab = hot == null ? N.slice(0, 40).map((_, i) => i) : [hot, ...Ai[hot].slice(0, 12)];
        for (const i of lab) { const n = N[i]; g.strokeText(n[0], px(n) + 4, py(n) - 3); g.fillText(n[0], px(n) + 4, py(n) - 3); }
        A._px = px; A._py = py;
      };
      const drawAll = async () => {
        if (!A) {
          info.textContent = "Loading all word types…";
          try { A = await (await fetch("data/wordmap_all.json", { cache: "no-cache" })).json(); }
          catch (e) { info.textContent = `Could not load the full map (${e.message}).`; return; }
          Ai = A.nodes.map(() => []); A.edges.forEach(([a, b]) => { Ai[a].push(b); Ai[b].push(a); });
          Ai.forEach(l => l.sort((a, b) => A.nodes[b][1] - A.nodes[a][1]));
        }
        hot = null; info.innerHTML = allSummary(); note.textContent = "Every word type in our reading, including the thousands that occur once. Lines are drawn faintly; dot area grows with frequency. The 40 commonest are labelled.";
        $("#wmKey").innerHTML = C0[mode].map((c, k) => `<span><i style="background:${WM_COL[k]}"></i>${esc(c)}</span>`).join(""); renderAll();
      };
      const pick = e => {
        const r = can.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top; let best = null, bd = 64;
        A.nodes.forEach((n, i) => { const d = (A._px(n) - x) ** 2 + (A._py(n) - y) ** 2; if (d < bd) { bd = d; best = i; } }); return best;
      };
      const hover = i => {
        if (i === hot) return; hot = i; renderAll();
        info.innerHTML = i == null ? allSummary() : `<b>${esc(A.nodes[i][0])}</b> · ${A.nodes[i][1].toLocaleString()} time${A.nodes[i][1] === 1 ? "" : "s"} · ${Ai[i].length} neighbour${Ai[i].length === 1 ? "" : "s"}<br><span style="color:var(--mut)">${Ai[i].length ? Ai[i].slice(0, 14).map(k => esc(A.nodes[k][0])).join(", ") : "no word in the text is one glyph away"}</span>`;
      };
      can.addEventListener("pointermove", e => { if (A) hover(pick(e)); });
      can.addEventListener("pointerleave", () => { if (A) hover(null); });
      can.addEventListener("click", e => { if (A) hover(pick(e)); });
      window.addEventListener("resize", () => { if (can.style.display === "block" && A) renderAll(); });
      scopeEl.querySelectorAll("button").forEach(b => b.onclick = () => { scope = b.dataset.s; scopeEl.querySelectorAll("button").forEach(x => x.setAttribute("aria-pressed", x === b)); showScope(); });
      draw();
    } catch (e) { el.innerHTML = `<p class="empty">Could not load the word map (${esc(e.message)}).</p>`; wmP = null; }
  })();
}

/* ---------- entropy budget (data/entropy.json, built by scripts/entropy_budget.py) ---------- */
const ENT = { data: null, zoom: false };
const EGRP = { glyph: "var(--e1)", lex: "var(--e2)", ctx: "var(--e3)", layout: "var(--e4)", unnamed: "var(--e0)" };
const ELEAF = { "learnable, unnamed (transformer)": "var(--e5)", "transcriber disagreement": "var(--e7)", "not predicted by any model we have": "var(--e0)" };
const kb = v => v >= 9950 ? Math.round(v / 1000).toLocaleString() + "k" : v >= 1000 ? (v / 1000).toFixed(1) + "k" : Math.round(v).toLocaleString();
function sankeySVG(E, zoom) {
  const leaves = E.leaves.filter(l => !zoom || l.group !== "glyph"), groups = E.groups.filter(g => leaves.some(l => l.group === g.id));
  const total = leaves.reduce((a, l) => a + l.bits, 0);
  const W = 980, H = 520, NW = 14, GAP = 10, MINH = 2, x0 = 200, x1 = 430, x2 = 610;
  const scale = (H - GAP * (leaves.length - 1)) / total, hgt = v => Math.max(MINH, v * scale);
  // leaf column
  let y = 0; const L = leaves.map(l => { const o = { ...l, y, h: hgt(l.bits) }; y += o.h + GAP; return o; });
  const Hl = y - GAP;
  // group column: each group spans its leaves' total (scaled), stacked with gaps, centred
  const G = groups.map(g => ({ ...g, bits: L.filter(l => l.group === g.id).reduce((a, l) => a + l.bits, 0) }));
  const gs = (Hl - GAP * (G.length - 1)) / G.reduce((a, g) => a + Math.max(g.bits * scale, MINH), 0);
  y = 0; G.forEach(g => { g.y = y; g.h = Math.max(g.bits * scale, MINH) * gs; y += g.h + GAP; });
  const T = { y: 0, h: Hl };
  const band = (xa, ya, ha, xb, yb, hb, col, tip) => { const m = (xa + xb) / 2;
    return `<path d="M${xa},${ya}C${m},${ya} ${m},${yb} ${xb},${yb}L${xb},${yb + hb}C${m},${yb + hb} ${m},${ya + ha} ${xa},${ya + ha}Z" fill="${col}" opacity=".32"><title>${esc(tip)}</title></path>`; };
  let s = "", ty = 0; const gsum = G.reduce((a, g) => a + g.h, 0);
  G.forEach(g => { const h = g.h * Hl / gsum; s += band(x0 + NW, ty, h, x1, g.y, g.h, EGRP[g.id], `${g.label}: ${kb(g.bits)} bits (${(100 * g.bits / total).toFixed(1)}%)`); ty += h; });
  G.forEach(g => { let oy = g.y; const ls = L.filter(l => l.group === g.id), sum = ls.reduce((a, l) => a + l.h, 0);
    ls.forEach(l => { const h = l.h * g.h / sum; s += band(x1 + NW, oy, h, x2, l.y, l.h, ELEAF[l.id] || EGRP[g.id], `${l.id}: ${kb(l.bits)} bits, ${(l.bits / E.words).toFixed(2)} bits/word`); oy += h; }); });
  const node = (x, n, col, tip) => `<rect x="${x}" y="${n.y}" width="${NW}" height="${Math.max(n.h, 1)}" rx="2" fill="${col}"><title>${esc(tip)}</title></rect>`;
  s += node(x0, T, "var(--ink)", `${kb(total)} bits`);
  s += `<text x="${x0 - 8}" y="${Hl / 2 - 8}" text-anchor="end" class="sk-l">${zoom ? "After glyph structure" : "Every glyph equally likely"}</text><text x="${x0 - 8}" y="${Hl / 2 + 10}" text-anchor="end" class="sk-v">${kb(total)} bits</text><text x="${x0 - 8}" y="${Hl / 2 + 27}" text-anchor="end" class="sk-v">${(total / E.words).toFixed(1)} bits/word</text>`;
  G.forEach(g => { s += node(x1, g, EGRP[g.id], g.label);
    const lab = g.h > 26 ? [g.y + g.h / 2 - 3, g.y + g.h / 2 + 12] : [g.y + g.h / 2 + 4, null];
    s += `<text x="${x1 - 6}" y="${lab[0]}" text-anchor="end" class="sk-l">${esc(g.label)}${lab[1] ? "" : ` · ${kb(g.bits)}`}</text>` + (lab[1] ? `<text x="${x1 - 6}" y="${lab[1]}" text-anchor="end" class="sk-v">${kb(g.bits)} · ${(100 * g.bits / total).toFixed(1)}%</text>` : ""); });
  // leaf labels, pushed apart so they never collide
  const want = L.map(l => l.y + l.h / 2 + 4); const pos = want.slice(); const MIN = 15;
  for (let i = 1; i < pos.length; i++) pos[i] = Math.max(pos[i], pos[i - 1] + MIN);
  const over = pos[pos.length - 1] - (Hl + 4); if (over > 0) for (let i = pos.length - 1; i >= 0; i--) { pos[i] -= over; if (i && pos[i - 1] > pos[i] - MIN) pos[i - 1] = pos[i] - MIN; else break; }
  L.forEach((l, i) => { s += node(x2, l, ELEAF[l.id] || EGRP[l.group], l.id);
    if (Math.abs(pos[i] - want[i]) > 2) s += `<path d="M${x2 + NW + 2},${l.y + l.h / 2}L${x2 + NW + 10},${pos[i] - 4}" stroke="var(--mut)" fill="none" stroke-width="1"/>`;
    s += `<text x="${x2 + NW + 12}" y="${pos[i]}" class="sk-l">${esc(l.id)} <tspan class="sk-v">${kb(l.bits)} · ${(l.bits / E.words).toFixed(2)} b/w</tspan></text>`; });
  const top = Math.min(0, pos[0] - 14), bot = Math.max(Hl, pos[pos.length - 1] + 6);
  return `<svg class="sankey" viewBox="0 ${top} ${W} ${bot - top}" role="img" aria-label="Sankey diagram of the Voynich text's information budget">${s}</svg>`;
}
function compareSVG(E) {
  const segs = [["glyph", "Glyph structure", "var(--e1)"], ["lex", "Lexicon", "var(--e2)"], ["ctx", "Context", "var(--e3)"], ["layout", "Layout (coded)", "var(--e4)"], ["rest", "Left over", "var(--e0)"]];
  const max = Math.max(...E.compare.map(c => c.uniform + c.per_word.layout)), W = 980, LW = 250, BW = W - LW - 70, RH = 30, BH = 18;
  let s = "";
  E.compare.forEach((c, i) => { let x = LW; const y = i * RH;
    s += `<text x="${LW - 8}" y="${y + BH / 2 + 5}" text-anchor="end" class="sk-l">${esc(c.label)}</text>`;
    segs.forEach(([k, lab, col], j) => { const v = c.per_word[k], w = v / max * BW; if (w <= 0) return;
      s += `<rect x="${x}" y="${y}" width="${Math.max(w - 2, 0.8)}" height="${BH}" rx="${j === segs.length - 1 ? 4 : 0}" fill="${col}"><title>${esc(c.label)} · ${lab}: ${v.toFixed(2)} bits/word</title></rect>`; x += w; });
    s += `<text x="${x + 6}" y="${y + BH / 2 + 5}" class="sk-v">${(c.uniform + c.per_word.layout).toFixed(1)}</text>`; });
  const leg = segs.map(([k, lab, col]) => `<span class="lg"><i style="background:${col}"></i>${lab}</span>`).join("");
  return `<div class="legend">${leg}</div><svg class="sankey" viewBox="0 0 ${W} ${E.compare.length * RH}" role="img" aria-label="Bits per word by structure, six texts">${s}</svg>`;
}
function renderEntropy() {
  const E = ENT.data, f2 = v => v.toFixed(2);
  let sb = "";
  if (ENT.score) {
    const S = ENT.score, last = S.history[S.history.length - 1], first = S.history[0], mx = Math.max(...S.history.map(r => r.gap_strong_bpw ?? r.gap_bpw)) * 1.1;
    const W = 560, rh = 34, X0 = 190, sx = v => X0 + (W - X0 - 20) * v / mx;
    const bars = S.history.map((r0, i) => { const r = { ...r0, gap_bpw: r0.gap_strong_bpw ?? r0.gap_bpw, gap_ci95: r0.gap_strong_ci95 ?? null }; const y = 10 + i * rh; return `<g><title>${esc(r.date)}: gap ${r.gap_bpw.toFixed(3)} bits/word${r.gap_ci95 ? ` (95% CI ${r.gap_ci95[0].toFixed(2)}-${r.gap_ci95[1].toFixed(2)})` : ""}</title><text x="0" y="${y + 15}" class="sb-l">${esc(r.date)} · ${r.groups.startsWith("old") ? "old mixture" : "named GLM"}</text><rect x="${X0}" y="${y + 4}" width="${Math.max(2, sx(r.gap_bpw) - X0)}" height="16" rx="4" fill="var(--acc)"></rect>${r.gap_ci95 ? `<line x1="${sx(r.gap_ci95[0])}" x2="${sx(r.gap_ci95[1])}" y1="${y + 12}" y2="${y + 12}" stroke="var(--ink)" stroke-width="2"></line>` : ""}<text x="${sx(r.gap_ci95 ? r.gap_ci95[1] : r.gap_bpw) + 6}" y="${y + 16}" class="sb-v">${r.gap_bpw.toFixed(2)}</text></g>`; }).join("");
    sb += `<h2>Scoreboard: how much learnable structure is still unnamed</h2><p>The goal (Casey, 2026-12-02): name the structure in the text. The number that measures it is the <b>gap</b> between our best model built only from named rules and a transformer that learns whatever it can, on held-out test pages, in the same units (bits per word, same characters; ${S.test_words.toLocaleString()} test words). Test pages are scored only at registered checkpoints.</p>`;
    const gs = r => r.gap_strong_bpw ?? r.gap_bpw;
    if (last.gap_mix_bpw) sb += `<p><b>Headline: ${Math.round(100 * (1 - last.gap_mix_bpw / (first.named_bpw - last.floor_mix_bpw)))}% of the learnable structure is named</b> (gap ${last.gap_mix_bpw.toFixed(2)} bits/word against the strictest floor, the best transformer ensemble mixed with the named model). ${last.gap_bpw < -0.02 ? `Against one transformer the named model is now ahead by ${(-last.gap_bpw).toFixed(2)} bits/word.` : last.gap_bpw > 0.02 ? `Against one transformer the named model is behind by ${last.gap_bpw.toFixed(2)} bits/word.` : `Against one transformer the named model is at parity.`}</p>`;
    sb += `<p><b>Now: ${last.named_bpw.toFixed(2)} bits/word against the strongest black box's ${(last.floor_strong_bpw ?? last.tf_bpw).toFixed(2)}, gap ${gs(last).toFixed(2)}</b> (was ${gs(first).toFixed(2)}; <b>${Math.round(100 * (1 - gs(last) / gs(first)))}% closed</b>). Scaled to the manuscript, learnable-but-unnamed structure is about ${kb(gs(last) * S.scale_words)} bits, down from ${kb(gs(first) * S.scale_words)}. Against a single transformer (the first reference) the gap is ${last.gap_bpw.toFixed(2)}, ${Math.round(100 * (1 - last.gap_bpw / first.gap_bpw))}% closed; that reference turned out to be a weak floor, so the stronger one is the headline.${last.gap_mix_bpw ? ` Stricter still: mixing the named model into the ensemble gives a floor of ${last.floor_mix_bpw.toFixed(2)}; against it the gap is ${last.gap_mix_bpw.toFixed(2)} (95% CI ${last.gap_mix_ci95.map(x => x.toFixed(2)).join('–')}), and <b>${Math.round(100 * (1 - last.gap_mix_bpw / (first.named_bpw - last.floor_mix_bpw)))}% is named</b>.` : ''}</p>`;
    sb += `<div class="viz-root"><svg viewBox="0 0 ${W} ${10 + S.history.length * rh + 20}" role="img" aria-label="Gap per checkpoint, bits per word" style="max-width:${W}px;width:100%">${bars}<text x="${X0}" y="${10 + S.history.length * rh + 14}" class="sb-l">gap to strongest black box, bits/word · line = 95% CI</text></svg></div>`;
    sb += `<div class="standing"><table class="ent-t"><thead><tr><th>date</th><th>model</th><th>named</th><th>gap to 1 transformer</th><th>gap to ensemble</th></tr></thead><tbody>${S.history.map(r => `<tr><td>${esc(r.date)}</td><td title="${esc(r.groups)}">${r.groups.startsWith("old") ? "old mixture" : "named GLM: " + esc(r.groups.split("+").length) + " groups"}</td><td class="n">${r.named_bpw.toFixed(2)}</td><td class="n">${r.gap_bpw.toFixed(2)}</td><td class="n">${(r.gap_strong_bpw ?? r.gap_bpw).toFixed(2)}${r.gap_strong_ci95 ? " (" + r.gap_strong_ci95.map(x => x.toFixed(2)).join("–") + ")" : ""}</td></tr>`).join("")}</tbody></table></div>`;
    sb += `<p><b>What the named rules are</b> (validation pages; bits/word saved when added to spelling alone, and when removed from the full model):</p><div class="standing"><table class="ent-t"><thead><tr><th>rule</th><th>added alone</th><th>unique (removed last, or added last)</th></tr></thead><tbody>${S.groups.map(g => `<tr><td>${esc(g.label)}</td><td class="n">${g.first == null ? "—" : g.first.toFixed(2)}</td><td class="n">${g.last.toFixed(2)}</td></tr>`).join("")}</tbody></table></div>`;
    sb += `<p class="fine" style="border:none;padding:0">Model: one per-character log-linear model with named feature groups only (no hidden layers), <code>scripts/glm.py</code>; black boxes: dialect-labelled full-context transformers, a single reference (<code>scripts/glm_tfref.py</code>) and the strongest found, a 4-seed ensemble of a 6-layer model (<code>scripts/glm_floor.py</code>). The bit budget below still uses the older ledger; its "learnable, unnamed" item is superseded by this scoreboard. The floor may move down with a stronger transformer, which would reopen the gap.</p>`;
  }
  const lv = Object.fromEntries(E.leaves.map(l => [l.id, l.bits])), gb = g => E.leaves.filter(l => l.group === g).reduce((a, l) => a + l.bits, 0);
  let h = `<h1>Entropy: where the bits in the text go</h1><p class="fine" style="border:none;padding:0">Updated ${esc(E.updated)}. Assembled from registered results (information ledger v2/v3, the held-out transformer comparison, the reading-noise floor, the line-end rule); <code>scripts/entropy_budget.py</code>. Descriptive: no new test.</p>`;
  h += sb;
  h += `<p>Writing down the Voynich paragraph text (${E.words.toLocaleString()} words, ZL transcription) with no knowledge at all — every glyph, and the end of each word, equally likely — costs <b>${kb(E.uniform)} bits</b>, plus ${kb(E.layout)} bits to say where lines and paragraphs break. Each named structure is worth the bits it saves when a coder that learns as it reads (online, from empty) is given it. What no named rule saves is <b>not accounted for</b>.</p>`;
  h += `<p><b>Headline.</b> Glyph structure (which glyphs are common, and which may follow which) takes <b>${(100 * gb("glyph") / E.total).toFixed(0)}%</b>. Whole-word memory adds almost nothing (<b>${f2(gb("lex") / E.words)} bits/word</b>; Latin gains about 3.4). Context — line position, page, dialect and hand, the previous word — saves ${f2(gb("ctx") / E.words)} bits/word. Of the ${kb(gb("unnamed"))} bits left, a transformer can learn about ${kb(lv["learnable, unnamed (transformer)"])} that no named rule yet explains, and about ${kb(lv["transcriber disagreement"])} is the two transcribers disagreeing. The remaining <b>${kb(lv["not predicted by any model we have"])}</b> (${f2(lv["not predicted by any model we have"] / E.words)} bits/word) is choice that no model we have predicts (an upper bound: see the limits below). In a real language that is where the message would be; in a generator it is the random draws. These numbers alone cannot tell the two apart.</p>`;
  h += `<div class="ctl"><button class="eb" data-z="0" aria-pressed="${!ENT.zoom}">From no knowledge</button><button class="eb" data-z="1" aria-pressed="${ENT.zoom}">Zoom: after glyph structure</button></div><div class="viz-root">${sankeySVG(E, ENT.zoom)}</div>`;
  h += `<p class="fine" style="border:none;padding:0">Hover a band for its value. Tiny flows are drawn at 2 px so they stay visible; their labels give the real size. Bands are bits over the whole paragraph text.</p>`;

  h += `<h2>What each item means</h2>
<p><b>How the budget is counted.</b> Imagine sending the text one glyph at a time to someone who must guess the next one. A glyph costs fewer bits the better it can be guessed. Each item is the bits saved when the guesser is given one more kind of knowledge, added in the order shown. The guesser starts knowing nothing and learns as it reads, so every rule must be learnt from the text itself. Each item is credited only with what the items before it had not already explained.</p>
<dl class="edefs">
<dt>Every glyph equally likely</dt><dd>No knowledge. 31 glyph types (EVA units, with <i>ch</i>, <i>sh</i>, <i>cth</i> and similar counted as one) plus a "word ends" symbol: log₂ 32 = 5 bits per symbol. Plus the bits to say where lines and paragraphs break.</dd>
<dt>Glyph frequencies</dt><dd>Knowing that some glyphs are much commoner than others (<i>o</i>, <i>e</i>, <i>y</i>, <i>d</i>, <i>a</i>, <i>i</i>).</dd>
<dt>Glyph grammar (order-3)</dt><dd>Predicting each glyph from the two glyphs before it in the same word. This is the rigid word structure: <i>q</i> is almost always followed by <i>o</i>, <i>i</i> comes in runs before <i>n</i>, <i>y</i> ends words, gallows sit near the start. The largest item by far.</dd>
<dt>Long glyph context (order-5)</dt><dd>Looking four glyphs back instead of two. Worth nothing in the Voynich. A separate transformer probe agrees: inside a Voynich word nothing depends on anything more than about four EVA characters back, while Italian words keep about eight times as much information beyond that range.</dd>
<dt>Word reuse (the lexicon)</dt><dd>A list of every whole word seen so far, with counts, so a word can be predicted as a unit ("<i>daiin</i> again"). In Latin this saves about 3.4 bits/word. A two-glyph window is far too loose for Latin: it happily makes non-words like <i>domilus</i> because every local glyph pair in them is legal, and knowing the real vocabulary concentrates the guesses. <b>In the Voynich it saves 0.03 bits/word.</b> The local glyph rules alone already produce almost exactly the words that occur, at about the right frequencies, so a list of actual words adds no information. The words are what the glyph rules make, not a separate store. This is not a short-word effect: counted in raw EVA letters (5.0 per word, Latin 5.3) the gain is 0.05. With only one glyph of context, Latin gains 6.8 bits/word from the vocabulary and Middle Dutch verse 4.2 (whose words are as long in units as Voynich words), against the Voynich's 0.6. The Voynich does repeat words a lot, but their frequencies follow from the glyph rules. Gemini's glyph-by-glyph generator has the same profile (0.01); the natural texts measured here do not. It does not by itself rule out a language with a very regular syllable-and-affix system, or a cipher that writes small units.</dd>
<dt>Look-alike variants</dt><dd>Near-copies of words already seen (one glyph changed, <i>daiin</i> → <i>aiin</i>). About zero once glyph rules are in.</dd>
<dt>Line position</dt><dd>Words and spellings differ at the start and end of a line (gallows at line start, certain endings at line end).</dd>
<dt>Page locality</dt><dd>Words and spellings already used on this page are more likely to recur on it.</dd>
<dt>Dialect &amp; hand</dt><dd>Currier's A and B dialects and the different scribes.</dd>
<dt>Previous word</dt><dd>The previous word, mainly its first and last glyph, shifts how the next word begins. In Latin this is word order and worth about 0.5 bits/word; in the Voynich 0.09. "Context" here means the surroundings of a word, not syntax in the linguistic sense.</dd>
<dt>Line-end budget (ENDC)</dt><dd>A line tends to end when it has used a character budget set by the previous line's length, as verse lines do. It saves 0.54 bits/line over the whole text but fell short of its registered threshold on held-out pages, so it is a candidate.</dd>
<dt>Learnable, unnamed (transformer)</dt><dd>A transformer trained on other pages predicts the text about 1 bit/word better than all the named rules together. The information exists, but no one has yet stated it as a rule. About 60% is spelling inside long words, where the transformer simply estimates better; about 40% is dependence on neighbouring words.</dd>
<dt>Transcriber disagreement</dt><dd>How uncertain a word in the Takahashi transcription is, given the ZL word at the same place (they differ on 7.3% of aligned words). These bits depend on who read the manuscript, not on the manuscript itself.</dd>
<dt>Not predicted by any model we have</dt><dd>What is left: choice that nothing we have built predicts. It is an upper bound, because the guesser's learning cost lands here. In a language this is where the content lives (Latin Bible 12.7 bits/word left over); in a generator it is the random draws (Timm's generator 9.6). The budget alone cannot say which the Voynich is (10.1); that needs a meaning test, such as labels matching drawings, and those have so far come back null or undecided.</dd>
</dl>
<p><b>In one line:</b> in natural texts, after the letter rules, knowing the words buys a great deal of predictability. In the Voynich it buys almost none. Its words behave as if built glyph by glyph under short-range rules, with small effects from line, page and the previous word, and about 10 bits per word of choice that nothing yet explains.</p>`;
  h += `<h2>The same budget for the comparison texts</h2><p>Bits per word, same coder and same rungs. Every text is cut to about 35,000 words (Gemini's generator 17,000, so it pays more per word for learning). The bar's total is the no-knowledge cost plus layout. "Left over" is everything no named structure saves; the transformer and transcriber split exists only for the Voynich.</p><div class="viz-root">${compareSVG(E)}</div>`;
  const cols = [["text", c => c.label], ["words", c => c.words.toLocaleString()], ["glyph inventory", c => String(c.inventory)], ["no-knowledge bits/word", c => f2(c.uniform)], ["glyph structure", c => f2(c.per_word.glyph)], ["lexicon", c => f2(c.per_word.lex)], ["context", c => f2(c.per_word.ctx) + (c.v3run ? "" : "*")], ["layout (coded)", c => f2(c.per_word.layout)], ["left over", c => f2(c.per_word.rest)]];
  h += `<div class="standing"><table class="ent-t"><thead><tr>${cols.map(c => `<th>${esc(c[0])}</th>`).join("")}</tr></thead><tbody>${E.compare.map(c => `<tr>${cols.map((x, i) => `<td class="${i ? "n" : ""}">${esc(x[1](c))}</td>`).join("")}</tr>`).join("")}</tbody></table></div><p class="fine" style="border:none;padding:0">* The glyph-level context experts (v3) were not run on the Latin herbal; they gave ≈ 0 on every other natural text.</p>`;
  h += `<h2>Every item</h2><div class="standing"><table class="ent-t"><thead><tr><th>item</th><th>group</th><th>bits</th><th>bits/word</th><th>share</th></tr></thead><tbody>${E.leaves.map(l => `<tr><td>${esc(l.id)}</td><td>${esc(E.groups.find(g => g.id === l.group).label)}</td><td class="n">${Math.round(l.bits).toLocaleString()}</td><td class="n">${(l.bits / E.words).toFixed(3)}</td><td class="n">${(100 * l.bits / E.total).toFixed(2)}%</td></tr>`).join("")}</tbody></table></div>`;
  h += `<h2>How to read it, and its limits</h2><ul>
<li><b>Order matters.</b> Glyph frequencies and grammar are taken first, so they get the credit for everything a short glyph window explains. In the Voynich that window already nearly fixes the word, which is why the lexicon row is so small; the same holds when words are spelled in raw EVA letters, so it is not a word-length artefact.</li>
<li><b>Overlapping rules.</b> The context experts overlap (page and dialect especially). Their joint saving is exact; the split between them is in proportion to each one's saving when added alone, an approximation.</li>
<li><b>Two estimates are scaled.</b> The transformer gap was measured on held-out test pages (4,060 bits on 3,775 words) and scaled per word; the line-end rule's held-out share is subtracted to avoid counting it twice. Transcriber disagreement is H(Takahashi word | ZL word) on aligned lines, the mean of two estimators (0.26–0.29 bits/word). It measures disagreement between two readings, not either one's error.</li>
<li><b>Layout of the comparison texts is borrowed.</b> Latin is wrapped to Voynich line lengths by word count, so its layout bits say little; Maerlant keeps its real verse lines.</li>
<li><b>The line-end rule did not pass.</b> ENDC saves 2.1k bits over the whole text (0.54 bits/line), but held out it saved 178 bits against a registered threshold of 200, so it is shown as a candidate, not an established rule.</li>
<li><b>"Not predicted" is an upper bound.</b> The coder learns from empty, so the cost of learning is charged to it; the transformer gap is itself a lower bound (the mixture adapts to the test pages, the transformer does not), and it was measured against a slightly better spelling base (Kneser–Ney + classes, about 0.04 bits/word better) than the ledger rows above.</li>
<li><b>Not a cipher key size.</b> "Unexplained" is per-text choice, not the size of any key; for keys see the unicity table on the Hypotheses tab.</li></ul>`;
  $("#entropy").innerHTML = h;
  document.querySelectorAll("#entropy .eb").forEach(b => b.onclick = () => { ENT.zoom = b.dataset.z === "1"; renderEntropy(); });
}
function loadEntropy() {
  if (ENT.data) return renderEntropy();
  Promise.all([fetch("data/entropy.json", { cache: "no-cache" }).then(r => r.json()), fetch("data/entropy_score.json", { cache: "no-cache" }).then(r => r.ok ? r.json() : null).catch(() => null)])
    .then(([E, S]) => { ENT.data = E; ENT.score = S; renderEntropy(); })
    .catch(e => { $("#entropy").textContent = "Could not load the entropy budget: " + e; });
}

/* ---------- compression scatter (data/cscatter.json, scripts/build_cscatter_site.py; registration reports/compress_scatter_registration.md) ---------- */
const CS = { data: null, y: "size", x: "payload", off: new Set() };
const CSCOL = { "VMS-eva": "var(--acc)", "VMS-lit": "var(--acc)", "Latin Bible": "var(--e1)", "Finnish Bible": "var(--e3)", "Dante verse (it)": "var(--e7)", "Timm port (seed 301)": "var(--e2)", "dice-ideal D0 (seed 301)": "var(--e0)" };
function csFmtB(b) { return b >= 1e9 ? (b / 1e9).toFixed(2) + " GB" : b >= 1e6 ? (b / 1e6).toFixed(2) + " MB" : b >= 1e3 ? (b / 1e3).toFixed(1) + " kB" : b + " B"; }
function csMark(p, x, y, r) {
  const c = CSCOL[p.text] || "var(--mut)", hollow = p.text === "VMS-lit" || !p.lossless, vms = p.text === "VMS-eva";
  const tip = `${p.method} · ${p.text}\n${p.bpc.toFixed(3)} bits/char${p.family.startsWith("neural") ? " (total incl. model + code)" : p.family.startsWith("LLM") ? " (archive + code; the 3.44 GB of weights NOT counted)" : ""}\nincl. decompressor ${p.bpc_incl.toFixed(3)}\ndecompressor ${csFmtB(p.dec_size)} · decode CPU ${p.cpu} s\n${p.lossless ? "lossless: verified byte for byte" : "NOT lossless: " + (100 * p.match).toFixed(2) + "% match"}`;
  const st = `fill="${hollow ? "var(--card)" : c}" stroke="${hollow ? c : vms ? "var(--ink)" : "var(--card)"}" stroke-width="${vms || hollow ? 2 : 1.5}"`;
  const shape = p.family.startsWith("LLM") ? `<rect x="${x - r}" y="${y - r}" width="${2 * r}" height="${2 * r}" ${st}/>` : p.family.startsWith("neural") ? `<path d="M${x} ${y - r - 1}L${x + r + 1} ${y}L${x} ${y + r + 1}L${x - r - 1} ${y}Z" ${st}/>` : `<circle cx="${x}" cy="${y}" r="${r}" ${st}/>`;
  return `<g class="cs-pt" data-tip="${esc(tip)}">${shape}<circle cx="${x}" cy="${y}" r="${r + 6}" fill="transparent"/></g>`;
}
function csScatter(C) {
  const P = C.points.filter(p => !CS.off.has(p.text) && !(CS.x === "incl" && p.no_incl)), W = 980, H = 520, L = 78, B = 46, T = 14, Rm = 20;
  const xv = p => CS.x === "payload" ? p.bpc : p.bpc_incl, yv = p => CS.y === "size" ? p.dec_size : Math.max(p.cpu, 0.005);
  const logx = CS.x !== "payload", xs = P.map(xv), ys = P.map(yv);
  const x0 = logx ? Math.log10(Math.min(...xs)) - 0.05 : Math.floor((Math.min(...xs) - 0.05) * 10) / 10, x1 = logx ? Math.log10(Math.max(...xs)) + 0.05 : Math.ceil((Math.max(...xs) + 0.05) * 10) / 10;
  const y0 = Math.floor(Math.log10(Math.min(...ys))), y1 = Math.ceil(Math.log10(Math.max(...ys)));
  // axis break: if the y values leave an empty band of 2+ whole decades (the LLM's 3.44 GB of weights), squeeze it to a short gap
  const lys = [...new Set(ys.map(v => Math.log10(v)))].sort((a, b) => a - b); let ga = null, gb = null;
  for (let k = 1; k < lys.length; k++) { const a = Math.floor(lys[k - 1]) + 1, b = Math.floor(lys[k]); if (b - a >= 2 && (ga === null || b - a > gb - ga)) { ga = a; gb = b; } }
  const GAP = 0.6, sq = lv => ga === null || lv <= ga ? lv : lv >= gb ? lv - (gb - ga) + GAP : ga + (lv - ga) / (gb - ga) * GAP, yt = sq(y1);
  const X = v => L + ((logx ? Math.log10(v) : v) - x0) / (x1 - x0) * (W - L - Rm), Y = v => T + (yt - sq(Math.log10(v))) / (yt - y0) * (H - T - B);
  let s = "";
  for (let e = y0; e <= y1; e++) { if (ga !== null && e > ga && e < gb) continue; const y = Y(10 ** e); s += `<line x1="${L}" x2="${W - Rm}" y1="${y}" y2="${y}" class="cs-grid"/><text x="${L - 8}" y="${y + 4}" text-anchor="end" class="cs-ax">${CS.y === "size" ? csFmtB(10 ** e) : (10 ** e) + " s"}</text>`; }
  if (ga !== null) { const yb = (Y(10 ** ga) + Y(10 ** gb)) / 2;
    s += `<rect x="${L}" y="${Y(10 ** gb) + 3}" width="${W - Rm - L}" height="${Y(10 ** ga) - Y(10 ** gb) - 6}" class="cs-brk"/><path d="M${L - 6} ${yb + 1}l12 -6M${L - 6} ${yb + 7}l12 -6" class="cs-brkm"/><text x="${(L + W - Rm) / 2}" y="${yb + 4}" text-anchor="middle" class="cs-fl">axis broken: nothing between ${csFmtB(10 ** ga)} and ${csFmtB(10 ** gb)}</text>`; }
  if (logx) for (let e = Math.ceil(x0); e <= Math.floor(x1); e++) { const x = X(10 ** e); s += `<line x1="${x}" x2="${x}" y1="${T}" y2="${H - B}" class="cs-grid"/><text x="${x}" y="${H - B + 18}" text-anchor="middle" class="cs-ax">${10 ** e}</text>`; }
  else for (let v = x0; v <= x1 + 1e-9; v += 0.25) { const x = X(v); s += `<line x1="${x}" x2="${x}" y1="${T}" y2="${H - B}" class="cs-grid"/><text x="${x}" y="${H - B + 18}" text-anchor="middle" class="cs-ax">${v.toFixed(2)}</text>`; }
  s += `<text x="${(L + W - Rm) / 2}" y="${H - 6}" text-anchor="middle" class="cs-at">${CS.x === "payload" ? "bits per character (compressed file; neural: total incl. model and code; LLM: weights not counted)" : "bits per character including the decompressor (log scale)"}</text>`;
  s += `<text transform="translate(16 ${(T + H - B) / 2}) rotate(-90)" text-anchor="middle" class="cs-at">${CS.y === "size" ? "decompressor size (log)" : "decompression time (log; LLM points: GPU wall-clock)"}</text>`;
  const boxes = [];   // label boxes already placed (x, y, w, h), to keep headline labels off each other and off the row labels
  if (CS.y === "size") { const fams = {}; P.forEach(p => { if (!p.family.startsWith("neural")) fams[p.dec_size] = fams[p.dec_size] || p.family; });
    const labs = Object.entries(fams).map(([sz, f]) => ({ y: Y(+sz) - 8, t: `${f === "ladder" ? "ladder n-gram (ours)" : f} · ${csFmtB(+sz)}` })).sort((a, b) => b.y - a.y);
    labs.forEach((l, i) => { if (i && l.y > labs[i - 1].y - 13) l.y = labs[i - 1].y - 13; const w = l.t.length * 6.3; boxes.push([W - Rm - w, l.y - 11, w, 14]); s += `<text x="${W - Rm}" y="${l.y}" text-anchor="end" class="cs-fl">${esc(l.t)}</text>`; }); }
  const order = [...P].sort((a, b) => (a.text === "VMS-eva") - (b.text === "VMS-eva"));
  order.forEach(p => s += csMark(p, X(xv(p)), Y(yv(p)), p.text === "VMS-eva" ? 6 : 4.5));
  const HL = P.filter(p => p.text === "VMS-eva" && (p.method === "neural O3 (phase 2d)" || p.method.startsWith("Gemini") || p.method === "paq8px -8L" || p.method === "cmix" || p.family.startsWith("LLM")));
  const vm = P.filter(p => p.text === "VMS-eva").map(p => [X(xv(p)) - 7, Y(yv(p)) - 7, 14, 14]);   // Voynich markers: labels must not cover them
  const hit = (a, b) => a[0] < b[0] + b[2] && b[0] < a[0] + a[2] && a[1] < b[1] + b[3] && b[1] < a[1] + a[3];
  HL.sort((a, b) => Y(yv(a)) - Y(yv(b))).forEach(p => {
    const x = X(xv(p)), y = Y(yv(p)), v = p.bpc.toFixed(3);
    const lab = p.family.startsWith("LLM") ? `Voynich · pretrained LLM ${v} (weights not counted)` : p.method === "neural O3 (phase 2d)" ? `Voynich · our neural coder ${v} (all counted)` : p.method.startsWith("Gemini") ? `Voynich · Gemini's coder ${v}` : `Voynich · ${p.method} ${v}`;
    const w = lab.length * 6.9, h = 15; let best = null;
    for (const [dx, dy] of [[12, -10], [12, 18], [-12 - w, -10], [-12 - w, 18], [12, -28], [12, 36], [-12 - w, -28], [-12 - w, 36], [12, -46], [12, 54], [-12 - w, -46], [-12 - w, 54]]) {
      const bx = [x + dx, y + dy - 11, w, h];
      if (bx[0] < L + 2 || bx[0] + w > W - Rm || bx[1] < T || bx[1] + h > H - B) continue;
      if (boxes.some(b => hit(b, bx)) || vm.some(b => hit(b, bx))) continue;
      best = [dx, dy]; break; }
    best ??= [12, -10]; const tx = x + best[0], ty = y + best[1]; boxes.push([tx, ty - 11, w, h]);
    if (Math.abs(best[1]) > 20) s += `<line x1="${x}" y1="${y}" x2="${best[0] > 0 ? tx - 2 : tx + w + 2}" y2="${ty - 4}" class="cs-lead"/>`;
    s += `<text x="${tx}" y="${ty}" class="cs-hl">${esc(lab)}</text>`; });
  return `<svg class="cs-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Compression scatter: bits per character against decompressor size, one point per method and text">${s}</svg>`;
}
function csDots(C) {
  const meths = [...new Set(C.points.map(p => p.method))], P = C.points.filter(p => !CS.off.has(p.text));
  const rows = meths.map(m => ({ m, ps: P.filter(p => p.method === m), size: (C.points.find(p => p.method === m) || {}).dec_size }));
  const RH = 22, W = 980, L = 190, Rm = 20, all = P.map(p => p.bpc), x0 = Math.floor((Math.min(...all) - 0.05) * 10) / 10, x1 = Math.ceil((Math.max(...all) + 0.05) * 10) / 10;
  const X = v => L + (v - x0) / (x1 - x0) * (W - L - Rm), H = rows.length * RH + 34;
  let s = "";
  for (let v = x0; v <= x1 + 1e-9; v += 0.25) { const x = X(v); s += `<line x1="${x}" x2="${x}" y1="0" y2="${rows.length * RH}" class="cs-grid"/><text x="${x}" y="${rows.length * RH + 16}" text-anchor="middle" class="cs-ax">${v.toFixed(2)}</text>`; }
  rows.forEach((r, i) => { const y = i * RH + RH / 2, xs = r.ps.map(p => X(p.bpc));
    s += `<text x="${L - 10}" y="${y + 4}" text-anchor="end" class="cs-ml">${esc(r.m)}</text>`;
    if (xs.length > 1) s += `<line x1="${Math.min(...xs)}" x2="${Math.max(...xs)}" y1="${y}" y2="${y}" class="cs-span"/>`;
    [...r.ps].sort((a, b) => (a.text === "VMS-eva") - (b.text === "VMS-eva")).forEach(p => s += csMark(p, X(p.bpc), y, p.text === "VMS-eva" ? 6 : 4.5)); });
  s += `<text x="${(L + W - Rm) / 2}" y="${H - 2}" text-anchor="middle" class="cs-at">bits per character</text>`;
  return `<svg class="cs-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Bits per character by method, one dot per text">${s}</svg>`;
}
function renderCompress() {
  const C = CS.data, f3 = v => v.toFixed(3);
  const leg = C.texts.map(t => `<button class="cs-lg" data-t="${esc(t)}" aria-pressed="${!CS.off.has(t)}"><i style="${t === "VMS-lit" ? `border:2px solid ${CSCOL[t]};background:var(--card)` : `background:${CSCOL[t]}`}"></i>${esc(t)}</button>`).join("");
  let h = `<h1>Compression: how far general-purpose compressors squeeze the text</h1><p class="fine" style="border:none;padding:0">Updated ${esc(C.updated)}. ${C.n_lossless} of ${C.n_points} points verified lossless (decompressed in a separate process and compared byte for byte). Registered procedure: <code>reports/compress_scatter_registration.md</code>; <code>scripts/cscatter_*.py</code>. Descriptive: no test statistic.</p>`;
  h += (C.summary || []).map(x => `<p>${x}</p>`).join("");
  h += (C.perword || "");
  h += `<div class="ctl"><b>y:</b> <button class="eb" data-y="size" aria-pressed="${CS.y === "size"}">decompressor size</button><button class="eb" data-y="cpu" aria-pressed="${CS.y === "cpu"}">decompression CPU time</button> &nbsp; <b>x:</b> <button class="eb" data-x="payload" aria-pressed="${CS.x === "payload"}">compressed file</button><button class="eb" data-x="incl" aria-pressed="${CS.x === "incl"}">incl. decompressor</button></div>`;
  h += `<div class="legend cs-leg viz-root">${leg}<span class="lg"><svg width="14" height="14"><path d="M7 1L13 7L7 13L1 7Z" fill="var(--mut)"/></svg>neural (model + code counted)</span><span class="lg"><svg width="14" height="14"><rect x="2" y="2" width="10" height="10" fill="var(--mut)"/></svg>pretrained LLM (weights not counted)</span><span class="lg"><svg width="14" height="14"><circle cx="7" cy="7" r="5" fill="var(--card)" stroke="var(--mut)" stroke-width="2"/></svg>hollow: VMS-lit</span></div>`;
  h += `<div class="viz-root cs-wrap">${csScatter(C)}<div class="cs-tip" hidden></div></div>`;
  h += `<p class="fine" style="border:none;padding:0">Hover a point for its numbers; click a legend entry to hide a text. Every level of one tool shares a decompressor size, so its points sit on one row; the chart below separates them. The untuned shipped-weights baseline (neural S v0, 4.4–4.9 bits per character) is in the part-2 table but not plotted, so it does not squash the axis. Squares are the pretrained LLM (part 3): their decompressor size is the 3.44 GB of model weights, which are not counted in their bits per character, so they are left out of the &ldquo;incl. decompressor&rdquo; view.</p>`;
  h += `<h2>Every method, one dot per text</h2><div class="viz-root cs-wrap">${csDots(C)}<div class="cs-tip" hidden></div></div>`;
  const meths = [...new Set(C.points.map(p => p.method))];
  h += `<h2>The numbers</h2><div class="standing"><table class="ent-t"><thead><tr><th>method</th><th class="n">decompressor</th>${C.texts.map(t => `<th class="n">${esc(t)}</th>`).join("")}<th class="n">VMS-eva rank (of 6)</th></tr></thead><tbody>${meths.map(m => {
    const by = Object.fromEntries(C.points.filter(p => p.method === m).map(p => [p.text, p])), cmp = C.texts.filter(t => t !== "VMS-lit" && by[t]);
    const rk = by["VMS-eva"] ? 1 + cmp.filter(t => t !== "VMS-eva" && by[t].bpc < by["VMS-eva"].bpc).length : "";
    return `<tr><td>${esc(m)}</td><td class="n">${csFmtB((Object.values(by)[0] || {}).dec_size || 0)}</td>${C.texts.map(t => `<td class="n">${by[t] ? f3(by[t].bpc) + (by[t].lossless ? "" : "†") : ""}</td>`).join("")}<td class="n">${rk}</td></tr>`; }).join("")}</tbody></table></div><p class="fine" style="border:none;padding:0">Rank 1 = the Voynich stream compresses best of the six (VMS-eva and the five comparison texts). † not lossless.</p>`;
  h += (C.part2 || "");
  h += (C.part3 || "");
  h += `<h2>What the streams contain</h2><ul><li><b>VMS-eva</b> (the headline Voynich stream): ${esc(C.source)}. Prose lines only, in file order, one transcribed line per text line, one space between words. ${Object.entries(C.rules).map(([k, v]) => `${esc(k)}: ${v}`).join("; ")}. Uncertain glyphs are kept. Labels, circle and radius text are not included. ${C.text_info["VMS-eva"].bytes.toLocaleString()} bytes, ${C.text_info["VMS-eva"].alphabet} distinct byte values.</li><li><b>VMS-lit</b>: the transcription text itself, every locus (prose, labels, circles, radii) with all markup kept literally; only the locus tags and comment lines removed. ${C.text_info["VMS-lit"].bytes.toLocaleString()} bytes. No comparison text has a counterpart, so it is one extra Voynich point.</li><li><b>Comparison texts</b>, written the same way as VMS-eva (words, single spaces, line breaks) and cut at a line boundary to the VMS-eva length: Latin and Finnish Bible (prose wrapped at 51 characters), Dante's <i>Commedia</i> (real verse lines), the Timm generator port (seed 301), and ideal dice (independent draws from the Voynich word-part frequencies, in the Voynich layout).</li><li><b>Decompressor size.</b> ${esc(C.size_note)}. brotli's library contains a built-in dictionary of English and web text; paq8px is a static binary, so its size includes the C/C++ runtime; neither paq8px nor cmix was given a dictionary.</li><li><b>Dropped:</b> ${Object.entries(C.superseded).map(([k, v]) => `${esc(k)} (${esc(v)})`).join("; ")}.</li></ul>`;
  $("#compress").innerHTML = h;
  document.querySelectorAll("#compress .eb").forEach(b => b.onclick = () => { if (b.dataset.y) CS.y = b.dataset.y; if (b.dataset.x) CS.x = b.dataset.x; renderCompress(); });
  document.querySelectorAll("#compress .cs-lg").forEach(b => b.onclick = () => { const t = b.dataset.t; CS.off.has(t) ? CS.off.delete(t) : CS.off.add(t); renderCompress(); });
  document.querySelectorAll("#compress .cs-wrap").forEach(w => { const tip = w.querySelector(".cs-tip");
    w.querySelectorAll(".cs-pt").forEach(g => { g.onmouseenter = e => { tip.textContent = g.dataset.tip; tip.hidden = false; };
      g.onmousemove = e => { const r = w.getBoundingClientRect(); tip.style.left = Math.min(e.clientX - r.left + 14, r.width - 260) + "px"; tip.style.top = (e.clientY - r.top + 12) + "px"; };
      g.onmouseleave = () => tip.hidden = true; }); });
}
function loadCompress() {
  if (CS.data) return renderCompress();
  fetch("data/cscatter.json", { cache: "no-cache" }).then(r => r.json()).then(C => { CS.data = C; renderCompress(); })
    .catch(e => { $("#compress").textContent = "Could not load the compression results: " + e; });
}

/* ---------- context: comparable manuscripts and European contact with Asia (data/context.json, scripts/build_context.py) ---------- */
function portsHTML(X) {
  const P = X.ports2, f2 = x => x == null ? "" : x.toFixed(2), f3 = x => x == null ? "" : x.toFixed(3);
  const chip = l => l.status === "scored" ? `${esc(l.lang)} <span class="muted">${f2(l.D)} · ${l.inside}/8${l.byear_in != null ? ` · by ear ${l.byear_in}/8` : ""}${/Wikipedia/.test(l.best) ? " · Wikipedia text" : ""}</span>` : `${esc(l.lang)} <span class="muted">(${esc(l.status)})</span>`;
  let h = `<h2>Every port of known European contact by 1440, and its languages</h2>${X.ports_note.map(p => `<p>${esc(p)}</p>`).join("")}`;
  h += `<div class="ctx-box"><b>How to read the numbers.</b> D is the distance from the Voynich in an 8-statistic space (0 = identical; the measured noise floor is ${f2(P.floor)}: two halves or two translations of one text differ by up to that much). "k/8" is how many of the 8 statistics fall inside the Voynich's tolerance. <b>The ranking is descriptive only.</b> A check registered before the run asked whether the same measure can tell languages apart across genres: a herbal or chronicle should find its own language's Bible among the 10 nearest. It did so for only ${P.g1.filter(g => g[2] && g[2] <= 10).length} of ${P.g1.length} texts. So a small D means a similar statistical shape, not a related language.</div>`;
  h += `<div class="standing"><table class="ent-t"><thead><tr><th style="width:21%">port</th><th style="width:9%">evidence</th><th style="width:27%">European presence</th><th>languages (best D · k/8)</th></tr></thead><tbody>${P.ports.map(p => `<tr><td><b>${esc(p.port)}</b><br><span class="muted">${esc(p.region)}</span></td><td>${esc(p.evidence)}</td><td>${esc(p.presence)}<br><span class="muted">${esc(p.source)}</span></td><td>${p.langs.map(chip).join("<br>")}</td></tr>`).join("")}</tbody></table></div>`;
  h += `<p class="fine" style="border:none;padding:0">Evidence: colony; quarter (merchant quarter, fondaco or consul); mission (bishopric or friary); traveller (a European traveller's account names it: Odoric of Pordenone, Jordan of Catalonia, John of Marignolli, Niccolò de' Conti, Pietro Rombulo). Itineraries are from standard secondary accounts and were not checked against the primary texts. Not scorable: ${esc(Object.keys(P.unscorable).join(", "))} (no word spaces, or no usable text).</p>`;
  const ctl = Object.entries(P.controls).map(([k, v]) => ({ label: k, D: v.D, inside: v.inside, XW: v.XW, ctl: true }));
  const rowsOf = rs => rs.map((r, i) => `<tr${r.ctl ? ' class="ctx-hl"' : ""}><td class="n">${r.ctl ? "" : r.rank}</td><td>${esc(r.label)}</td><td class="n">${f2(r.D)}</td><td class="n">${r.inside}/8</td><td class="n">${f3(r.XW)}</td><td class="n">${f2(r.byear_D)}</td><td class="n">${r.byear_in != null ? r.byear_in + "/8" : ""}</td><td class="n">${f3(r.byear_XW)}</td></tr>`).join("");
  const head = `<thead><tr><th class="n">#</th><th>text</th><th class="n">D</th><th class="n">inside</th><th class="n">XW</th><th class="n">by ear D</th><th class="n">by ear inside</th><th class="n">by ear XW</th></tr></thead>`;
  const main = P.table.filter(r => !r.key.startsWith("wiki:")), wiki = P.table.filter(r => r.key.startsWith("wiki:"));
  main.forEach((r, i) => r.rank = i + 1); wiki.forEach((r, i) => r.rank = i + 1);
  const merged = [...main.slice(0, 30), ...ctl].sort((a, b) => a.D - b.D);
  h += `<h2>All ${main.length + wiki.length} texts ranked by distance from the Voynich</h2><p>The Voynich's XW (how much word pairing carries over from page to page) is ${f3(P.vms_XW)}; as written, every natural text has at least 3× more. ${P.leads.length ? "Rows reaching 7 of 8: " + esc(P.leads.join(", ")) : "Against the whole text, no text reaches 7 of 8, as written or by ear (see the by-ear notes below for the single-dialect re-score)."} Highlighted rows are controls: the Voynich's own halves and the two generators.</p>`;
  if (P.byear_note) h += `<div class="ctx-box">${esc(P.byear_note)}</div>`;
  h += `<div class="standing"><table class="ent-t">${head}<tbody>${rowsOf(merged)}</tbody></table></div>`;
  h += `<details><summary>Bibles and medieval texts ${31}–${main.length}</summary><div class="standing"><table class="ent-t">${head}<tbody>${rowsOf(main.slice(30))}</tbody></table></div></details>`;
  h += `<details><summary>Wikipedia samples (${wiki.length}; a separate table because encyclopedia stubs and bot-written articles distort these statistics)</summary><div class="standing"><table class="ent-t">${head}<tbody>${rowsOf(wiki)}</tbody></table></div></details>`;
  return h;
}
function loadContext() {
  const el = $("#context"); if (el.dataset.done) return;
  Promise.all([fetch("data/context.json", { cache: "no-cache" }).then(r => r.json()), fetch("data/port_map.json", { cache: "no-cache" }).then(r => r.ok ? r.json() : null).catch(() => null)]).then(([X, PM]) => {
    let h = `<h1>Context: comparable books, and who could have written it where</h1><p class="fine" style="border:none;padding:0">Updated ${esc(X.updated)}. Facsimiles from Wikimedia Commons (licence on each card). "Compare" opens the matching Voynich page in the viewer.</p>`;
    h += `<h2>Could it have been written in Manila (or elsewhere in East Asia) by a European?</h2><p><b>${esc(X.manila[0])}</b></p><ul>${X.manila.slice(1).map(p => `<li>${esc(p)}</li>`).join("")}</ul>`;
    if (PM) h += portMapHTML(PM);
    if (X.ports2) h += portsHTML(X);
    const groups = [...new Set(X.items.map(i => i.group))];
    for (const g of groups) {
      h += `<h2>${esc(g)}</h2><div class="ctx-grid">` + X.items.filter(i => i.group === g).map(i => `<figure class="ctx-card">
<a href="${esc(i.img)}" target="_blank" rel="noopener"><img src="${esc(i.img)}" width="${i.w}" height="${i.h}" loading="lazy" alt="${esc(i.title)}"></a>
<figcaption><b>${esc(i.title)}</b><span class="ctx-meta">${esc(i.date)} · ${esc(i.place)}</span>
<span><b>Why compare:</b> ${esc(i.why)}</span><span><b>How it differs:</b> ${esc(i.differs)}</span>
<span class="ctx-links"><a href="#" data-vms="${esc(i.vms)}">Compare: Voynich ${esc(i.vms === "p157" ? "Rosettes foldout" : i.vms)}</a> · <a href="${esc(i.src)}" target="_blank" rel="noopener">source</a> · ${esc(i.lic)}</span></figcaption></figure>`).join("") + `</div>`;
    }
    h += X.noimg.map(([t, d]) => `<p><b>${esc(t)}.</b> ${esc(d)}</p>`).join("");
    h += `<h2>Europeans and Asia, 1270–1612</h2><div class="standing"><table class="ent-t"><thead><tr><th style="width:9em">when</th><th>what</th></tr></thead><tbody>${X.timeline.map(([a, b]) => `<tr${/Voynich/.test(b) ? ' class="ctx-hl"' : ""}><td>${esc(a)}</td><td>${esc(b)}</td></tr>`).join("")}</tbody></table></div>`;
    h += `<h2>What our comparison texts cover</h2><div class="standing"><table class="ent-t"><thead><tr><th style="width:16%">region</th><th>texts</th><th style="width:36%">result</th></tr></thead><tbody>${X.corpora.map(([a, b, c]) => `<tr><td>${esc(a)}</td><td>${esc(b)}</td><td>${esc(c)}</td></tr>`).join("")}</tbody></table></div>`;
    el.innerHTML = h; el.dataset.done = "1";
    if (PM) wirePortMap(el, PM);
    el.querySelectorAll("a[data-vms]").forEach(a => a.onclick = e => { e.preventDefault(); const q = a.dataset.vms;
      const k = /^p\d+$/.test(q) ? ST.pages.findIndex(p => p.i === +q.slice(1)) : findFolio(q); if (k >= 0) { showTab("ms"); go(k); } });
  }).catch(e => { el.textContent = "Could not load the context page: " + e; });
}

/* ---------- port map (data/port_map.json, scripts/build_port_map.py) ---------- */
const PM_EV = { colony: ["Colony", "--e1"], quarter: ["Merchant quarter or consul", "--e2"], mission: ["Mission or bishopric", "--e3"], traveller: ["Named in a traveller's account", "--e4"] };
function portMapHTML(M) {
  const cnt = k => M.ports.filter(p => p.evidence === k).length;
  let h = `<h2>Map: where Europeans were by 1440, and the languages around them</h2>
<p>Each dot is a port or group of ports where Europeans lived, traded or travelled by 1440, coloured by the kind of evidence. Squares are the home cities the traders sailed from (added for orientation; they are not part of the sourced port list). Hover or tap a dot for the European presence and the languages spoken there; tap a language below to light up every port where Europeans met it. Positions are approximate: one point per group of ports, and dots in crowded areas (Crimea, the Aegean, south India) are spread apart, with a thin line to the true spot. Scores for each language against the Voynich are in the table after the map.</p>`;
  h += `<div class="viz-root pm-wrap"><div class="pm-legend">${Object.entries(PM_EV).map(([k, [l, v]]) => `<span><i style="background:var(${v})"></i>${esc(l)} (${cnt(k)})</span>`).join("")}<span><i class="pm-sq"></i>Home city</span></div>
<div class="pm-box"><svg class="pm-svg" viewBox="0 0 ${M.w} ${M.h}" role="img" aria-label="Map of ${M.ports.length} ports of European contact by 1440, from the Canaries to China">
<rect width="${M.w}" height="${M.h}" class="pm-sea"/>
${M.grid.map(g => `<line x1="${g.x}" x2="${g.x}" y1="0" y2="${M.h}" class="pm-grid"/>`).join("")}
${M.grid_lat.map(g => `<line y1="${g.y}" y2="${g.y}" x1="0" x2="${M.w}" class="pm-grid"/>`).join("")}
<path d="${M.land}" class="pm-land"/>
${M.grid.map(g => g.x + 34 < M.w ? `<text x="${g.x + 3}" y="${M.h - 4}" class="pm-gl">${g.lon}°E</text>` : "").join("")}
${M.grid_lat.map(g => `<text x="3" y="${g.y - 3}" class="pm-gl">${g.lat}°N</text>`).join("")}
${M.home.map(c => `<rect x="${c.x - 4.5}" y="${c.y - 4.5}" width="9" height="9" class="pm-home"><title>${esc(c.name)}</title></rect><text x="${c.name === "Florence" ? c.x + 7 : c.x - 7}" y="${c.y + (c.name === "Florence" ? 9 : 3.5)}" text-anchor="${c.name === "Florence" ? "start" : "end"}" class="pm-hl">${esc(c.name)}</text>`).join("")}
${M.ports.map(p => Math.hypot(p.x - p.tx, p.y - p.ty) > 2.5 ? `<line x1="${p.tx}" y1="${p.ty}" x2="${p.x}" y2="${p.y}" class="pm-lead"/><circle cx="${p.tx}" cy="${p.ty}" r="1.6" class="pm-true"/>` : "").join("")}
${M.ports.map((p, i) => `<g class="pm-pt" data-i="${i}" tabindex="0"><circle cx="${p.x}" cy="${p.y}" r="6.5" class="pm-hit"/><circle cx="${p.x}" cy="${p.y}" r="5.5" style="fill:var(${PM_EV[p.evidence][1]})" class="pm-dot"/></g>`).join("")}
</svg><div class="pm-tip" hidden></div></div>
<div class="pm-info fine">Tap a port for details.<span class="pm-narrow"> On a narrow screen, swipe the map sideways.</span></div>
<h3>The ${M.n_langs} languages, by number of ports where Europeans met them</h3><div class="pm-langs">${M.lang_ports.map(([l, n]) => `<button class="pm-lang" data-l="${esc(l)}">${esc(l)} <span class="muted">${n}</span></button>`).join("")}</div></div>`;
  return h;
}
function wirePortMap(el, M) {
  const svg = el.querySelector(".pm-svg"); if (!svg) return;
  const tip = el.querySelector(".pm-tip"), info = el.querySelector(".pm-info"), box = el.querySelector(".pm-box");
  const card = p => `<b>${esc(p.port)}</b><br><span class="muted">${esc(p.region)} · ${esc(PM_EV[p.evidence][0])}</span><br>${esc(p.presence)}<br><b>Languages:</b> ${p.langs.map(esc).join(", ")}`;
  const show = (g, e) => { const p = M.ports[+g.dataset.i]; tip.innerHTML = card(p); tip.hidden = false;
    const r = box.getBoundingClientRect(), d = g.querySelector(".pm-dot").getBoundingClientRect(); const sl = box.scrollLeft; let x = d.left - r.left + sl + 12, y = d.top - r.top + 12;
    if (x + 260 > r.width + sl) x = Math.max(sl + 4, d.left - r.left + sl - 268); if (y + tip.offsetHeight > r.height) y = Math.max(4, d.top - r.top - tip.offsetHeight - 6);
    tip.style.left = x + "px"; tip.style.top = y + "px"; };
  svg.querySelectorAll(".pm-pt").forEach(g => {
    g.addEventListener("pointerenter", e => show(g, e)); g.addEventListener("pointerleave", () => tip.hidden = true);
    g.addEventListener("focus", e => show(g, e)); g.addEventListener("blur", () => tip.hidden = true);
    g.addEventListener("click", () => { info.innerHTML = card(M.ports[+g.dataset.i]); svg.querySelectorAll(".pm-pt").forEach(x => x.classList.toggle("pm-sel", x === g)); });
  });
  let cur = null;
  el.querySelectorAll(".pm-lang").forEach(b => b.addEventListener("click", () => {
    const l = b.dataset.l; cur = cur === l ? null : l;
    el.querySelectorAll(".pm-lang").forEach(x => x.classList.toggle("on", x.dataset.l === cur));
    svg.classList.toggle("pm-filter", !!cur);
    svg.querySelectorAll(".pm-pt").forEach(g => g.classList.toggle("pm-on", !!cur && M.ports[+g.dataset.i].langs.includes(cur)));
    if (cur) { const ps = M.ports.filter(p => p.langs.includes(cur)); info.innerHTML = `<b>${esc(cur)}</b>: met at ${ps.length} port${ps.length > 1 ? "s" : ""}: ${ps.map(p => esc(p.port)).join("; ")}`; }
    else info.textContent = "Tap a port for details.";
  }));
}

/* ---------- affixes: every prefix and suffix, Currier A vs B (data/affixes.json, scripts/build_affix_tab.py) ---------- */
const AF = { data: null, sort: {}, q: "" };
function loadAffixes() {
  if (AF.data) return renderAffixes();
  fetch("data/affixes.json", { cache: "no-cache" }).then(r => r.json()).then(d => { AF.data = d; renderAffixes(); }).catch(e => { $("#affixes").textContent = "Could not load affixes: " + e; });
}
function afTable(id, rows, cols) {
  const st = AF.sort[id] || { k: null, d: -1 }, q = AF.q.trim();
  let R = rows.filter(r => !q || r.affix.includes(q));
  if (st.k) R = [...R].sort((a, b) => (typeof a[st.k] === "string" ? a[st.k].localeCompare(b[st.k]) : a[st.k] - b[st.k]) * st.d);
  const bar = (v, m) => `<span class="af-bar" style="width:${Math.max(1, Math.round(60 * v / m))}px"></span>`;
  const mA = Math.max(...rows.map(r => r.a_pm), 1), mB = Math.max(...rows.map(r => r.b_pm), 1), mx = Math.max(mA, mB);
  const fr = v => v >= 10 ? v.toFixed(2) : v < 0.1 ? v.toFixed(3) : v.toFixed(2);
  const rt = v => `<span class="af-r ${v >= 2 ? "af-b" : v <= 0.5 ? "af-a" : ""}">${v >= 10 ? v.toFixed(0) : v.toFixed(2)}</span>`;
  const cell = { affix: r => `<b class="mono">${esc(r.affix)}</b>`, a: r => r.a.toLocaleString(), b: r => r.b.toLocaleString(), a_pm: r => `${fr(r.a_pm)} ${bar(r.a_pm, mx)}`, b_pm: r => `${fr(r.b_pm)} ${bar(r.b_pm, mx)}`,
    ratio: r => rt(r.ratio), a_types: r => r.a_types.toLocaleString(), b_types: r => r.b_types.toLocaleString(), stems: r => r.stems.toLocaleString(), n: r => r.n, examples: r => `<span class="mono af-ex">${r.examples.map(esc).join(" ")}</span>` };
  return `<div class="standing" style="overflow-x:auto"><table class="ent-t af-t" data-af="${id}"><thead><tr>${cols.map(([k, l]) => `<th class="${k === "affix" || k === "examples" ? "" : "n"}"><button class="af-s" data-k="${k}" aria-label="sort by ${esc(l)}">${esc(l)}${st.k === k ? (st.d > 0 ? " ▲" : " ▼") : ""}</button></th>`).join("")}</tr></thead><tbody>` +
    R.map(r => `<tr>${cols.map(([k]) => `<td class="${k === "affix" || k === "examples" ? "" : "n"}">${cell[k](r)}</td>`).join("")}</tr>`).join("") + `</tbody></table></div><p class="fine" style="border:none;padding:0">${R.length} of ${rows.length} rows shown.</p>`;
}
function renderAffixes() {
  const D = AF.data, el = $("#affixes");
  const sc = [["affix", "affix"], ["a", "A words"], ["a_pm", "A per 1,000"], ["b", "B words"], ["b_pm", "B per 1,000"], ["ratio", "B:A ratio"], ["a_types", "A types"], ["b_types", "B types"], ["examples", "commonest words"]];
  const ec = [["affix", "sequence"], ["n", "units"], ["a", "A words"], ["a_pm", "A per 1,000"], ["b", "B words"], ["b_pm", "B per 1,000"], ["ratio", "B:A ratio"], ["stems", "stems"], ["examples", "commonest words"]];
  let h = `<h1>Prefixes and suffixes, Currier A and B</h1><p class="fine" style="border:none;padding:0">Updated ${esc(D.updated)}.</p>` + D.intro.map(p => `<p>${esc(p)}</p>`).join("");
  h += `<div class="ctl"><label><b>filter:</b> <input id="af-q" type="search" placeholder="e.g. ed" value="${esc(AF.q)}" autocomplete="off"></label> <span class="fine">Click a column heading to sort. Ratio colours: <span class="af-r af-b">B-heavy (≥2)</span> <span class="af-r af-a">A-heavy (≤0.5)</span>.</span></div>`;
  h += `<h2>1. Slot model: prefixes</h2><p>${esc(D.slot_note)}</p>` + afTable("sp", D.slot.prefix, sc);
  h += `<h2>2. Slot model: suffixes</h2>` + afTable("ss", D.slot.suffix, sc);
  h += `<h2>3. Every word beginning (model-free)</h2><p>${esc(D.edge_note)}</p>` + afTable("ep", D.edge.prefix, ec);
  h += `<h2>4. Every word ending (model-free)</h2>` + afTable("es", D.edge.suffix, ec);
  el.innerHTML = h;
  const q = $("#af-q"); q.addEventListener("input", () => { AF.q = q.value; const pos = q.selectionStart; renderAffixes(); const n = $("#af-q"); n.focus(); n.setSelectionRange(pos, pos); });
  el.querySelectorAll("table.af-t").forEach(t => t.querySelectorAll("button.af-s").forEach(b => b.addEventListener("click", () => {
    const id = t.dataset.af, k = b.dataset.k, st = AF.sort[id] || {}; AF.sort[id] = { k, d: st.k === k ? -st.d : (k === "affix" || k === "examples" ? 1 : -1) }; renderAffixes(); })));
}

/* ---------- image lightbox: click to open, wheel to zoom at cursor, drag to pan, click outside / Esc to close ---------- */
function openZoom(src) {
  let ov = document.getElementById("zoomOv");
  if (!ov) {
    ov = document.createElement("div"); ov.id = "zoomOv"; ov.className = "zoom-ov";
    ov.innerHTML = `<div class="zoom-box"><img alt="" draggable="false"></div><div class="zoom-hint">scroll to zoom · drag to pan · click outside or Esc to close</div>`;
    document.body.appendChild(ov);
  }
  const box = ov.querySelector(".zoom-box"), im = ov.querySelector("img");
  let s = 1, x = 0, y = 0, drag = null, moved = false;
  const apply = () => { im.style.transform = `translate(${x}px,${y}px) scale(${s})`; };
  const fit = () => { const r = box.getBoundingClientRect(); s = Math.min(r.width / im.naturalWidth, r.height / im.naturalHeight, 1); x = (r.width - im.naturalWidth * s) / 2; y = (r.height - im.naturalHeight * s) / 2; apply(); };
  im.onload = fit; im.src = src; if (im.complete && im.naturalWidth) fit();
  ov.style.display = "flex";
  box.onwheel = e => { e.preventDefault(); const r = box.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top, k = Math.exp(-e.deltaY * 0.0015), ns = Math.min(Math.max(s * k, 0.05), 12); x = mx - (mx - x) * ns / s; y = my - (my - y) * ns / s; s = ns; apply(); };
  box.onpointerdown = e => { drag = { x: e.clientX - x, y: e.clientY - y }; moved = false; box.setPointerCapture(e.pointerId); };
  box.onpointermove = e => { if (!drag) return; x = e.clientX - drag.x; y = e.clientY - drag.y; moved = true; apply(); };
  box.onpointerup = () => { drag = null; };
  const close = () => { ov.style.display = "none"; im.removeAttribute("src"); document.removeEventListener("keydown", onKey); };
  const onKey = e => { if (e.key === "Escape") close(); };
  document.addEventListener("keydown", onKey);
  ov.onclick = e => { if (!box.contains(e.target) && !moved) close(); };
  box.onclick = e => { if (e.target === box && !moved) close(); };
}

/* ---------- numbers: every apparent numeric / ordered sign sequence (data/numbers.json, scripts/build_numbers_tab.py) ---------- */
let NUMS = null;
function loadNumbers() {
  if (NUMS) return;
  fetch("data/numbers.json", { cache: "no-cache" }).then(r => r.json()).then(d => {
    NUMS = d; const el = $("#numbers");
    let h = `<h1>Numbers and sign lists</h1><p class="fine" style="border:none;padding:0">Updated ${esc(d.updated)}.</p>` + d.intro.map(p => `<p>${esc(p)}</p>`).join("");
    h += `<div class="standing"><p><b>Where things stand:</b> ${esc(d.verdict)}</p></div>`;
    h += `<h2>What was searched</h2>` + md(d.coverage.map(c => "- " + c).join("\n"));
    h += `<h2>The sequences</h2>`;
    for (const it of d.items) {
      h += `<h3>${esc(it.title)}</h3><p class="fine" style="border:none;padding:0">Scribe ${esc(it.hand)} · <a href="#" class="num-go" data-f="${esc(it.folio)}">open ${esc(it.folio)} in the viewer</a></p>`;
      h += `<p><b>Signs (EVA):</b> <span class="mono">${esc(it.seq)}</span></p><ul>${it.notes.map(n => `<li>${esc(n)}</li>`).join("")}</ul>`;
      if (it.img.length) h += `<div class="num-imgs">${it.img.map(s => { const [th, fu] = s.split("|"); return `<button class="num-zoom" data-full="${fu || th}" title="Click to enlarge; scroll to zoom, drag to pan"><img src="${th}" alt="${esc(it.folio)} detail" loading="lazy"></button>`; }).join("")}</div>`;
      for (const tb of it.tables || []) h += `<h4>${esc(tb.title)}</h4>${tb.text ? `<p class="fine" style="border:none;padding:0">${esc(tb.text)}</p>` : ""}<div style="overflow-x:auto"><table class="ent-t num-t"><thead><tr>${tb.head.map(c => `<th>${esc(c)}</th>`).join("")}</tr></thead><tbody>${tb.rows.map(r => `<tr>${r.map(c => `<td>${esc(String(c))}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
      if (it.reading) h += `<div class="ctx-box"><b>Read as numbers (f57v ring 3 = 1-17)</b>${it.reading.map(p => `<p>${esc(p)}</p>`).join("")}</div>`;
      for (const pn of it.panels || []) { const [th, fu] = pn.img.split("|");
        h += `<h4>${esc(pn.title)}</h4><p class="fine" style="border:none;padding:0">${esc(pn.text)}</p><button class="num-zoom num-wide" data-full="${fu || th}" title="Click to enlarge; scroll to zoom, drag to pan"><img src="${th}" alt="${esc(pn.title)}" loading="lazy"></button>`; }
    }
    h += `<h2>Tests across the lists</h2><div class="standing" style="overflow-x:auto"><table class="ent-t num-t"><thead><tr><th>Question</th><th>Answer</th><th>Detail</th></tr></thead><tbody>` +
      d.tests.map(t => `<tr><td>${esc(t.name)}</td><td><b>${esc(t.result)}</b></td><td>${esc(t.detail)}</td></tr>`).join("") + `</tbody></table></div>`;
    el.innerHTML = h;
    el.querySelectorAll("a.num-go").forEach(a => a.addEventListener("click", e => { e.preventDefault(); const k = findFolio(a.dataset.f); if (k >= 0) { showTab("ms"); go(k); } }));
    el.querySelectorAll("button.num-zoom").forEach(b => b.addEventListener("click", () => openZoom(b.dataset.full)));
  }).catch(e => { $("#numbers").textContent = "Could not load numbers: " + e; });
}

/* ---------- latest news (data/news.json, scripts/build_news.py) ---------- */
/* ---------- others' work (public build): data/people.json from scripts/writeup/people.json ---------- */
let peopleP = null;
function loadPeople() {
  return peopleP ??= (async () => {
    const el = $("#people");
    try {
      const P = await (await fetch("data/people.json", { cache: "no-cache" })).json();
      const VL = { excluded: "Excluded", disfavoured: "Disfavoured", param: "Refuted as tried", supported: "Supported", untested: "Not tested", underpowered: "Not found, underpowered" };
      el.innerHTML = `<h1>Others' work</h1><p>${esc(P.intro)}</p>` + P.groups.map(g => `<h2>${esc(g.label)}</h2><div class="pp-list">` + g.people.map(x =>
        `<div class="pp"><div class="pp-when">${esc(x.when)}</div><div><b>${esc(x.name)}</b>${x.verdict ? ` <span class="pp-v pp-${x.verdict}">${VL[x.verdict]}</span>` : ""}<p>${esc(x.what)}${x.status ? ` <i>${esc(x.status)}</i>` : ""}</p>` +
        (x.ours ? `<p class="pp-ours"><b>Our tests:</b> ${esc(x.ours)}</p>` : "") +
        (x.links.length ? `<p class="pp-links">${x.links.map(([t, u]) => `<a href="${esc(u)}" target="_blank" rel="noopener">${esc(t)}</a>`).join(" · ")}</p>` : "") + `</div></div>`).join("") + `</div>`).join("");
    } catch (e) { el.innerHTML = `<p class="empty">Could not load data/people.json.</p>`; peopleP = null; }
  })();
}
let NEWS = null;
const NEWS_KIND = { result: "Result", negative: "Negative result", dev: "Development", correction: "Correction", team: "Team", site: "Site" };
function loadNews() {
  if (NEWS) return;
  fetch("data/news.json", { cache: "no-cache" }).then(r => r.json()).then(d => {
    NEWS = d; const tabName = t => document.querySelector(`.tabs button[data-tab="${t}"]`)?.textContent || t;
    $("#news").innerHTML = `<h1>Latest news</h1><p class="fine" style="border:none;padding:0">What changed, newest first. Results are marked as registered tests, development work or corrections. Updated ${esc(d.updated)}.</p>` +
      d.items.map(n => `<article class="nw"><div class="nw-h"><time>${esc(n.date)}</time><span class="nw-k nw-${esc(n.kind)}">${esc(NEWS_KIND[n.kind] || n.kind)}</span></div>` +
        `<h2>${esc(n.title)}</h2><p>${esc(n.body)}</p>${n.tab ? `<a href="?tab=${esc(n.tab)}" class="nw-go" data-go="${esc(n.tab)}">Open ${esc(tabName(n.tab))} →</a>` : ""}</article>`).join("");
    $("#news").querySelectorAll("a[data-go]").forEach(a => a.onclick = e => { e.preventDefault(); showTab(a.dataset.go); window.scrollTo(0, 0); });
  }).catch(e => { $("#news").textContent = "Could not load news: " + e; });
}
