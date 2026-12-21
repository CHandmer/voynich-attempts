/* Public dashboard glue: sizes the embedded summary.html views and routes their internal links (#explore/f2r -> viewer, etc.). */
addEventListener("message", e => {
  const d = e.data || {};
  if (d.voyH) document.querySelectorAll("iframe[data-src]").forEach(f => { if (f.contentWindow === e.source) f.style.height = (d.voyH + 12) + "px"; });
  if (d.voyTab) { showTab(d.voyTab); return; }
  if (!d.voyNav) return;
  const h = d.voyNav;
  if (h.startsWith("#explore/f")) { const k = findFolio("f" + h.slice(10)); if (k >= 0) { go(k); showTab("ms"); } return; }
  const to = { "#explore": "tools", "#tools": "tools", "#findings": "overview", "#code": "code", "#manuscript": "intro" }[h];
  if (to) showTab(to);
  if (d.q) { const f = document.querySelector("#tab-tools iframe"); const send = () => f.contentWindow.postMessage({ voySearch: d.q }, "*");
    if (f.dataset.ready) send(); else f.addEventListener("load", () => { f.dataset.ready = 1; setTimeout(send, 300); }, { once: true }); }
});
document.querySelectorAll("iframe[data-src]").forEach(f => f.addEventListener("load", () => { f.dataset.ready = 1; }));
