// Lab 9: embeddings, "lijkt op"-ranglijst, 2D-kaart (PCA), CLIP-tekstzoeken en een meettabel (plank -> vangst).
import { state, onImage } from "/state.js";

const PALETTE = ["#38bdf8","#f472b6","#facc15","#4ade80","#fb923c","#a78bfa","#f87171","#2dd4bf","#e879f9","#a3e635","#60a5fa","#fbbf24"];
const thumb = (id, w = 240) => `/api/thumb/${encodeURIComponent(id)}?w=${w}`;
const short = (id) => id.split("/").pop().replace(/^uitsnede_/, "↳ ").replace(/\.(oni|png|jpg|jpeg)/gi, "");

export function mountEmbed(root) {
  root.innerHTML = `
  <div class="space-y-4 min-w-0">
    <div>
      <div class="flex items-center gap-3 mb-2">
        <div id="e-qbox" class="w-28 h-20 bg-slate-800 rounded flex items-center justify-center overflow-hidden"></div>
        <div><div class="text-xs text-slate-400">Query</div><div id="e-qname" class="font-semibold">Kies een foto in de galerij</div></div>
      </div>
      <div id="e-results" class="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-2"></div>
      <p id="e-msg" class="text-sm text-slate-400 mt-2"></p>
    </div>
    <div>
      <h3 class="font-semibold mb-1">2D-kaart <span class="text-xs font-normal text-slate-400">(PCA; kleur = vis-nummer uit de bestandsnaam)</span></h3>
      <div class="relative bg-slate-950 rounded overflow-hidden"><canvas id="e-map" class="block w-full" style="height:420px"></canvas>
        <div id="e-tip" class="absolute pointer-events-none hidden bg-black/80 text-xs px-2 py-1 rounded"></div></div>
    </div>
    <div>
      <h3 class="font-semibold mb-1">Meettabel: klopt de juiste vis?</h3>
      <p class="text-xs text-slate-400 mb-2">Elke vangst-uitsnede (query) tegen alle plank-uitsneden (bron). Per vis telt de beste foto (hoogste cosine). Juiste vis moet bovenaan staan.</p>
      <button id="e-eval" class="bg-slate-600 hover:bg-slate-500 rounded px-3 py-1 text-sm">Bereken voor dit model</button>
      <div id="e-evalout" class="mt-2 overflow-x-auto"></div>
    </div>
  </div>
  <div class="space-y-4 text-sm">
    <div class="bg-slate-800 rounded p-3 space-y-3">
      <label class="block">Model <select id="e-model" class="w-full bg-slate-700 rounded p-1 mt-1"></select></label>
      <div id="e-idx" class="text-xs text-slate-300"></div>
      <button id="e-index" class="w-full bg-sky-600 hover:bg-sky-500 rounded py-1.5 disabled:opacity-40">Indexeer galerij</button>
      <div class="h-2 bg-slate-700 rounded overflow-hidden hidden" id="e-pbar"><div id="e-pfill" class="h-2 bg-sky-400" style="width:0%"></div></div>
      <label class="block">Zoek in <select id="e-scope" class="w-full bg-slate-700 rounded p-1 mt-1">
        <option value="uitsnede">uitsneden (alleen de vis)</option><option value="origineel">originele foto's</option><option value="all">alles</option></select></label>
      <label class="block">Aantal resultaten <b id="e-k-v">12</b><input id="e-k" type="range" min="3" max="30" value="12" class="w-full"></label>
      <div class="border-t border-slate-700 pt-3 space-y-2">
        <div class="font-semibold">Tekst-zoeken (CLIP)</div>
        <input id="e-text" type="text" placeholder="bv. a fish on grass" class="w-full bg-slate-700 rounded p-1">
        <button id="e-tsearch" class="w-full bg-slate-600 hover:bg-slate-500 rounded py-1">Zoek op tekst</button>
      </div>
    </div>
    <div class="bg-slate-800 rounded p-3">
      <h3 class="font-semibold mb-1">Wat zie je hier?</h3>
      <p class="text-slate-300">Een embedding is een rij getallen die de "inhoud" van een foto samenvat. Foto's die op elkaar lijken liggen dichtbij elkaar; cosine similarity (1 = gelijk) meet die afstand. Groen omrand = zelfde vis (volgens het nummer in de bestandsnaam).</p>
      <h3 class="font-semibold mt-3 mb-1">Probeer dit</h3>
      <ul class="list-disc ml-5 text-slate-300 space-y-1">
        <li>Klik een uitsnede aan en kijk of dezelfde vis bovenaan komt. Vergelijk DINOv2 met MegaDescriptor.</li>
        <li>Zoek in "originele foto's" i.p.v. "uitsneden": helpt het weghalen van de achtergrond?</li>
        <li>Op de kaart: vormen de foto's van één vis (zelfde kleur) een groepje?</li>
        <li>Vis 606 faalde bij matching: komt hij hier wel goed uit?</li>
        <li>CLIP: zoek "a hand holding a fish" of "a fish on grass".</li>
      </ul>
    </div>
  </div>`;

  const $ = (id) => root.querySelector("#e-" + id);
  let query = state.image?.id ?? null, models = [], mapData = null, hoverPt = null, thumbs = {}, poll = null;
  const post = (u, b) => fetch(u, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(b) });

  async function loadModels() {
    models = await (await fetch("/api/embed/models")).json();
    const keep = $("model").value;
    $("model").innerHTML = models.map(m => `<option value="${m.name}">${m.desc}</option>`).join("");
    $("model").value = keep || "dinov2-small"; if (!$("model").value) $("model").selectedIndex = 0;
    showIdx();
  }
  const cur = () => models.find(m => m.name === $("model").value);
  function showIdx() {
    const m = cur(); if (!m) return;
    $("idx").textContent = `Geïndexeerd: ${m.indexed} foto's van ${m.gallery} in de galerij` + (m.error ? ` — FOUT: ${m.error}` : "");
  }
  loadModels();

  function setQuery(id) {
    query = id; $("qname").textContent = id ?? "Kies een foto in de galerij";
    $("qbox").innerHTML = id ? `<img src="${thumb(id, 160)}" class="max-h-20 max-w-28" alt="">` : "";
    if (id) search(); drawMap();
  }
  onImage((im) => setQuery(im.id));

  async function search() {
    if (!query) return;
    $("msg").textContent = "Zoeken… (eerste keer laadt/downloadt het model)";
    try {
      const r = await post("/api/similar", { image_id: query, model: $("model").value, k: +$("k").value, scope: $("scope").value });
      if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
      const res = await r.json(); renderResults(res.results, res);
      $("msg").textContent = res.results.length ? `${res.model} · ${res.results.length} resultaten uit ${res.indexed} geïndexeerde foto's` : "Niets gevonden: indexeer eerst de galerij.";
      loadModels();
    } catch (e) { $("msg").textContent = "Fout: " + e.message; }
  }

  function renderResults(list, meta) {
    $("results").innerHTML = list.map((r, i) => `
      <div class="rounded overflow-hidden bg-slate-800 border-2 cursor-pointer ${r.same ? "border-emerald-500" : "border-transparent"}" data-id="${r.id}">
        <div class="h-24 flex items-center justify-center bg-slate-900"><img src="${thumb(r.id)}" class="max-h-24 max-w-full" loading="lazy" alt=""></div>
        <div class="px-2 py-1 text-xs flex justify-between gap-1"><span class="truncate" title="${r.id}">${i + 1}. ${short(r.id)}</span><span class="tabular-nums">${r.score.toFixed(3)}</span></div>
      </div>`).join("");
    for (const el of $("results").children) el.onclick = () => setQuery(el.dataset.id);
  }

  $("k").oninput = () => { $("k-v").textContent = $("k").value; };
  $("k").onchange = $("scope").onchange = () => { search(); loadMap(); };
  $("model").onchange = () => { showIdx(); search(); loadMap(); $("evalout").innerHTML = ""; };

  $("index").onclick = async () => {
    const name = $("model").value, btn = $("index"); btn.disabled = true; $("pbar").classList.remove("hidden");
    await post("/api/embed/index", { model: name });
    poll = setInterval(async () => {
      const st = await (await fetch("/api/embed/status?model=" + name)).json();
      $("pfill").style.width = st.total ? (100 * st.done / st.total) + "%" : "5%";
      $("idx").textContent = st.running ? `Bezig… ${st.done}/${st.total} (model laden kan even duren)` : "";
      if (!st.running) {
        clearInterval(poll); btn.disabled = false; $("pbar").classList.add("hidden");
        if (st.error) $("idx").textContent = "FOUT: " + st.error; else $("msg").textContent = `Klaar in ${st.seconds} s.`;
        await loadModels(); search(); loadMap();
      }
    }, 800);
  };

  $("tsearch").onclick = async () => {
    const q = $("text").value.trim(); if (!q) return;
    $("msg").textContent = "CLIP zoekt… (laadt eerst het model en indexeert de galerij)"; $("qname").textContent = "tekst: " + q; $("qbox").innerHTML = "";
    try {
      const r = await post("/api/embed/text", { query: q, k: +$("k").value, scope: $("scope").value });
      if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
      const res = await r.json(); renderResults(res.results); $("msg").textContent = `CLIP · "${q}" · ${res.results.length} resultaten`; loadModels();
    } catch (e) { $("msg").textContent = "Fout: " + e.message; }
  };
  $("text").onkeydown = (e) => { if (e.key === "Enter") $("tsearch").click(); };

  // ---- 2D-kaart ----
  const cv = $("map"), ctx = cv.getContext("2d");
  const groups = () => [...new Set((mapData?.points ?? []).map(p => p.group))].sort();
  const colorOf = (g) => g == null ? "#94a3b8" : PALETTE[groups().indexOf(g) % PALETTE.length];

  async function loadMap() {
    const r = await fetch(`/api/embed/map?model=${$("model").value}&scope=${$("scope").value}`);
    mapData = r.ok ? await r.json() : null; layout();
    for (const p of mapData?.points ?? []) if (!thumbs[p.id]) { const im = new Image(); im.onload = drawMap; im.src = thumb(p.id, 96); thumbs[p.id] = im; }
    drawMap();
  }
  let pos = [];
  function layout() {
    const W = cv.clientWidth, H = cv.clientHeight, pad = 40, pts = mapData?.points ?? [];
    cv.width = W; cv.height = H;
    if (!pts.length) { pos = []; return; }
    const xs = pts.map(p => p.x), ys = pts.map(p => p.y), x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    pos = pts.map(p => ({ p, X: pad + (W - 2 * pad) * (p.x - x0) / ((x1 - x0) || 1), Y: pad + (H - 2 * pad) * (p.y - y0) / ((y1 - y0) || 1) }));
  }
  function drawMap() {
    layout(); ctx.clearRect(0, 0, cv.width, cv.height);
    if (!pos.length) { ctx.fillStyle = "#94a3b8"; ctx.font = "13px sans-serif"; ctx.fillText("Nog geen embeddings: klik op 'Indexeer galerij'.", 16, 28); return; }
    ctx.font = "11px sans-serif";
    for (const { p, X, Y } of pos) {
      const im = thumbs[p.id], s = (hoverPt === p || query === p.id) ? 56 : 40;
      let w = s, h = s;
      if (im?.complete && im.naturalWidth) { const r = im.naturalWidth / im.naturalHeight; if (r > 1) h = s / r; else w = s * r; ctx.drawImage(im, X - w / 2, Y - h / 2, w, h); }
      ctx.lineWidth = query === p.id ? 3 : 2; ctx.strokeStyle = colorOf(p.group); ctx.strokeRect(X - w / 2, Y - h / 2, w, h);
      ctx.fillStyle = colorOf(p.group); ctx.fillText(p.group ?? "", X - w / 2, Y + h / 2 + 11);
    }
    if (mapData.explained) { ctx.fillStyle = "#64748b"; ctx.fillText(`PCA: as1 ${(mapData.explained[0] * 100).toFixed(0)}%, as2 ${(mapData.explained[1] * 100).toFixed(0)}% van de variatie`, 8, cv.height - 6); }
  }
  cv.onmousemove = (e) => {
    const r = cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    const h = pos.find(({ X, Y }) => Math.abs(X - x) < 24 && Math.abs(Y - y) < 24)?.p ?? null;
    if (h !== hoverPt) { hoverPt = h; drawMap(); }
    const tip = $("tip"); tip.classList.toggle("hidden", !h); if (h) { tip.textContent = h.id; tip.style.left = Math.min(x + 12, r.width - 200) + "px"; tip.style.top = y + 12 + "px"; }
  };
  cv.onclick = () => { if (hoverPt) setQuery(hoverPt.id); };
  window.addEventListener("resize", drawMap);
  loadMap();

  // ---- meettabel ----
  $("eval").onclick = async () => {
    $("evalout").textContent = "Berekenen… (indexeert eerst de hele galerij als dat nog niet gebeurd is)";
    try {
      const r = await fetch("/api/embed/eval?model=" + $("model").value);
      if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
      const d = await r.json();
      $("evalout").innerHTML = `<table class="text-xs w-full"><thead><tr class="text-left text-slate-400"><th class="pr-2">vangst van vis</th><th class="pr-2 text-right">juiste plankfoto</th><th class="pr-2 text-right">beste andere (vis)</th><th class="pr-2 text-right">marge</th><th class="pr-2 text-right">positie</th><th>top-1</th></tr></thead><tbody>` +
        d.rows.map(x => `<tr class="border-t border-slate-800"><td class="pr-2">${x.group}</td><td class="pr-2 text-right tabular-nums">${x.own.toFixed(3)}</td><td class="pr-2 text-right tabular-nums">${x.best_other.toFixed(3)} (${x.best_other_group})</td><td class="pr-2 text-right tabular-nums ${x.margin < 0 ? "text-red-400" : "text-emerald-400"}">${x.margin >= 0 ? "+" : ""}${x.margin.toFixed(3)}</td><td class="pr-2 text-right">${x.rank} van ${x.of}</td><td>${x.rank === 1 ? "✅" : "❌"}</td></tr>`).join("") +
        `</tbody></table><p class="text-sm mt-2"><b>Top-1: ${d.top1} van ${d.n}</b></p>`;
    } catch (e) { $("evalout").textContent = "Fout: " + e.message; }
  };
  if (query) setQuery(query);
}
