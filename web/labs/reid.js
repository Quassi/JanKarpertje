// Lab 10: mini re-ID pipeline (uitsnijden -> embedding-shortlist -> LightGlue re-rank -> top-5), met debug-panel.
import { state, onImage } from "/state.js";
import { renderPatches } from "/labs/patches.js";

const thumb = (id, w = 240) => `/api/thumb/${encodeURIComponent(id)}?w=${w}`;
const short = (id) => id.split("/").pop().replace(/^uitsnede_/, "").replace(/\.(oni|png|jpg|jpeg)/gi, "");
const post = (u, b) => fetch(u, { method: "POST", headers: { "Content-Type": "application/json" }, body: b ? JSON.stringify(b) : undefined });
const esc = (s) => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

export function mountReid(root) {
  root.innerHTML = `
  <div class="space-y-4 min-w-0">
    <div class="flex items-center gap-3">
      <div id="r-qbox" class="w-40 h-28 bg-slate-800 rounded flex items-center justify-center overflow-hidden text-xs text-slate-500">query</div>
      <div class="min-w-0">
        <div class="text-xs text-slate-400">Query: vangstfoto (zoek de plankfoto = de bron)</div>
        <div id="r-qname" class="font-semibold truncate">Kies een foto in de galerij</div>
        <div id="r-verdict" class="mt-1 text-sm"></div>
      </div>
    </div>
    <div id="r-msg" class="text-sm text-slate-400"></div>
    <div id="r-top" class="grid sm:grid-cols-2 xl:grid-cols-3 gap-3"></div>
    <div id="r-detail" class="hidden">
      <h3 class="font-semibold mb-1">Match-lijnen: <span id="r-dname" class="text-sky-300"></span></h3>
      <div class="bg-black rounded overflow-hidden"><canvas id="r-cv" class="block w-full"></canvas></div>
      <p class="text-xs text-slate-400 mt-1">Groen = inliers, rood = outliers (steekproef). Query links, galerij-foto rechts.</p>
      <div id="r-pbox" class="mt-3 bg-slate-800 rounded p-3">
        <div class="flex items-center justify-between gap-2 mb-1">
          <h3 class="font-semibold">Controle: wat matcht er echt?</h3>
          <label class="flex items-center gap-1 text-xs text-slate-300 whitespace-nowrap"><input id="r-pall" type="checkbox"> alle inliers</label>
        </div>
        <p class="text-xs text-slate-400 mb-1">Elke inlier van de gekozen kandidaat als vergrote uitsneden naast elkaar: links de query (vangst), rechts de galerij-foto, met een rode cirkel op het gematchte punt. Zelfde plek op dezelfde schub of vlek = echte match; verschillende dingen of één plek rechts voor veel punten links = valse match.</p>
        <p id="r-pcount" class="text-xs text-slate-500 mb-2"></p>
        <div id="r-patches" class="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 gap-2"></div>
      </div>
    </div>
    <div>
      <h3 class="font-semibold mb-1">Meettabel</h3>
      <p class="text-xs text-slate-400 mb-2">Alle vangst-uitsneden (die niet in de galerij zitten) als query tegen de plankfoto's in de galerij. Instellingen rechts worden gebruikt.</p>
      <button id="r-eval" class="bg-slate-600 hover:bg-slate-500 rounded px-3 py-1 text-sm disabled:opacity-40">Meet</button>
      <div id="r-evalout" class="mt-2 overflow-x-auto"></div>
    </div>
  </div>
  <div class="space-y-4 text-sm">
    <div class="bg-slate-800 rounded p-3 space-y-3">
      <button id="r-run" class="w-full bg-sky-600 hover:bg-sky-500 rounded py-1.5 disabled:opacity-40">Zoek kandidaten</button>
      <label class="block">Embedding-shortlist
        <select id="r-sl" class="w-full bg-slate-700 rounded p-1 mt-1">
          <option value="none">Geen (alle galerij-foto's vergelijken)</option>
          <option value="dinov2-base">DINOv2-base</option><option value="dinov2-small">DINOv2-small</option>
          <option value="megadescriptor-l384">MegaDescriptor-L-384</option><option value="megadescriptor-s224">MegaDescriptor-S-224</option>
          <option value="clip-b32">CLIP</option></select></label>
      <label class="block">Shortlist-grootte <b id="r-n-v">20</b><input id="r-n" type="range" min="1" max="40" value="20" class="w-full"></label>
      <label class="block">Drempel "bekend" <b id="r-t-v">12</b> inliers<input id="r-t" type="range" min="5" max="80" value="12" class="w-full"></label>
      <label class="block">Min. match-score <b id="r-ms-v">0.50</b><input id="r-ms" type="range" min="0.2" max="0.9" step="0.05" value="0.5" class="w-full"></label>
      <label class="flex items-center gap-2 text-xs"><input id="r-gv" type="checkbox"> Ook bevestigde vangsten als tijdpunt gebruiken</label>
      <label class="flex items-center gap-2 text-xs"><input id="r-zb" type="checkbox"> Rug + staartwortel als extra bewijs (trager)</label>
      <p class="text-xs text-slate-400">Boven de drempel: "waarschijnlijk bekend", eronder: "waarschijnlijk nieuw individu". Een eerlijke drempel is niet te vinden met weinig data: kijk altijd naar de lijnen.</p>
    </div>
    <div class="bg-slate-800 rounded p-3 space-y-2">
      <div class="font-semibold">Galerij: plankfoto's (bron) per individu</div>
      <div id="r-gal" class="text-xs text-slate-300 max-h-48 overflow-auto space-y-1"></div>
      <div class="flex gap-2"><button id="r-seed" class="flex-1 bg-slate-600 hover:bg-slate-500 rounded py-1 text-xs">Vul met plankfoto's (bron)</button>
        <button id="r-warm" class="flex-1 bg-slate-600 hover:bg-slate-500 rounded py-1 text-xs disabled:opacity-40" title="Berekent de features van alle galerij-foto's vooraf en bewaart ze op schijf; daarna zoeken veel sneller, ook na herstarten.">Features voorberekenen</button></div>
      <div id="r-warmmsg" class="text-xs text-slate-400"></div>
    </div>
    <div class="bg-slate-800 rounded p-3">
      <h3 class="font-semibold mb-1">Debug: stappen</h3>
      <div id="r-steps" class="text-xs text-slate-300 space-y-2">Nog niets uitgevoerd.</div>
    </div>
    <div class="bg-slate-800 rounded p-3">
      <h3 class="font-semibold mb-1">Wat zie je hier?</h3>
      <p class="text-slate-300">Alles uit de eerdere labs in één keer: de query wordt uitgesneden (Lab 7), eventueel door embeddings op een shortlist gezet (Lab 9), en daarna door lokale matching met LightGlue gerangschikt (Lab 8). Per individu telt de foto met de meeste inliers.</p>
      <h3 class="font-semibold mt-3 mb-1">Probeer dit</h3>
      <ul class="list-disc ml-5 text-slate-300 space-y-1">
        <li>Kies een vangstfoto als query: komt de juiste plankfoto (de bron) bovenaan?</li>
        <li>Zet een embedding-shortlist aan met grootte 6 en kijk of de juiste vis weggefilterd wordt.</li>
        <li>Voeg een foto toe als nieuw individu en zoek hem daarna met een andere foto van dezelfde vis.</li>
        <li>Bekijk de match-lijnen van een goede en een twijfelachtige kandidaat.</li>
      </ul>
    </div>
  </div>`;

  const $ = (id) => root.querySelector("#r-" + id);
  const cv = $("cv"), ctx = cv.getContext("2d");
  let res = null, sel = null, query = state.image?.id ?? null;
  const imgs = { a: new Image(), b: new Image() };

  async function loadGal() {
    const g = await (await fetch("/api/reid/gallery")).json();
    $("gal").innerHTML = `<div>${g.images} foto's, ${g.individuals.length} individuen</div>` + g.individuals.map(i =>
      `<div><b>${esc(i.id)}</b>: ${i.images.map(x => `<span class="inline-block ${/^vangst\//.test(x) ? "bg-amber-900" : "bg-emerald-900"} rounded px-1 mr-1 cursor-default" title="${esc(x)}">${esc(short(x).replace(/^vangst_?-?/, "v").replace(/^plank_?-?/, "p"))}<button data-rm="${esc(x)}" class="ml-1 text-slate-400 hover:text-red-400" title="uit galerij halen">×</button></span>`).join("")}</div>`).join("");
    for (const b of $("gal").querySelectorAll("[data-rm]")) b.onclick = async () => { await post("/api/reid/remove?image_id=" + encodeURIComponent(b.dataset.rm)); loadGal(); };
  }
  // voortgang van een lopende zoekactie of voorberekening (poll)
  let pollTimer = null;
  function startPoll(kind, label) {
    clearInterval(pollTimer);
    const tick = async () => {
      try {
        const p = await (await fetch("/api/reid/progress")).json();
        if (!p.running) return;
        const eta = p.eta != null ? `, nog ~${Math.round(p.eta)} s` : "";
        const t = `${label}: ${p.done}/${p.total}${eta}`;
        (kind === "warmup" ? $("warmmsg") : $("msg")).textContent = t;
      } catch { /* negeren */ }
    };
    pollTimer = setInterval(tick, 700); tick();
  }
  const stopPoll = () => clearInterval(pollTimer);
  $("warm").onclick = async () => {
    const btn = $("warm"); btn.disabled = true; $("warmmsg").textContent = "Starten…";
    await post("/api/reid/warmup"); startPoll("warmup", "Features");
    const wait = setInterval(async () => {
      const p = await (await fetch("/api/reid/progress")).json();
      if (!p.running) { clearInterval(wait); stopPoll(); btn.disabled = false; $("warmmsg").textContent = p.error ? "Fout: " + p.error : `Klaar: ${p.done} foto's voorberekend in ${Math.round(p.elapsed || 0)} s.`; }
    }, 1000);
  };
  $("seed").onclick = async () => { await post("/api/reid/seed?kind=plank"); loadGal(); };
  loadGal();

  let queryIsPlank = false;
  function setQuery(id, im) {
    query = id; res = null; sel = null;
    queryIsPlank = !!id && (im?.role ?? (/(^|\/)plank/i.test(id) ? "plank" : "")) === "plank";
    $("qname").textContent = id ?? "Kies een foto in de galerij";
    $("qbox").innerHTML = id ? `<img src="${thumb(id, 200)}" class="max-h-28 max-w-40" alt="">` : "query";
    $("top").innerHTML = ""; $("verdict").textContent = ""; $("detail").classList.add("hidden"); $("msg").textContent = "";
    $("run").disabled = queryIsPlank;
    if (queryIsPlank) plankHint(id);
  }
  // Een plankfoto is de bron en hoort in de galerij; als query zoeken we de plankfoto bij een VANGSTfoto.
  async function plankHint(id) {
    const fish = (id.split("/").pop().match(/(?<!\d)(\d{2,3})(?!\d)/) || [])[1];
    $("msg").innerHTML = `<span class="text-amber-400">Dit is een plankfoto (de bron). Lab 10 zoekt de plankfoto bij een <b>vangstfoto</b>: kies een vangstfoto in de galerij links.</span>`;
    try {
      const all = await (await fetch("/api/images")).json();
      const mine = all.filter(i => i.role === "vangst" && i.cutout && i.fish === fish).slice(0, 6);
      if (id !== query) return;                       // intussen een andere foto gekozen
      if (mine.length) {
        $("msg").innerHTML += `<div class="mt-1 text-slate-300">Vangstfoto's van vis ${esc(fish)}: ` + mine.map(i =>
          `<button data-q="${esc(i.id)}" class="underline text-sky-300 hover:text-sky-200 mr-2">${esc(short(i.id))}${i.date ? " (" + i.date.slice(0, 4) + ")" : ""}</button>`).join("") + `</div>`;
        for (const b of $("msg").querySelectorAll("[data-q]")) b.onclick = () => setQuery(b.dataset.q, mine.find(i => i.id === b.dataset.q));
      }
    } catch { /* hint is een gemak */ }
  }
  onImage((im) => setQuery(im.id, im));
  if (query) setQuery(query, state.image);

  $("ms").oninput = () => { $("ms-v").textContent = (+$("ms").value).toFixed(2); };
  $("n").oninput = () => { $("n-v").textContent = $("n").value; };
  $("t").oninput = () => { $("t-v").textContent = $("t").value; if (res) renderVerdict(); };

  const params = () => ({ shortlist_model: $("sl").value, shortlist_n: +$("n").value, min_inliers: +$("t").value, min_score: +$("ms").value, regions: $("zb").checked ? "bonus" : "none", gallery_roles: $("gv").checked ? ["plank", "vangst"] : ["plank"] });

  $("run").onclick = async () => {
    if (!query) { $("msg").textContent = "Kies eerst een foto in de galerij."; return; }
    const btn = $("run"); btn.disabled = true; $("msg").textContent = "Pipeline draait… (eerste keer kan dit ~1 min duren door modellen laden en features berekenen)";
    $("top").innerHTML = ""; $("detail").classList.add("hidden");
    startPoll("query", "Zoeken (paren)");
    try {
      const r = await post("/api/reid/query", { image_id: query, top_k: 5, ...params() });
      if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
      res = await r.json(); $("msg").textContent = `Klaar in ${(res.total_ms / 1000).toFixed(1)} s.`;
      if (res.query !== query) { query = res.query; $("qname").textContent = res.query; $("qbox").innerHTML = `<img src="${thumb(res.query, 200)}" class="max-h-28 max-w-40" alt="">`; }
      renderVerdict(); renderTop(); renderSteps(); if (res.top.length) select(0);
    } catch (e) { $("msg").textContent = "Fout: " + e.message; }
    stopPoll(); btn.disabled = false;
  };

  function renderVerdict() {
    const t = +$("t").value, best = res.top[0]?.inliers ?? 0, known = best >= t;
    const truth = res.query_group ? ` · bestandsnaam zegt vis ${res.query_group}: ${res.correct_top1 ? "✅ #1 klopt" : "❌ #1 klopt niet"}` : "";
    $("verdict").innerHTML = known
      ? `<span class="text-emerald-400 font-semibold">Waarschijnlijk bekend: ${esc(res.top[0].individual)}</span> <span class="text-slate-400">(${best} inliers ≥ ${t})${truth}</span>`
      : `<span class="text-amber-400 font-semibold">Waarschijnlijk nieuw individu</span> <span class="text-slate-400">(beste: ${best} inliers < ${t})${truth}</span>`;
  }

  function renderTop() {
    const max = Math.max(1, ...res.top.map(t => t.inliers));
    $("top").innerHTML = res.top.map((t, i) => `
      <div class="bg-slate-800 rounded p-2 border-2 ${i === 0 ? "border-sky-500" : "border-transparent"} cursor-pointer" data-i="${i}">
        <div class="flex justify-between items-baseline"><span class="font-semibold">#${t.rank} · vis ${esc(t.individual)}${res.query_group === t.individual ? " ✅" : ""}</span><span class="text-xs text-slate-400">${t.inliers} inliers</span></div>
        <div class="text-[11px] text-slate-400">plankfoto ${t.plank_date ? t.plank_date.slice(0, 10).split("-").reverse().join("-") : "datum onbekend"}${t.years != null ? ` · ${String(t.years.toFixed(1)).replace(".", ",")} jaar verschil` : ""}</div>
        <div class="h-24 flex items-center justify-center bg-slate-900 rounded my-1"><img src="${thumb(t.plank ?? t.image)}" class="max-h-24 max-w-full" alt="" title="${esc(t.plank ? 'plankfoto (bron)' : 'beste foto')}"></div>
        <div class="h-2 bg-slate-700 rounded"><div class="h-2 rounded bg-emerald-500" style="width:${100 * t.inliers / max}%"></div></div>
        <div class="text-xs text-slate-400 mt-1 truncate" title="${esc(t.photos.map(p => short(p.id) + ': ' + p.inliers).join(', '))}">${t.photos.length} foto('s): ${esc(t.photos.map(p => p.inliers).join(" / "))} inliers${t.embed != null ? " · embed " + t.embed.toFixed(2) : ""}</div>
        <div class="flex gap-1 mt-2">
          <button data-yes="${i}" class="flex-1 bg-emerald-700 hover:bg-emerald-600 rounded py-1 text-xs">Dit is hem</button>
        </div>
      </div>`).join("") + `
      <div class="bg-slate-800 rounded p-2 flex flex-col justify-center gap-2 border-2 border-dashed border-slate-600">
        <div class="text-sm font-semibold">Geen van deze?</div>
        <input id="r-newid" type="text" placeholder="id nieuw individu (bv. 620)" class="bg-slate-700 rounded p-1 text-sm">
        <button id="r-new" class="bg-amber-700 hover:bg-amber-600 rounded py-1 text-sm">Nieuw individu</button>
      </div>`;
    for (const el of $("top").querySelectorAll("[data-i]")) el.onclick = (e) => { if (!e.target.closest("button,input")) select(+el.dataset.i); };
    for (const b of $("top").querySelectorAll("[data-yes]")) b.onclick = () => addToGallery(res.top[+b.dataset.yes].individual);
    $("new").onclick = () => { const v = $("newid").value.trim(); if (!v) { $("msg").textContent = "Geef een id voor het nieuwe individu."; return; } addToGallery(v); };
  }

  async function addToGallery(ind) {
    const r = await post("/api/reid/add", { image_id: res.query, individual: ind });
    if (!r.ok) { $("msg").textContent = "Fout: " + (await r.json()).detail; return; }
    $("msg").textContent = `Query toegevoegd aan de galerij als individu "${ind}".`; loadGal();
  }

  function renderSteps() {
    $("steps").innerHTML = res.steps.map(s => `<div><div class="font-semibold text-slate-200">${esc(s.step)} <span class="text-slate-500 font-normal">${s.ms} ms</span></div>
      <div class="text-slate-400">${Object.entries(s.detail).map(([k, v]) => `${esc(k)}: <span class="text-slate-300">${esc(typeof v === "object" ? JSON.stringify(v) : v)}</span>`).join(" · ")}</div></div>`).join("");
  }

  function select(i) {
    sel = i; const t = res.top[i];
    for (const el of $("top").querySelectorAll("[data-i]")) el.classList.toggle("border-sky-500", +el.dataset.i === i), el.classList.toggle("border-transparent", +el.dataset.i !== i);
    $("detail").classList.remove("hidden"); $("dname").textContent = `vis ${t.individual} (${short(t.image)}): ${t.inliers} inliers van ${t.matches} matches`;
    let n = 0; const done = () => { if (++n === 2) { drawMatch(); showPatches(); } };
    imgs.a.onload = done; imgs.b.onload = done; imgs.a.src = "/images/" + res.query; imgs.b.src = "/images/" + t.image;
  }

  // "wat matcht er echt?": de inliers van de gekozen kandidaat als vergrote uitsneden (gedeeld met Lab 8)
  function showPatches() {
    if (sel == null || !res) return;
    const t = res.top[sel];
    const r = renderPatches($("patches"), imgs.a, imgs.b, t.match.matches, { all: $("pall").checked });
    $("pcount").textContent = r.total ? `${r.shown} van ${r.total} inliers getoond (hoogste score eerst)` : "Geen inliers voor deze kandidaat: niets om te vergelijken.";
  }
  $("pall").onchange = showPatches;

  function drawMatch() {
    const t = res.top[sel], A = imgs.a, B = imgs.b; if (!A.naturalWidth || !B.naturalWidth) return;
    const W = cv.parentElement.clientWidth || 800, gap = 8, hh = (W - gap) / (A.naturalWidth / A.naturalHeight + B.naturalWidth / B.naturalHeight);
    const wa = hh * A.naturalWidth / A.naturalHeight, wb = hh * B.naturalWidth / B.naturalHeight, sa = wa / t.match.image_a.width, sb = wb / t.match.image_b.width;
    cv.width = W; cv.height = Math.round(hh); ctx.fillStyle = "#000"; ctx.fillRect(0, 0, W, hh);
    ctx.drawImage(A, 0, 0, wa, hh); ctx.drawImage(B, wa + gap, 0, wb, hh);
    for (const pass of [false, true]) {
      ctx.strokeStyle = pass ? "rgba(34,197,94,.9)" : "rgba(239,68,68,.5)"; ctx.lineWidth = 1; ctx.beginPath();
      for (const m of t.match.matches) if (m.inlier === pass) { ctx.moveTo(m.a[0] * sa, m.a[1] * sa); ctx.lineTo(wa + gap + m.b[0] * sb, m.b[1] * sb); }
      ctx.stroke();
    }
  }
  window.addEventListener("resize", () => { if (res && sel != null) drawMatch(); });

  $("eval").onclick = async () => {
    const btn = $("eval"); btn.disabled = true; $("evalout").textContent = "Meten… (kan een paar minuten duren)";
    try {
      const r = await post("/api/reid/eval", params());
      if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
      const d = await r.json();
      $("evalout").innerHTML = `<table class="text-xs w-full"><thead><tr class="text-left text-slate-400"><th class="pr-2">query</th><th class="pr-2 text-right">jaren na plank</th><th class="pr-2 text-right">juiste vis: inliers</th><th class="pr-2 text-right">beste andere</th><th class="pr-2 text-right">positie</th><th class="pr-2">oordeel</th><th>top-1</th></tr></thead><tbody>` +
        d.rows.map(x => `<tr class="border-t border-slate-800"><td class="pr-2">${esc(short(x.query))}</td><td class="pr-2 text-right tabular-nums">${x.years != null ? String(x.years.toFixed(1)).replace(".", ",") : "?"}</td><td class="pr-2 text-right tabular-nums">${x.own}</td><td class="pr-2 text-right tabular-nums">${x.best_other}</td><td class="pr-2 text-right">${x.rank ?? "niet in shortlist"}${x.rank ? " van " + x.of : ""}</td><td class="pr-2">${x.verdict}</td><td>${x.rank === 1 ? "✅" : "❌"}</td></tr>`).join("") +
        `</tbody></table><p class="text-sm mt-2"><b>Top-1: ${d.top1} van ${d.n} · top-5: ${d.top5} van ${d.n}</b> (shortlist: ${esc(d.shortlist)}${d.shortlist === "none" ? "" : " " + d.shortlist_n})</p>`;
    } catch (e) { $("evalout").textContent = "Fout: " + e.message; }
    btn.disabled = false;
  };
}
