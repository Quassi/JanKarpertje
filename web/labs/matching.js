// Lab 8: twee foto's naast elkaar, keypoints als stipjes, matches als lijnen (inliers groen, outliers rood).
import { state, onImage } from "/state.js";
import { renderPatches } from "/labs/patches.js";

export function mountMatching(root) {
  root.innerHTML = `
  <div>
    <div id="m-wrap" class="bg-black rounded overflow-hidden"><canvas id="m-cv" class="block w-full"></canvas></div>
    <p id="m-status" class="text-sm text-slate-400 mt-2">Kies foto A en B en klik op Match.</p>
  </div>
  <div class="space-y-4 text-sm">
    <div class="bg-slate-800 rounded p-3 space-y-3">
      <div class="grid grid-cols-2 gap-2">
        <label class="block">Foto A <select id="m-a" class="w-full bg-slate-700 rounded p-1 mt-1"></select></label>
        <label class="block">Foto B <select id="m-b" class="w-full bg-slate-700 rounded p-1 mt-1"></select></label>
      </div>
      <label class="block">Methode <select id="m-method" class="w-full bg-slate-700 rounded p-1 mt-1"></select></label>
      <p id="m-warn" class="hidden text-amber-400 text-xs">Neuraal: eerste keer laadt/downloadt het model (kan even duren); op CPU ~1–5 s per paar.</p>
      <label id="m-ratio-row" class="block">Ratio-test <b id="m-ratio-v">0.75</b>
        <input id="m-ratio" type="range" min="0.4" max="0.95" step="0.01" value="0.75" class="w-full"></label>
      <label id="m-score-row" class="block hidden">Min. match-score <b id="m-score-v">0.50</b>
        <input id="m-score" type="range" min="0" max="0.95" step="0.01" value="0.5" class="w-full"></label>
      <label class="block">RANSAC-drempel <b id="m-px-v">5</b> px
        <input id="m-px" type="range" min="1" max="20" step="1" value="5" class="w-full"></label>
      <label class="block">Positie-tolerantie <b id="m-pos-v">0.06</b>
        <input id="m-pos" type="range" min="0" max="0.3" step="0.02" value="0.06" class="w-full">
        <span class="text-xs text-slate-400">Alleen matches op ongeveer dezelfde plek van de vis (in % lichaamslengte, vereist PNG-uitsnede). Probeer 0,06.</span></label>
      <label class="block">Zones op de vis
        <select id="m-reg" class="w-full bg-slate-700 rounded p-1 mt-1">
          <option value="none">Hele vis</option>
          <option value="dorsal">Alleen rugschubben</option>
          <option value="tail">Alleen staartwortel (voor de staartvin)</option>
          <option value="both">Rugschubben + staartwortel</option>
          <option value="bonus">Hele vis + rug + staartwortel (extra bewijs)</option>
        </select>
        <span class="text-xs text-slate-400">Vereist PNG-uitsnede. Alleen zones verliest echte matches (kop, flank); 'extra bewijs' houdt de hele vis en voegt de zones erbij.</span></label>
      <label class="block">RANSAC-model
        <select id="m-geo" class="w-full bg-slate-700 rounded p-1 mt-1">
          <option value="homography">Homografie (strikt, vlak object)</option>
          <option value="affine">Gelijkvormigheid (rotatie+schaal, tussenweg)</option>
          <option value="fundamental">Fundamentaalmatrix (losser, 3D)</option>
        </select></label>
      <label class="block">Resolutie (lange zijde)
        <select id="m-side" class="w-full bg-slate-700 rounded p-1 mt-1">
          <option value="1024">1024 px (snel)</option>
          <option value="1536" selected>1536 px</option>
          <option value="2048">2048 px (detail, trager)</option>
        </select></label>
      <label class="flex items-center gap-2 text-xs"><input id="m-mask" type="checkbox" checked> Alleen binnen het object (PNG-uitsnede: rand-punten weg)</label>
      <label class="flex items-center gap-2 text-xs"><input id="m-clahe" type="checkbox" checked> Contrast normaliseren (CLAHE: donker vs. overbelicht)</label>
      <button id="m-run" class="w-full bg-sky-600 hover:bg-sky-500 rounded py-1.5 disabled:opacity-40">Match</button>
      <div class="space-y-1 text-xs">
        <label class="flex items-center gap-2"><input id="m-kp" type="checkbox" checked> Keypoints (stipjes)</label>
        <label class="block">Stipgrootte <b id="m-kps-v">1</b> px <input id="m-kps" type="range" min="1" max="14" step="1" value="1" class="w-full"></label>
        <label class="flex items-center gap-2"><input id="m-in" type="checkbox" checked> Inliers (groen)</label>
        <label class="flex items-center gap-2"><input id="m-out" type="checkbox" checked> Outliers (rood)</label>
      </div>
    </div>
    <div id="m-stats" class="bg-slate-800 rounded p-3 hidden">
      <div class="grid grid-cols-3 gap-2 text-center">
        <div><div id="m-n-kp" class="text-lg font-semibold"></div><div class="text-xs text-slate-400">keypoints A / B</div></div>
        <div><div id="m-n-m" class="text-lg font-semibold"></div><div class="text-xs text-slate-400">matches</div></div>
        <div><div id="m-n-i" class="text-lg font-semibold text-emerald-400"></div><div class="text-xs text-slate-400">inliers</div></div>
      </div>
      <div id="m-info" class="text-xs text-slate-400 mt-2"></div>
    </div>
    <div id="m-pbox" class="bg-slate-800 rounded p-3 hidden">
      <div class="flex items-center justify-between gap-2 mb-1">
        <h3 class="font-semibold">Controle: wat matcht er echt?</h3>
        <label class="flex items-center gap-1 text-xs text-slate-300 whitespace-nowrap"><input id="m-pall" type="checkbox"> alle inliers</label>
      </div>
      <p class="text-xs text-slate-400 mb-1">De inliers (hoogste score eerst) als uitsneden naast elkaar, met een rode cirkel op het gematchte punt. Zelfde plek op dezelfde schub of vlek = echte match. Verschillende dingen of één plek in B voor veel punten in A = valse match.</p>
      <p id="m-pcount" class="text-xs text-slate-500 mb-2"></p>
      <div id="m-patches" class="grid grid-cols-1 gap-2"></div>
    </div>
    <div class="bg-slate-800 rounded p-3">
      <h3 class="font-semibold mb-1">Wat zie je hier?</h3>
      <p class="text-slate-300">Een detector vindt herkenbare punten (keypoints); een descriptor beschrijft hun omgeving. Punten met gelijkende beschrijving in A en B vormen matches. RANSAC zoekt een geometrische transformatie waar de meeste matches mee kloppen: die zijn inliers (groen), de rest outliers (rood).</p>
      <h3 class="font-semibold mt-3 mb-1">Probeer dit</h3>
      <ul class="list-disc ml-5 text-slate-300 space-y-1">
        <li>Zelfde object vanuit een andere hoek vs. een ander object van dezelfde soort: vergelijk het aantal inliers. Dát verschil is de kern van re-ID.</li>
        <li>Beweeg de ratio-test: strenger = minder maar zuiverdere matches.</li>
        <li>Vergelijk ORB, SIFT en ALIKED+LightGlue op hetzelfde paar.</li>
        <li>Zelfde vis, ander licht? Zet contrast-normalisatie en \"alleen binnen het object\" aan/uit en kijk wat er met de inliers gebeurt.</li>
        <li>Let op: bij een homografie zijn 4 inliers altijd "mogelijk" (4 punten passen altijd). Pas boven ~15–20 begint het betekenis te krijgen.</li>
      </ul>
    </div>
  </div>`;

  const $ = (id) => root.querySelector("#m-" + id);
  const cv = $("cv"), ctx = cv.getContext("2d");
  const imgs = { a: new Image(), b: new Image() };
  let result = null, methods = [];

  async function fillSelects() {
    const list = await (await fetch("/api/images")).json();
    const opts = list.map(i => `<option value="${i.id}">${i.id}</option>`).join("");
    for (const k of ["a", "b"]) { const keep = $(k).value; $(k).innerHTML = opts; if (keep) $(k).value = keep; }
    if (!$("a").value || state.image) $("a").value = state.image?.id ?? list[0]?.id;
    if (list.length > 1 && (!$("b").value || $("b").value === $("a").value)) $("b").value = list.find(i => i.id !== $("a").value)?.id;
    loadImgs();
  }
  fetch("/api/models").then(r => r.json()).then(m => {
    methods = m.match;
    $("method").innerHTML = methods.map(x => `<option value="${x.name}">${x.desc}</option>`).join("");
    $("method").value = "aliked"; updateMethod();
  });
  function updateMethod() {
    const ai = $("method").value === "aliked";
    $("ratio-row").classList.toggle("hidden", ai); $("score-row").classList.toggle("hidden", !ai); $("warn").classList.toggle("hidden", !ai);
  }
  $("method").onchange = updateMethod;

  function loadImgs() {
    result = null; $("pbox").classList.add("hidden");
    let n = 0;
    for (const k of ["a", "b"]) { imgs[k].onload = () => { if (++n === 2) draw(); }; imgs[k].src = "/images/" + $(k).value; }
  }
  $("a").onchange = $("b").onchange = loadImgs;
  onImage((im) => { $("a").value = im.id; loadImgs(); });
  fillSelects();
  document.getElementById("gallery")?.addEventListener("click", () => setTimeout(fillSelects, 300)); // nieuwe uploads

  function layout() {
    const A = imgs.a, B = imgs.b;
    if (!A.naturalWidth || !B.naturalWidth) return null;
    const W = $("wrap").clientWidth || 800, gap = 8;
    // beide even hoog schalen zodat ze passen in breedte W
    const hh = (W - gap) / (A.naturalWidth / A.naturalHeight + B.naturalWidth / B.naturalHeight);
    const wa = hh * A.naturalWidth / A.naturalHeight, wb = hh * B.naturalWidth / B.naturalHeight;
    return { W, H: hh, wa, wb, gap, sa: wa / A.naturalWidth, sb: wb / B.naturalWidth };
  }

  function draw() {
    const L = layout(); if (!L) return;
    cv.width = L.W; cv.height = Math.round(L.H);
    ctx.fillStyle = "#000"; ctx.fillRect(0, 0, cv.width, cv.height);
    ctx.drawImage(imgs.a, 0, 0, L.wa, L.H); ctx.drawImage(imgs.b, L.wa + L.gap, 0, L.wb, L.H);
    if (!result) return;
    const ox = L.wa + L.gap;
    // Het resultaat hoort bij de foto's waarmee gerekend is
    if ($("kp").checked) {
      ctx.fillStyle = "rgba(250,204,21,.8)";
      const r = +$("kps").value;
      ctx.beginPath();
      for (const [x, y] of result.keypoints_a) { ctx.moveTo(x * L.sa + r, y * L.sa); ctx.arc(x * L.sa, y * L.sa, r, 0, 7); }
      for (const [x, y] of result.keypoints_b) { ctx.moveTo(ox + x * L.sb + r, y * L.sb); ctx.arc(ox + x * L.sb, y * L.sb, r, 0, 7); }
      ctx.fill();
    }
    ctx.lineWidth = 1;
    for (const pass of [false, true]) { // eerst outliers, dan inliers erbovenop
      if (pass ? !$("in").checked : !$("out").checked) continue;
      ctx.strokeStyle = pass ? "rgba(34,197,94,.9)" : "rgba(239,68,68,.55)";
      ctx.beginPath();
      for (const m of result.matches) if (m.inlier === pass) { ctx.moveTo(m.a[0] * L.sa, m.a[1] * L.sa); ctx.lineTo(ox + m.b[0] * L.sb, m.b[1] * L.sb); }
      ctx.stroke();
    }
  }
  function patches() {
    const r = renderPatches($("patches"), imgs.a, imgs.b, result.matches, { all: $("pall").checked });
    $("pbox").classList.toggle("hidden", !r.total);
    $("pcount").textContent = `${r.shown} van ${r.total} inliers getoond`;
  }
  $("pall").onchange = () => { if (result) patches(); };
  window.addEventListener("resize", draw);
  for (const id of ["kp", "in", "out"]) $(id).onchange = draw;
  $("kps").oninput = () => { $("kps-v").textContent = $("kps").value; draw(); };

  let timer = null;
  const rerun = () => { clearTimeout(timer); if (result) timer = setTimeout(run, 250); }; // sliders herberekenen na korte pauze
  $("ratio").oninput = () => { $("ratio-v").textContent = (+$("ratio").value).toFixed(2); rerun(); };
  $("score").oninput = () => { $("score-v").textContent = (+$("score").value).toFixed(2); rerun(); };
  $("pos").oninput = () => { $("pos-v").textContent = +$("pos").value ? (+$("pos").value).toFixed(2) : "uit"; rerun(); };
  $("px").oninput = () => { $("px-v").textContent = $("px").value; rerun(); };
  $("reg").onchange = $("geo").onchange = $("side").onchange = $("mask").onchange = $("clahe").onchange = rerun;

  async function run() {
    const btn = $("run"); btn.disabled = true; const label = btn.textContent; btn.textContent = "Bezig…";
    try {
      const r = await fetch("/api/match", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image_a: $("a").value, image_b: $("b").value, method: $("method").value,
          ratio: +$("ratio").value, min_score: +$("score").value, geometry: $("geo").value, ransac_px: +$("px").value,
          max_side: +$("side").value, use_mask: $("mask").checked, clahe: $("clahe").checked, pos_tol: +$("pos").value, regions: $("reg").value }) });
      if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
      result = await r.json(); draw(); patches();
      $("stats").classList.remove("hidden");
      $("n-kp").textContent = `${result.n_keypoints_a} / ${result.n_keypoints_b}`;
      $("n-m").textContent = result.n_matches; $("n-i").textContent = result.n_inliers;
      $("info").textContent = `${result.method.toUpperCase()} · ${result.inference_ms} ms · ${result.n_matches ? Math.round(100 * result.n_inliers / result.n_matches) : 0}% van de matches is inlier`;
      $("status").textContent = `${$("a").value} ↔ ${$("b").value}`;
    } catch (e) { $("status").textContent = "Fout: " + e.message; }
    btn.disabled = false; btn.textContent = label;
  }
  $("run").onclick = run;
}
