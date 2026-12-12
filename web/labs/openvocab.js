import { state, onImage } from "/state.js";

const PALETTE = ["#38bdf8","#f472b6","#facc15","#4ade80","#fb923c","#a78bfa","#f87171","#2dd4bf","#e879f9","#a3e635"];

export function mountOpenVocab(root) {
  root.innerHTML = `
  <div>
    <div class="relative inline-block max-w-full bg-black rounded overflow-hidden">
      <img id="o-img" class="block max-w-full max-h-[75vh]" alt="">
      <canvas id="o-cv" class="absolute inset-0 w-full h-full"></canvas>
    </div>
    <p id="o-status" class="text-sm text-slate-400 mt-2">Kies een foto in de galerij.</p>
  </div>
  <div class="space-y-4 text-sm">
    <div class="bg-slate-800 rounded p-3 space-y-3">
      <label class="block">Zoek op woorden (Engels, gescheiden door komma's)
        <input id="o-prompts" type="text" value="fish, hand, grass" class="w-full bg-slate-700 rounded p-1 mt-1">
      </label>
      <label class="block">Model
        <select id="o-model" class="w-full bg-slate-700 rounded p-1 mt-1"></select>
      </label>
      <button id="o-run" class="w-full bg-sky-600 hover:bg-sky-500 rounded py-1.5 disabled:opacity-40">Zoek</button>
      <label class="block">Confidence ≥ <b id="o-conf-v">0.20</b>
        <input id="o-conf" type="range" min="0.05" max="0.95" step="0.01" value="0.20" class="w-full">
      </label>
      <label class="block">Masker-opacity <b id="o-op-v">0.40</b>
        <input id="o-op" type="range" min="0" max="1" step="0.05" value="0.4" class="w-full">
      </label>
      <label class="flex items-center gap-2"><input id="o-labels" type="checkbox" checked> Labels tonen</label>
      <div>Woorden <div id="o-classes" class="flex flex-wrap gap-1 mt-1"></div></div>
    </div>
    <div class="bg-slate-800 rounded p-3">
      <h3 class="font-semibold mb-1">Wat zie je hier?</h3>
      <p class="text-slate-300">YOLOE kent geen vaste lijst klassen: jij typt woorden, het model zoekt ze in de foto en tekent box én masker. Zo vind je dingen die niet in COCO zitten, zoals een vis.</p>
      <h3 class="font-semibold mt-3 mb-1">Probeer dit</h3>
      <ul class="list-disc ml-5 text-slate-300 space-y-1">
        <li>"fish" vs. "carp" vs. "mirror carp": hoe specifiek kan het?</li>
        <li>Voeg afleiders toe ("hand, grass, landing net") en kijk of de vis netjes gescheiden blijft.</li>
        <li>Typ iets wat er niet staat: komt er toch een (valse) hit?</li>
        <li>Zet de confidence laag en de opacity hoog om de maskers te vergelijken met de boxen.</li>
      </ul>
    </div>
    <div id="o-info" class="bg-slate-800 rounded p-3 text-xs text-slate-400">Nog niets uitgevoerd.</div>
  </div>`;

  const $ = (id) => root.querySelector("#" + id);
  const img = $("o-img"), cv = $("o-cv"), ctx = cv.getContext("2d");
  let result = null, hidden = new Set(), hover = -1;
  const colorOf = (d) => PALETTE[d.cls_id % PALETTE.length];

  fetch("/api/models").then(r => r.json()).then(m => {
    $("o-model").innerHTML = m.yoloe.map(x => `<option value="${x.name}" ${x.name.includes("26s") ? "selected" : ""}>${x.name} — ${x.desc}</option>`).join("");
  });

  function setImage(im) {
    result = null; hidden.clear();
    img.onload = draw; img.src = im.url;
    $("o-status").textContent = im.id; $("o-classes").innerHTML = "";
    $("o-info").textContent = "Nog niets uitgevoerd.";
  }
  if (state.image) setImage(state.image);
  onImage(setImage);

  const visible = () => (result?.detections ?? []).map((d, i) => ({ d, i }))
    .filter(({ d }) => d.conf >= +$("o-conf").value && !hidden.has(d.label));

  function draw() {
    const r = img.getBoundingClientRect();
    if (!r.width) return;
    cv.width = r.width; cv.height = r.height;
    ctx.clearRect(0, 0, cv.width, cv.height);
    if (!result) return;
    const sx = r.width / result.image.width, sy = r.height / result.image.height;
    const op = +$("o-op").value;
    ctx.font = "12px sans-serif"; ctx.textBaseline = "top";
    for (const { d, i } of visible()) {
      const col = colorOf(d), [x1, y1, x2, y2] = d.box;
      if (d.polygon) {
        ctx.beginPath();
        d.polygon.forEach(([x, y], k) => k ? ctx.lineTo(x * sx, y * sy) : ctx.moveTo(x * sx, y * sy));
        ctx.closePath();
        ctx.globalAlpha = i === hover ? Math.min(1, op + 0.25) : op; ctx.fillStyle = col; ctx.fill();
        ctx.globalAlpha = 1; ctx.lineWidth = i === hover ? 3 : 1.5; ctx.strokeStyle = col; ctx.stroke();
      }
      ctx.lineWidth = i === hover ? 3 : 1.5; ctx.setLineDash([5, 3]); ctx.strokeStyle = col;
      ctx.strokeRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy); ctx.setLineDash([]);
      if ($("o-labels").checked || i === hover) {
        const t = `${d.label} ${(d.conf * 100).toFixed(0)}%`, w = ctx.measureText(t).width + 6;
        const ty = Math.max(0, y1 * sy - 16);
        ctx.fillStyle = col; ctx.fillRect(x1 * sx, ty, w, 16);
        ctx.fillStyle = "#000"; ctx.fillText(t, x1 * sx + 3, ty + 2);
      }
    }
    $("o-status").textContent = `${state.image.id} — ${visible().length} van ${result.detections.length} treffers getoond`;
  }

  function renderClasses() {
    $("o-classes").innerHTML = "";
    result.classes.forEach((c, id) => {
      const b = document.createElement("button"); b.textContent = c;
      const style = () => { b.className = "px-2 py-0.5 rounded text-xs " + (hidden.has(c) ? "bg-slate-700 text-slate-500 line-through" : "text-black"); b.style.background = hidden.has(c) ? "" : PALETTE[id % PALETTE.length]; };
      style();
      b.onclick = () => { hidden.has(c) ? hidden.delete(c) : hidden.add(c); style(); draw(); };
      $("o-classes").appendChild(b);
    });
  }

  $("o-conf").oninput = () => { $("o-conf-v").textContent = (+$("o-conf").value).toFixed(2); draw(); };
  $("o-op").oninput = () => { $("o-op-v").textContent = (+$("o-op").value).toFixed(2); draw(); };
  $("o-labels").onchange = draw;
  window.addEventListener("resize", draw);

  function inPoly(pt, poly) {
    let c = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const [xi, yi] = poly[i], [xj, yj] = poly[j];
      if ((yi > pt[1]) !== (yj > pt[1]) && pt[0] < (xj - xi) * (pt[1] - yi) / (yj - yi) + xi) c = !c;
    }
    return c;
  }
  cv.onmousemove = (e) => {
    if (!result) return;
    const r = cv.getBoundingClientRect(), s = r.width / result.image.width;
    const pt = [(e.clientX - r.left) / s, (e.clientY - r.top) / s];
    let best = -1, area = Infinity;
    for (const { d, i } of visible()) {
      const [x1, y1, x2, y2] = d.box, a = (x2 - x1) * (y2 - y1);
      const hit = d.polygon ? inPoly(pt, d.polygon) : (pt[0] >= x1 && pt[0] <= x2 && pt[1] >= y1 && pt[1] <= y2);
      if (hit && a < area) { best = i; area = a; }
    }
    if (best !== hover) { hover = best; draw(); }
    cv.title = best >= 0 ? `${result.detections[best].label}  conf ${result.detections[best].conf}` : "";
  };

  $("o-run").onclick = async () => {
    if (!state.image) { $("o-status").textContent = "Kies eerst een foto."; return; }
    const btn = $("o-run"); btn.disabled = true; btn.textContent = "Bezig… (eerste keer laadt het model, kan ~30 s duren)";
    try {
      const prompts = $("o-prompts").value.split(",").map(s => s.trim()).filter(Boolean);
      const r = await fetch("/api/openvocab", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image_id: state.image.id, model: $("o-model").value, prompts, conf: 0.05 }) });
      if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
      result = await r.json(); hidden.clear(); renderClasses(); draw();
      $("o-info").innerHTML = `Model: <b>${result.model}</b> (${result.device})<br>Inferentie: <b>${result.inference_ms} ms</b><br>Woorden: ${result.prompts.join(", ")}`;
    } catch (e) { $("o-info").textContent = "Fout: " + e.message; }
    btn.disabled = false; btn.textContent = "Zoek";
  };
}
