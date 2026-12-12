import { state, onImage } from "/state.js";

const PALETTE = ["#38bdf8","#f472b6","#facc15","#4ade80","#fb923c","#a78bfa","#f87171","#2dd4bf","#e879f9","#a3e635"];
const colorOf = (id) => PALETTE[id % PALETTE.length];

export function mountDetect(root) {
  root.innerHTML = `
  <div>
    <div class="relative inline-block max-w-full bg-black rounded overflow-hidden">
      <img id="d-img" class="block max-w-full max-h-[75vh]" alt="">
      <canvas id="d-cv" class="absolute inset-0 w-full h-full"></canvas>
    </div>
    <p id="d-status" class="text-sm text-slate-400 mt-2">Kies een foto in de galerij.</p>
  </div>
  <div class="space-y-4 text-sm">
    <div class="bg-slate-800 rounded p-3 space-y-3">
      <label class="block">Model
        <select id="d-model" class="w-full bg-slate-700 rounded p-1 mt-1"></select>
      </label>
      <p id="d-warn" class="hidden text-amber-400 text-xs">Dit model is groot en kan op CPU tientallen seconden duren (en wordt bij eerste gebruik gedownload).</p>
      <button id="d-run" class="w-full bg-sky-600 hover:bg-sky-500 rounded py-1.5 disabled:opacity-40">Detecteer</button>
      <label class="block">Confidence ≥ <b id="d-conf-v">0.25</b>
        <input id="d-conf" type="range" min="0.05" max="0.95" step="0.01" value="0.25" class="w-full">
      </label>
      <label class="flex items-center gap-2"><input id="d-labels" type="checkbox" checked> Labels tonen</label>
      <div>Klassen <div id="d-classes" class="flex flex-wrap gap-1 mt-1"></div></div>
    </div>
    <div class="bg-slate-800 rounded p-3">
      <h3 class="font-semibold mb-1">Wat zie je hier?</h3>
      <p class="text-slate-300">Een objectdetector geeft per gevonden object een box, een klasse en een zekerheid (confidence). De backend stuurt alles ruw terug; de slider filtert hier in je browser, dus zonder opnieuw te rekenen.</p>
      <h3 class="font-semibold mt-3 mb-1">Probeer dit</h3>
      <ul class="list-disc ml-5 text-slate-300 space-y-1">
        <li>Dezelfde foto met n en daarna s/m: let op tijd en kwaliteit.</li>
        <li>Zet de drempel laag: meer (valse) detecties.</li>
        <li>Een vis: welke COCO-klasse komt eruit? ("fish" of "carp" bestaat niet in COCO.)</li>
        <li>Hover op een box voor details.</li>
      </ul>
    </div>
    <div id="d-info" class="bg-slate-800 rounded p-3 text-xs text-slate-400">Nog niets uitgevoerd.</div>
  </div>`;

  const $ = (id) => root.querySelector("#" + id);
  const img = $("d-img"), cv = $("d-cv"), ctx = cv.getContext("2d");
  let result = null, hidden = new Set(), hover = -1, models = [];

  fetch("/api/models").then(r => r.json()).then(m => {
    models = m.detect;
    $("d-model").innerHTML = models.map(x =>
      `<option value="${x.name}">${x.name} — ${x.desc}${x.loaded ? " ✓ geladen" : ""}</option>`).join("");
  });
  $("d-model").onchange = () => {
    $("d-warn").classList.toggle("hidden", !models.find(m => m.name === $("d-model").value)?.heavy);
  };

  function setImage(im) {
    result = null; hidden.clear();
    img.onload = draw;
    img.src = im.url;
    $("d-status").textContent = im.id;
    $("d-classes").innerHTML = "";
    $("d-info").textContent = "Nog niets uitgevoerd.";
  }
  if (state.image) setImage(state.image);
  onImage(setImage);

  function visible() {
    const t = +$("d-conf").value;
    return (result?.detections ?? []).map((d, i) => ({ d, i }))
      .filter(({ d }) => d.conf >= t && !hidden.has(d.label));
  }

  function draw() {
    const r = img.getBoundingClientRect();
    cv.width = r.width; cv.height = r.height;
    ctx.clearRect(0, 0, cv.width, cv.height);
    if (!result) return;
    const sx = r.width / result.image.width, sy = r.height / result.image.height;
    ctx.font = "12px sans-serif"; ctx.textBaseline = "top";
    for (const { d, i } of visible()) {
      const [x1, y1, x2, y2] = d.box, col = colorOf(d.cls_id);
      ctx.lineWidth = i === hover ? 4 : 2; ctx.strokeStyle = col;
      ctx.strokeRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy);
      if ($("d-labels").checked || i === hover) {
        const t = `${d.label} ${(d.conf * 100).toFixed(0)}%`, w = ctx.measureText(t).width + 6;
        const ty = Math.max(0, y1 * sy - 16);
        ctx.fillStyle = col; ctx.fillRect(x1 * sx, ty, w, 16);
        ctx.fillStyle = "#000"; ctx.fillText(t, x1 * sx + 3, ty + 2);
      }
    }
    $("d-status").textContent = `${state.image.id} — ${visible().length} van ${result.detections.length} detecties getoond`;
  }

  function renderClasses() {
    $("d-classes").innerHTML = "";
    for (const c of result.classes) {
      const b = document.createElement("button");
      b.textContent = c;
      const style = () => b.className = "px-2 py-0.5 rounded text-xs " +
        (hidden.has(c) ? "bg-slate-700 text-slate-500 line-through" : "bg-sky-700");
      style();
      b.onclick = () => { hidden.has(c) ? hidden.delete(c) : hidden.add(c); style(); draw(); };
      $("d-classes").appendChild(b);
    }
  }

  $("d-conf").oninput = () => { $("d-conf-v").textContent = (+$("d-conf").value).toFixed(2); draw(); };
  $("d-labels").onchange = draw;
  window.addEventListener("resize", draw);

  cv.onmousemove = (e) => {
    if (!result) return;
    const r = cv.getBoundingClientRect(), s = r.width / result.image.width;
    const x = (e.clientX - r.left) / s, y = (e.clientY - r.top) / s;
    let best = -1, area = Infinity;
    for (const { d, i } of visible()) {
      const [x1, y1, x2, y2] = d.box, a = (x2 - x1) * (y2 - y1);
      if (x >= x1 && x <= x2 && y >= y1 && y <= y2 && a < area) { best = i; area = a; }
    }
    if (best !== hover) { hover = best; draw(); }
    cv.title = best >= 0 ? `${result.detections[best].label}  conf ${result.detections[best].conf}` : "";
  };

  $("d-run").onclick = async () => {
    if (!state.image) { $("d-status").textContent = "Kies eerst een foto."; return; }
    const btn = $("d-run"); btn.disabled = true; btn.textContent = "Bezig… (eerste keer laadt het model)";
    try {
      const r = await fetch("/api/detect", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image_id: state.image.id, model: $("d-model").value, conf: 0.05 }) });
      if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
      result = await r.json(); hidden.clear(); renderClasses(); draw();
      $("d-info").innerHTML = `Model: <b>${result.model}</b> (${result.device})<br>Inferentie: <b>${result.inference_ms} ms</b><br>Beeld: ${result.image.width}×${result.image.height}`;
    } catch (e) { $("d-info").textContent = "Fout: " + e.message; }
    btn.disabled = false; btn.textContent = "Detecteer";
  };
}
