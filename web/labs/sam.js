// Lab 7: klik-om-te-segmenteren (SAM 2.1) + YOLO-box als prompt + uitsnijden naar transparante PNG.
import { state, onImage } from "/state.js";

export function mountSam(root) {
  root.innerHTML = `
  <div>
    <div class="relative inline-block max-w-full bg-black rounded overflow-hidden select-none">
      <img id="s-img" class="block max-w-full max-h-[75vh]" alt="" draggable="false">
      <canvas id="s-cv" class="absolute inset-0 w-full h-full cursor-crosshair"></canvas>
    </div>
    <p id="s-status" class="text-sm text-slate-400 mt-2">Kies een foto en klik op een object.</p>
    <div id="s-cut" class="mt-3 hidden">
      <h3 class="font-semibold text-sm mb-1">Uitsnede</h3>
      <canvas id="s-cutcv" class="max-w-full max-h-64 rounded border border-slate-700"
        style="background:repeating-conic-gradient(#475569 0% 25%, #334155 0% 50%) 50% / 16px 16px"></canvas>
      <div><a id="s-dl" class="inline-block mt-2 bg-emerald-600 hover:bg-emerald-500 rounded px-3 py-1 text-sm" download="uitsnede.png">Download PNG</a></div>
    </div>
  </div>
  <div class="space-y-4 text-sm">
    <div class="bg-slate-800 rounded p-3 space-y-3">
      <label class="block">Model <select id="s-model" class="w-full bg-slate-700 rounded p-1 mt-1"></select></label>
      <div class="text-xs text-slate-300 space-y-0.5">
        <div><b>Klik</b> = dit hoort erbij (groen)</div>
        <div><b>Shift+klik</b> = dit hoort er niet bij (rood)</div>
        <div><b>Slepen</b> = box-prompt</div>
      </div>
      <button id="s-reset" class="w-full bg-slate-600 hover:bg-slate-500 rounded py-1">Wis prompts</button>
      <div class="border-t border-slate-700 pt-3 space-y-2">
        <div class="font-semibold">YOLO-box als prompt</div>
        <select id="s-src" class="w-full bg-slate-700 rounded p-1">
          <option value="yoloe">YOLOE: zoek op woord</option>
          <option value="yolo">YOLO26 (COCO): hoogste treffer</option>
        </select>
        <input id="s-word" type="text" value="fish" class="w-full bg-slate-700 rounded p-1" placeholder="woord, bv. fish">
        <button id="s-yolo" class="w-full bg-sky-600 hover:bg-sky-500 rounded py-1.5 disabled:opacity-40">Vind en segmenteer</button>
      </div>
      <button id="s-crop" class="w-full bg-emerald-700 hover:bg-emerald-600 rounded py-1.5 disabled:opacity-40" disabled>Uitsnijden</button>
      <label class="block">Masker-opacity <b id="s-op-v">0.45</b>
        <input id="s-op" type="range" min="0" max="1" step="0.05" value="0.45" class="w-full"></label>
    </div>
    <div class="bg-slate-800 rounded p-3">
      <h3 class="font-semibold mb-1">Wat zie je hier?</h3>
      <p class="text-slate-300">SAM segmenteert alles wat je aanwijst, zonder te weten wat het is. Jij geeft een prompt (punt of box) en krijgt een strak masker. Met "YOLO-box als prompt" vindt een detector het object en maakt SAM er het masker van. Dat is precies de latere stap "vis uitsnijden".</p>
      <h3 class="font-semibold mt-3 mb-1">Probeer dit</h3>
      <ul class="list-disc ml-5 text-slate-300 space-y-1">
        <li>Klik op de vis; klik dan met Shift op wat er ten onrechte bij zit (hand, gras).</li>
        <li>Sleep een box om de vis en vergelijk met één klik.</li>
        <li>Vergelijk de tiny- met de base-modelgrootte op de staart en vinnen.</li>
        <li>Snijd de vis uit en bekijk de PNG: bruikbaar voor Re-ID?</li>
      </ul>
    </div>
    <div id="s-info" class="bg-slate-800 rounded p-3 text-xs text-slate-400">Nog niets uitgevoerd.</div>
  </div>`;

  const $ = (id) => root.querySelector("#s-" + id);
  const img = $("img"), cv = $("cv"), ctx = cv.getContext("2d");
  let points = [], box = null, result = null, drag = null, seq = 0;

  fetch("/api/models").then(r => r.json()).then(m => {
    $("model").innerHTML = m.sam.map(x => `<option value="${x.name}">${x.name} — ${x.desc}</option>`).join("");
  });

  function setImage(im) {
    points = []; box = null; result = null; img.onload = draw; img.src = im.url;
    $("status").textContent = im.id + " — klik op een object."; $("crop").disabled = true; $("cut").classList.add("hidden");
    draw();
  }
  if (state.image) setImage(state.image);
  onImage(setImage);

  const scale = () => { const r = img.getBoundingClientRect(); return { r, s: r.width / (result?.image.width ?? img.naturalWidth) }; };

  function draw() {
    const r = img.getBoundingClientRect(); if (!r.width) return;
    cv.width = r.width; cv.height = r.height; ctx.clearRect(0, 0, cv.width, cv.height);
    const s = r.width / img.naturalWidth;
    if (result?.polygon) {
      ctx.beginPath(); result.polygon.forEach(([x, y], k) => k ? ctx.lineTo(x * s, y * s) : ctx.moveTo(x * s, y * s)); ctx.closePath();
      ctx.globalAlpha = +$("op").value; ctx.fillStyle = "#38bdf8"; ctx.fill(); ctx.globalAlpha = 1;
      ctx.lineWidth = 2; ctx.strokeStyle = "#38bdf8"; ctx.stroke();
    }
    const b = drag?.moved ? [drag.x0, drag.y0, drag.x1, drag.y1] : box;
    if (b) {
      ctx.setLineDash([6, 4]); ctx.lineWidth = 2; ctx.strokeStyle = "#facc15";
      ctx.strokeRect(Math.min(b[0], b[2]) * s, Math.min(b[1], b[3]) * s, Math.abs(b[2] - b[0]) * s, Math.abs(b[3] - b[1]) * s); ctx.setLineDash([]);
    }
    for (const [x, y, l] of points) {
      ctx.beginPath(); ctx.arc(x * s, y * s, 6, 0, 7); ctx.fillStyle = l ? "#22c55e" : "#ef4444"; ctx.fill();
      ctx.lineWidth = 2; ctx.strokeStyle = "#fff"; ctx.stroke();
    }
  }

  async function runSam() {
    if (!state.image || (!points.length && !box)) { result = null; draw(); return; }
    const my = ++seq;
    $("status").textContent = "SAM rekent… (eerste keer laadt/downloadt het model)";
    try {
      const r = await fetch("/api/sam", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image_id: state.image.id, model: $("model").value, points, box }) });
      if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
      const res = await r.json(); if (my !== seq) return; // verouderd antwoord
      result = res; draw(); $("crop").disabled = !res.polygon;
      $("status").textContent = res.polygon ? `${state.image.id} — masker van ${res.area_px.toLocaleString("nl")} px` : "Geen masker gevonden voor deze prompt.";
      $("info").innerHTML = `Model: <b>${res.model}</b> (${res.device ?? ""})<br>Inferentie: <b>${res.inference_ms} ms</b><br>Prompts: ${points.length} punt(en)${box ? ", 1 box" : ""}`;
    } catch (e) { $("info").textContent = "Fout: " + e.message; $("status").textContent = "Fout."; }
  }

  const pos = (e) => { const r = cv.getBoundingClientRect(), s = r.width / img.naturalWidth; return [(e.clientX - r.left) / s, (e.clientY - r.top) / s]; };
  cv.onmousedown = (e) => { if (!state.image) return; const [x, y] = pos(e); drag = { x0: x, y0: y, x1: x, y1: y, moved: false, shift: e.shiftKey, px: e.clientX, py: e.clientY }; };
  window.addEventListener("mousemove", (e) => {
    if (!drag) return; const [x, y] = pos(e); drag.x1 = x; drag.y1 = y;
    if (Math.hypot(e.clientX - drag.px, e.clientY - drag.py) > 6) { drag.moved = true; draw(); }
  });
  window.addEventListener("mouseup", () => {
    if (!drag) return; const d = drag; drag = null;
    if (d.moved) {
      box = [Math.min(d.x0, d.x1), Math.min(d.y0, d.y1), Math.max(d.x0, d.x1), Math.max(d.y0, d.y1)]; points = [];
    } else { if (box) box = null; points.push([d.x0, d.y0, d.shift ? 0 : 1]); }
    draw(); runSam();
  });

  $("reset").onclick = () => { points = []; box = null; result = null; seq++; $("crop").disabled = true; $("cut").classList.add("hidden"); $("status").textContent = "Prompts gewist."; draw(); };
  $("op").oninput = () => { $("op-v").textContent = (+$("op").value).toFixed(2); draw(); };
  window.addEventListener("resize", draw);

  $("yolo").onclick = async () => {
    if (!state.image) { $("status").textContent = "Kies eerst een foto."; return; }
    const btn = $("yolo"); btn.disabled = true; const label = btn.textContent; btn.textContent = "Bezig…";
    try {
      const src = $("src").value; let r, body;
      if (src === "yoloe") {
        body = { image_id: state.image.id, prompts: [$("word").value.trim() || "fish"], conf: 0.05 };
        r = await fetch("/api/openvocab", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      } else {
        body = { image_id: state.image.id, model: "yolo26n.pt", task: "detect", conf: 0.05 };
        r = await fetch("/api/detect", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      }
      if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
      const det = await r.json();
      if (!det.detections.length) { $("status").textContent = "De detector vond niets. Probeer een ander woord."; return; }
      const top = det.detections[0]; // gesorteerd op confidence
      box = top.box; points = [];
      $("info").innerHTML = `Detector: <b>${top.label}</b> (${(top.conf * 100).toFixed(0)}%) → box naar SAM`;
      draw(); await runSam();
    } catch (e) { $("info").textContent = "Fout: " + e.message; }
    btn.disabled = false; btn.textContent = label;
  };

  $("crop").onclick = () => {
    if (!result?.polygon) return;
    const [x1, y1, x2, y2] = result.box.map(Math.round);
    const w = Math.max(1, x2 - x1), h = Math.max(1, y2 - y1);
    const c = $("cutcv"); c.width = w; c.height = h;
    const g = c.getContext("2d"); g.clearRect(0, 0, w, h);
    g.save(); g.beginPath(); result.polygon.forEach(([x, y], k) => k ? g.lineTo(x - x1, y - y1) : g.moveTo(x - x1, y - y1)); g.closePath(); g.clip();
    g.drawImage(img, x1, y1, w, h, 0, 0, w, h); g.restore(); // img is op natuurlijke resolutie: bronpixels
    $("cut").classList.remove("hidden");
    $("dl").href = c.toDataURL("image/png");
    $("dl").download = state.image.id.replace(/\.[^.]+$/, "") + "_uitsnede.png";
  };
}
