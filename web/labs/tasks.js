// Labs 2-5: segmentatie, pose, classificatie, OBB. Eén generieke module; per taak een eigen tekenfunctie + uitleg.
import { state, onImage } from "/state.js";

const PALETTE = ["#38bdf8","#f472b6","#facc15","#4ade80","#fb923c","#a78bfa","#f87171","#2dd4bf","#e879f9","#a3e635"];
const colorOf = (id) => PALETTE[id % PALETTE.length];

const CFG = {
  seg: {
    defConf: 0.25, lead: "Instance segmentation tekent per object een masker (polygoon) in plaats van alleen een box. Het oppervlak in pixels komt uit dat masker.",
    tips: ["Kijk bij een schuin liggend object hoeveel lege ruimte de box bevat die het masker niet heeft.", "Zet de opacity op 1 en kijk hoe strak de rand zit.", "Vergelijk oppervlak (masker) met box-oppervlak per object.", "Hover op een object voor oppervlak en boxgrootte."],
    opacity: true,
  },
  pose: {
    defConf: 0.25, lead: "Een pose-model zoekt per persoon 17 vaste lichaamspunten (COCO) en verbindt ze tot een skelet. Het kent alleen de punten waarop het getraind is.",
    tips: ["Hover op een punt voor naam en confidence.", "Zet de confidence-slider hoog: onzekere personen verdwijnen.", "Probeer het op een dier of vis: het model vindt geen of onzin-punten. Daarvoor moet je zelf trainen (bv. dog-pose, tiger-pose).", "Zet 'alleen zekere punten' uit om ook twijfelpunten te zien."],
    kpConf: true,
  },
  obb: {
    defConf: 0.1, lead: "Oriented bounding boxes zijn gedraaide boxen. Dit standaardmodel is getraind op luchtfoto's (DOTA: schepen, vliegtuigen, tennisbanen), dus op gewone foto's vind je vooral onzin of weinig.",
    tips: ["Zet de confidence laag: er komen vooral valse treffers.", "Let op hoe een gedraaide box strakker om een schuin object past dan een gewone box.", "Dit is relevant later om een liggende vis te normaliseren naar rechtop."],
  },
  cls: {
    lead: "Classificatie geeft één label voor de héle foto (ImageNet, 1000 klassen), zonder te zeggen waar het object staat. Detectie vertelt wat er waar staat.",
    tips: ["Kijk welke vissoort bovenaan komt bij een vis (ImageNet kent tench, gar, barracouta …).", "Een foto met meerdere objecten: de top-5 is een mix.", "Vergelijk n en s/m: hoe zeker zijn ze?"],
  },
};

export function mountTask(root, task) {
  const cfg = CFG[task], p = task[0] + "-";
  const isCls = task === "cls";
  root.innerHTML = `
  <div>
    <div class="relative inline-block max-w-full bg-black rounded overflow-hidden">
      <img id="${p}img" class="block max-w-full max-h-[75vh]" alt="">
      <canvas id="${p}cv" class="absolute inset-0 w-full h-full ${isCls ? "hidden" : ""}"></canvas>
    </div>
    <p id="${p}status" class="text-sm text-slate-400 mt-2">Kies een foto in de galerij.</p>
    <div id="${p}top5" class="mt-2 space-y-1 max-w-xl"></div>
  </div>
  <div class="space-y-4 text-sm">
    <div class="bg-slate-800 rounded p-3 space-y-3">
      <label class="block">Model <select id="${p}model" class="w-full bg-slate-700 rounded p-1 mt-1"></select></label>
      <button id="${p}run" class="w-full bg-sky-600 hover:bg-sky-500 rounded py-1.5 disabled:opacity-40">${isCls ? "Classificeer" : "Analyseer"}</button>
      ${isCls ? "" : `<label class="block">Confidence ≥ <b id="${p}conf-v">${cfg.defConf.toFixed(2)}</b>
        <input id="${p}conf" type="range" min="0.01" max="0.95" step="0.01" value="${cfg.defConf}" class="w-full"></label>
      <label class="flex items-center gap-2"><input id="${p}labels" type="checkbox" checked> Labels tonen</label>`}
      ${cfg.opacity ? `<label class="block">Masker-opacity <b id="${p}op-v">0.40</b><input id="${p}op" type="range" min="0" max="1" step="0.05" value="0.4" class="w-full"></label>` : ""}
      ${cfg.kpConf ? `<label class="flex items-center gap-2"><input id="${p}onlysure" type="checkbox" checked> Alleen zekere punten (conf ≥ 0.5)</label>` : ""}
    </div>
    <div class="bg-slate-800 rounded p-3">
      <h3 class="font-semibold mb-1">Wat zie je hier?</h3>
      <p class="text-slate-300">${cfg.lead}</p>
      <h3 class="font-semibold mt-3 mb-1">Probeer dit</h3>
      <ul class="list-disc ml-5 text-slate-300 space-y-1">${cfg.tips.map(t => `<li>${t}</li>`).join("")}</ul>
    </div>
    <div id="${p}info" class="bg-slate-800 rounded p-3 text-xs text-slate-400">Nog niets uitgevoerd.</div>
  </div>`;

  const $ = (id) => root.querySelector("#" + p + id);
  const img = $("img"), cv = $("cv"), ctx = cv.getContext("2d");
  let result = null, hover = -1, hoverKp = -1, hint = "";
  let models = [];

  fetch("/api/models").then(r => r.json()).then(m => {
    models = m.tasks[task];
    $("model").innerHTML = models.map(x => `<option value="${x.name}">${x.name} — ${x.desc}${x.loaded ? " ✓ geladen" : ""}</option>`).join("");
  });

  function setImage(im) {
    result = null; img.onload = draw; img.src = im.url;
    $("status").textContent = im.id; $("top5").innerHTML = "";
    $("info").textContent = "Nog niets uitgevoerd."; draw();
  }
  if (state.image) setImage(state.image);
  onImage(setImage);

  const thr = () => (isCls ? 0 : +$("conf").value);
  const visible = () => (result?.detections ?? []).map((d, i) => ({ d, i })).filter(({ d }) => d.conf >= thr());
  const boxArea = (d) => Math.round((d.box[2] - d.box[0]) * (d.box[3] - d.box[1]));

  function tag(x, y, text, col) {
    const w = ctx.measureText(text).width + 6, ty = Math.max(0, y - 16);
    ctx.fillStyle = col; ctx.fillRect(x, ty, w, 16); ctx.fillStyle = "#000"; ctx.fillText(text, x + 3, ty + 2);
  }
  function path(pts, sx, sy) {
    ctx.beginPath(); pts.forEach(([x, y], k) => k ? ctx.lineTo(x * sx, y * sy) : ctx.moveTo(x * sx, y * sy)); ctx.closePath();
  }

  function draw() {
    if (isCls) return;
    const r = img.getBoundingClientRect(); if (!r.width) return;
    cv.width = r.width; cv.height = r.height; ctx.clearRect(0, 0, cv.width, cv.height);
    if (!result) return;
    const sx = r.width / result.image.width, sy = r.height / result.image.height;
    ctx.font = "12px sans-serif"; ctx.textBaseline = "top";
    const showLabels = $("labels").checked;
    for (const { d, i } of visible()) {
      const col = colorOf(d.cls_id), hv = i === hover;
      if (task === "seg" && d.polygon) {
        path(d.polygon, sx, sy);
        const op = +$("op").value; ctx.globalAlpha = hv ? Math.min(1, op + 0.25) : op; ctx.fillStyle = col; ctx.fill();
        ctx.globalAlpha = 1; ctx.lineWidth = hv ? 3 : 1.5; ctx.strokeStyle = col; ctx.stroke();
        ctx.setLineDash([4, 3]); ctx.lineWidth = 1;
        ctx.strokeRect(d.box[0] * sx, d.box[1] * sy, (d.box[2] - d.box[0]) * sx, (d.box[3] - d.box[1]) * sy); ctx.setLineDash([]);
      } else if (task === "obb") {
        path(d.corners, sx, sy); ctx.lineWidth = hv ? 4 : 2; ctx.strokeStyle = col; ctx.stroke();
      } else if (task === "pose") {
        const min = $("onlysure").checked ? 0.5 : 0;
        ctx.lineWidth = hv ? 3 : 2; ctx.strokeStyle = col;
        for (const [a, b] of result.skeleton) {
          const A = d.keypoints[a], B = d.keypoints[b];
          if (!A || !B || A.conf < min || B.conf < min || (A.x === 0 && A.y === 0) || (B.x === 0 && B.y === 0)) continue;
          ctx.beginPath(); ctx.moveTo(A.x * sx, A.y * sy); ctx.lineTo(B.x * sx, B.y * sy); ctx.stroke();
        }
        d.keypoints.forEach((k, ki) => {
          if (k.conf < min || (k.x === 0 && k.y === 0)) return;
          ctx.beginPath(); ctx.arc(k.x * sx, k.y * sy, hv && ki === hoverKp ? 7 : 4, 0, 7);
          ctx.fillStyle = "#fff"; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = col; ctx.stroke();
        });
      }
      const [x1, y1] = task === "obb" ? d.corners.reduce((m, c) => c[1] < m[1] ? c : m) : d.box;
      if (showLabels || hv) tag(x1 * sx, y1 * sy, `${d.label} ${(d.conf * 100).toFixed(0)}%`, col);
    }
    if (hint) { const w = ctx.measureText(hint).width + 8; ctx.fillStyle = "rgba(0,0,0,.8)"; ctx.fillRect(4, cv.height - 22, w, 18); ctx.fillStyle = "#fff"; ctx.fillText(hint, 8, cv.height - 19); }
    $("status").textContent = `${state.image.id} — ${visible().length} van ${result.detections.length} objecten getoond`;
  }

  function renderTop5() {
    $("top5").innerHTML = result.top5.map((t, k) => `
      <div class="flex items-center gap-2 text-sm"><span class="w-40 truncate ${k ? "text-slate-300" : "font-semibold"}">${t.label}</span>
        <div class="flex-1 bg-slate-700 rounded h-4"><div class="h-4 rounded bg-sky-500" style="width:${Math.max(0.5, t.conf * 100)}%"></div></div>
        <span class="w-14 text-right tabular-nums">${(t.conf * 100).toFixed(1)}%</span></div>`).join("");
    $("status").textContent = state.image.id;
  }

  if (!isCls) {
    $("conf").oninput = () => { $("conf-v").textContent = (+$("conf").value).toFixed(2); draw(); };
    $("labels").onchange = draw;
    if ($("op")) $("op").oninput = () => { $("op-v").textContent = (+$("op").value).toFixed(2); draw(); };
    if ($("onlysure")) $("onlysure").onchange = draw;
    window.addEventListener("resize", draw);

    const inPoly = (pt, poly) => { let c = false;
      for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) { const [xi, yi] = poly[i], [xj, yj] = poly[j];
        if ((yi > pt[1]) !== (yj > pt[1]) && pt[0] < (xj - xi) * (pt[1] - yi) / (yj - yi) + xi) c = !c; } return c; };
    cv.onmousemove = (e) => {
      if (!result) return;
      const r = cv.getBoundingClientRect(), s = r.width / result.image.width;
      const pt = [(e.clientX - r.left) / s, (e.clientY - r.top) / s];
      let best = -1, area = Infinity, kp = -1, h = "";
      for (const { d, i } of visible()) {
        const a = boxArea(d);
        let hit;
        if (task === "seg") hit = inPoly(pt, d.polygon);
        else if (task === "obb") hit = inPoly(pt, d.corners);
        else hit = pt[0] >= d.box[0] && pt[0] <= d.box[2] && pt[1] >= d.box[1] && pt[1] <= d.box[3];
        if (hit && a < area) { best = i; area = a; }
      }
      if (task === "pose" && best >= 0) {
        const d = result.detections[best]; let md = 14 / s;
        d.keypoints.forEach((k, ki) => { const dd = Math.hypot(k.x - pt[0], k.y - pt[1]); if (dd < md && k.conf > 0) { md = dd; kp = ki; } });
        if (kp >= 0) h = `${d.keypoints[kp].name.replace("_", " ")}  conf ${d.keypoints[kp].conf}`;
      } else if (best >= 0) {
        const d = result.detections[best];
        h = task === "seg" ? `${d.label}: masker ${d.area_px.toLocaleString("nl")} px, box ${boxArea(d).toLocaleString("nl")} px (${(100 * d.area_px / boxArea(d)).toFixed(0)}% van de box)`
          : `${d.label} conf ${d.conf}`;
      }
      if (best !== hover || kp !== hoverKp || h !== hint) { hover = best; hoverKp = kp; hint = h; draw(); }
    };
  }

  $("run").onclick = async () => {
    if (!state.image) { $("status").textContent = "Kies eerst een foto."; return; }
    const btn = $("run"), label = btn.textContent; btn.disabled = true; btn.textContent = "Bezig… (eerste keer laadt/downloadt het model)";
    try {
      const r = await fetch("/api/detect", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image_id: state.image.id, model: $("model").value, task, conf: isCls ? 0.25 : 0.01 }) });
      if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
      result = await r.json(); hover = hoverKp = -1; hint = "";
      isCls ? renderTop5() : draw();
      $("info").innerHTML = `Model: <b>${result.model}</b> (${result.device})<br>Inferentie: <b>${result.inference_ms} ms</b><br>Beeld: ${result.image.width}×${result.image.height}`;
    } catch (e) { $("info").textContent = "Fout: " + e.message; }
    btn.disabled = false; btn.textContent = label;
  };
}
