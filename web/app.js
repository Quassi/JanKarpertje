import { state } from "/state.js";

// Twee lijsten: plank = bronfoto (jonge vis), vangst = foto die jaren later kan zijn. Sorteren op datum, vis of naam.
const SORTS = [["fish", "visnummer, dan datum"], ["date-asc", "datum (oud → nieuw)"], ["date-desc", "datum (nieuw → oud)"], ["name", "bestandsnaam"]];
let sortBy = "fish", cutOnly = true;
try { sortBy = localStorage.getItem("galSort") || sortBy; } catch { /* geen opslag beschikbaar */ }
const thumbUrl = (id, w = 360) => `/api/thumb/${encodeURIComponent(id)}?w=${w}`;
const fmtDate = (d) => d ? `${d.slice(8, 10)}-${d.slice(5, 7)}-${d.slice(0, 4)}` : "datum onbekend";
const yearsBetween = (a, b) => (a && b) ? Math.abs(new Date(b) - new Date(a)) / 31557600000 : null;

function renderControls() {
  const f = document.getElementById("gal-filter");
  f.innerHTML = `<label class="flex items-center gap-1 text-slate-400">sorteer <select id="gal-sort" class="bg-slate-700 rounded p-1 text-slate-100">` +
    SORTS.map(([k, t]) => `<option value="${k}" ${sortBy === k ? "selected" : ""}>${t}</option>`).join("") + `</select></label>` +
    `<label class="flex items-center gap-1 text-slate-400"><input id="gal-cut" type="checkbox" ${cutOnly ? "checked" : ""}> alleen uitsneden</label>`;
  f.querySelector("#gal-sort").onchange = (e) => { sortBy = e.target.value; try { localStorage.setItem("galSort", sortBy); } catch { /* negeren */ } loadGallery(); };
  f.querySelector("#gal-cut").onchange = (e) => { cutOnly = e.target.checked; loadGallery(); };
}

function sortItems(list) {
  const key = { "date-asc": (a, b) => (a.date || "9").localeCompare(b.date || "9"), "date-desc": (a, b) => (b.date || "").localeCompare(a.date || ""),
    name: (a, b) => a.id.localeCompare(b.id), fish: (a, b) => (a.fish || "999").localeCompare(b.fish || "999") || (a.date || "9").localeCompare(b.date || "9") || a.id.localeCompare(b.id) }[sortBy];
  return [...list].sort(key);
}

async function loadGallery() {
  const all = await (await fetch("/api/images")).json();
  renderControls();
  const shown = all.filter(im => !cutOnly || im.cutout);
  // datum van de plankfoto per vis, voor "x jaar later" bij de vangsten
  const plankDate = {};
  for (const im of all) if (im.role === "plank" && im.fish && im.date && (!plankDate[im.fish] || im.date < plankDate[im.fish])) plankDate[im.fish] = im.date;
  const g = document.getElementById("gallery");
  g.innerHTML = "";
  const cols = [["plank", "Plank (bron, jonge vis)", "bg-emerald-800"], ["vangst", "Vangst (jaren later)", "bg-amber-800"]];
  if (shown.some(im => im.role === "overig")) cols.push(["overig", "Overig", "bg-slate-700"]);
  g.style.gridTemplateColumns = `repeat(${cols.length}, minmax(0, 1fr))`;
  for (const [role, title, color] of cols) {
    const items = sortItems(shown.filter(im => im.role === role));
    const col = document.createElement("div");
    col.className = "space-y-2 min-w-0";
    col.innerHTML = `<div class="sticky top-0 z-10 ${color} rounded px-2 py-1 text-xs font-semibold">${title} <span class="font-normal opacity-80">(${items.length})</span></div>`;
    if (!items.length) col.insertAdjacentHTML("beforeend", '<p class="text-xs text-slate-400">Geen foto\'s.</p>');
    for (const im of items) {
      const yrs = role === "vangst" ? yearsBetween(plankDate[im.fish], im.date) : null;
      const card = document.createElement("div");
      card.className = "rounded cursor-pointer border-2 bg-slate-800 overflow-hidden " +
        (state.image?.id === im.id ? "border-sky-400" : "border-transparent hover:border-slate-500");
      card.title = im.id;
      card.innerHTML = `<div class="bg-slate-900 flex items-center justify-center"><img src="${thumbUrl(im.id)}" loading="lazy" alt="" class="w-full h-auto max-h-40 object-contain"></div>
        <div class="px-1.5 py-1 text-[11px] leading-tight"><span class="font-semibold">${im.fish ? "vis " + im.fish : im.id.split("/").pop()}</span>
        <span class="text-slate-400">· ${fmtDate(im.date)}${yrs != null ? ` · +${yrs.toFixed(1).replace(".", ",")} jaar` : ""}</span></div>`;
      card.onclick = () => { state.image = im; loadGallery(); state.listeners.forEach(f => f(im)); };
      col.appendChild(card);
    }
    g.appendChild(col);
  }
  return all;
}

document.getElementById("upload").onchange = async (e) => {
  let last;
  for (const f of e.target.files) {
    const fd = new FormData(); fd.append("file", f);
    const role = document.getElementById("upload-role").value;
    const r = await fetch("/api/images" + (role ? "?role=" + role : ""), { method: "POST", body: fd });
    if (r.ok) last = await r.json(); else alert((await r.json()).detail);
  }
  e.target.value = "";
  if (last) { state.image = last; state.listeners.forEach(f => f(last)); }
  loadGallery();
};

fetch("/api/models").then(r => r.json()).then(m => {
  document.getElementById("devinfo").textContent = "device: " + m.device;
});

await loadGallery();
import { mountDetect } from "/labs/detect.js";
import { mountOpenVocab } from "/labs/openvocab.js";
import { mountTask } from "/labs/tasks.js";
import { mountSam } from "/labs/sam.js";
import { mountMatching } from "/labs/matching.js";
import { mountEmbed } from "/labs/embed.js";
import { mountReid } from "/labs/reid.js";
mountDetect(document.getElementById("lab-detect"));
mountOpenVocab(document.getElementById("lab-openvocab"));
mountSam(document.getElementById("lab-sam"));
mountMatching(document.getElementById("lab-match"));
mountEmbed(document.getElementById("lab-embed"));
mountReid(document.getElementById("lab-reid"));
for (const t of ["seg", "pose", "cls", "obb"]) mountTask(document.getElementById("lab-" + t), t);

for (const b of document.querySelectorAll("#tabs .tab")) {
  b.onclick = () => {
    document.querySelectorAll("#tabs .tab").forEach(t => t.classList.toggle("bg-slate-700", t === b));
    document.querySelectorAll(".lab").forEach(s => s.style.display = s.id === "lab-" + b.dataset.lab ? "" : "none");
    window.dispatchEvent(new Event("resize")); // canvassen opnieuw tekenen
  };
}
