// Gedeeld door Lab 8 en Lab 10: "wat matcht er echt?"
// Elke inlier als twee vergrote uitsneden naast elkaar (foto A en foto B) met een ring op het gematchte punt.
// Zelfde plek op dezelfde schub of vlek = echte match; verschillende dingen = valse match.
// Coordinaten in de matches zijn pixels van de originele bestanden (= naturalWidth/Height van de geladen afbeeldingen).

export function renderPatches(box, imgA, imgB, matches, { all = false, limit = 12, size = 150, frac = 0.06 } = {}) {
  box.innerHTML = "";
  const ins = matches.filter(m => m.inlier).sort((x, y) => y.score - x.score);
  const shown = all ? ins : ins.slice(0, limit);
  if (!imgA.naturalWidth || !imgB.naturalWidth) return { total: ins.length, shown: 0 };
  // ~gelijke oppervlakte van de vis in beide vlakken: een vaste fractie van de lange zijde van elke foto
  const hA = frac * Math.max(imgA.naturalWidth, imgA.naturalHeight), hB = frac * Math.max(imgB.naturalWidth, imgB.naturalHeight);
  const one = (im, pt, h, c) => {
    c.width = c.height = size;
    const g = c.getContext("2d");
    g.fillStyle = "#808080"; g.fillRect(0, 0, size, size);
    g.drawImage(im, pt[0] - h, pt[1] - h, 2 * h, 2 * h, 0, 0, size, size);
    g.strokeStyle = "red"; g.lineWidth = 2; g.beginPath(); g.arc(size / 2, size / 2, 5, 0, 7); g.stroke();
  };
  const frag = document.createDocumentFragment();
  shown.forEach((m, i) => {
    const cell = document.createElement("div");
    cell.className = "bg-slate-900 rounded p-1";
    const row = document.createElement("div"); row.className = "flex gap-1";
    const ca = document.createElement("canvas"), cb = document.createElement("canvas");
    ca.className = cb.className = "w-1/2"; one(imgA, m.a, hA, ca); one(imgB, m.b, hB, cb);
    row.append(ca, cb);
    const lab = document.createElement("div");
    lab.className = "text-[10px] text-slate-400 mt-0.5";
    lab.textContent = `#${i + 1} · score ${m.score}` + (m.zone && m.zone !== "all" ? ` · ${m.zone}` : "");
    cell.append(row, lab);
    frag.append(cell);
  });
  box.append(frag);
  return { total: ins.length, shown: shown.length };
}
