"use strict";

const res = "results/resnet18_20261227_173516";
const scratchRes = "results/scratch_final_20261227_172543";

const sections = {
  synthese: "Vue d’ensemble",
  donnees: "Jeu de données",
  modeles: "Modèles",
  gradcam: "Grad-CAM",
  doute: "Signalement du doute",
  maroc: "Atlas du Maroc",
  rag: "Documents RAG",
};

const classLabelsFr = {
  AnnualCrop: "Cultures annuelles",
  Forest: "Forêt",
  HerbaceousVegetation: "Végétation herbacée",
  Highway: "Autoroute",
  Industrial: "Zone industrielle",
  Pasture: "Pâturage",
  PermanentCrop: "Cultures permanentes",
  Residential: "Zone résidentielle",
  River: "Rivière",
  SeaLake: "Mer ou lac",
};

const view = document.querySelector("#view");
const lightbox = document.querySelector("#lightbox");
const lightboxTag = document.querySelector("#lightbox-tag");
const lightboxTitle = document.querySelector("#lightbox-title");
const lightboxContent = document.querySelector("#lightbox-content");
const lightboxClose = document.querySelector("#lightbox-close");

const fmt = new Intl.NumberFormat("fr-FR");
const pct = (x, digits = 2) =>
  (100 * Number(x)).toLocaleString("fr-FR", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  }) + " %";
const num = (x, digits = 2) =>
  Number(x).toLocaleString("fr-FR", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
const esc = (s) =>
  String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");

const link = (href, title) => `<a class="link" href="${href}">${title}</a>`;
const stat = (number, title, note, accent = false) =>
  `<div class="stat${accent ? " accent" : ""}"><small>${title}</small><strong>${number}</strong><small>${note}</small></div>`;
const heading = (tag, title, desc) =>
  `<span class="tag">${tag}</span><h1>${title}</h1><p class="intro">${desc}</p>`;
const imagePath = (id) => `data/external/maroc50/tiles/${id}.png`;
const eurosatPath = (rel) => `data/raw/eurosat/${rel}`;

const table = (headers, rows) =>
  `<div class="scroll"><table class="tbl"><thead><tr>${headers
    .map((x) => `<th>${x}</th>`)
    .join("")}</tr></thead><tbody>${rows
    .map((r) => `<tr>${r.map((x) => `<td>${x}</td>`).join("")}</tr>`)
    .join("")}</tbody></table></div>`;

/* ---------- Lightbox modal ---------- */
function openModal({ tag, title, html }) {
  lightboxTag.textContent = tag || "";
  lightboxTitle.textContent = title || "";
  lightboxContent.innerHTML = html;
  lightbox.classList.add("open");
  lightbox.setAttribute("aria-hidden", "false");
  lightboxClose.focus();
}

function closeModal() {
  lightbox.classList.remove("open");
  lightbox.setAttribute("aria-hidden", "true");
}

lightboxClose.addEventListener("click", closeModal);
lightbox.addEventListener("click", (e) => {
  if (e.target === lightbox) closeModal();
});
window.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && lightbox.classList.contains("open")) closeModal();
});

function openImageModal(src, title, tag, subtitle = "", pixelated = false) {
  openModal({
    tag,
    title,
    html: `<img class="modal-img${pixelated ? " pixelated" : ""}" src="${src}" alt="${esc(title)}">${
      subtitle ? `<p class="sub" style="margin:12px 0 0">${subtitle}</p>` : ""
    }`,
  });
}

function openMarocTileModal(tile) {
  const lat = Number(tile.latitude).toFixed(4);
  const lon = Number(tile.longitude).toFixed(4);
  const gmaps = `https://www.google.com/maps?q=${lat},${lon}`;
  openModal({
    tag: `Sentinel-2 L2A · ${tile.sector}`,
    title: `Tuile ${tile.id}`,
    html: `
      <div class="modal-body-grid">
        <div>
          <img class="modal-img pixelated" src="${imagePath(tile.id)}" alt="Tuile ${esc(tile.id)}">
          <div class="row" style="margin-top:10px">
            <a class="btn secondary" target="_blank" rel="noopener" href="${gmaps}">Voir sur Google Maps ↗</a>
          </div>
        </div>
        <div>
          <div class="kv"><span>Secteur</span><strong>${esc(tile.sector)}</strong></div>
          <div class="kv"><span>Coordonnées (Lat, Lon)</span><span class="mono">${lat}, ${lon}</span></div>
          <div class="kv"><span>Date d’acquisition</span><span class="mono">${esc(tile.date.replace("T", " ").slice(0, 19))} UTC</span></div>
          <div class="kv"><span>Scène Copernicus</span><span class="mono">${esc(tile.scene)}</span></div>
          <div class="kv"><span>Projection / Résolution</span><span class="mono">${esc(tile.crs)} · ${esc(tile.gsd_m)} m/px (640 × 640 m)</span></div>
          <div class="kv"><span>Nuages fenêtre (SCL)</span><span class="badge ok">${esc(tile.cloud_scl_pct)} %</span></div>
          <div class="kv"><span>Nuages scène complète</span><span class="mono">${num(tile.scene_cloud_pct, 2)} %</span></div>
          <div class="kv"><span>Emprise (m)</span><span class="mono" style="font-size:11px">${esc(tile.bounds_m)}</span></div>
          <div class="kv"><span>Empreinte SHA-256</span><span class="mono" style="font-size:11px">${esc(tile.sha256.slice(0, 24))}…</span></div>
          <p class="activeInfo" style="margin-top:12px;font-size:13px">
            Protocole en aveugle actif : les prédictions réservées du modèle restent masquées jusqu’à la clôture de la double annotation.
          </p>
        </div>
      </div>`,
  });
}

/* ---------- Reusable SVG Chart Helpers (zero external dependencies) ---------- */
function buildLineChartSVG({ series, yLabel, yMin, yMax, yFmt, width = 560, height = 240 }) {
  const pad = { top: 18, right: 20, bottom: 36, left: 54 };
  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;
  const maxEpoch = Math.max(...series.flatMap((s) => s.points.map((p) => p.x)));
  const minEpoch = 1;

  const xScale = (x) =>
    pad.left + ((x - minEpoch) / Math.max(1, maxEpoch - minEpoch)) * innerW;
  const yScale = (y) =>
    pad.top + innerH - ((y - yMin) / Math.max(1e-9, yMax - yMin)) * innerH;

  const yTicks = 4;
  let grid = "";
  for (let i = 0; i <= yTicks; i++) {
    const val = yMin + (i / yTicks) * (yMax - yMin);
    const y = yScale(val);
    grid += `<line x1="${pad.left}" y1="${y}" x2="${width - pad.right}" y2="${y}" stroke="#dde3d5" stroke-dasharray="3,3"/>`;
    grid += `<text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" font-size="11" font-family="Consolas,monospace" fill="#4f665a">${yFmt(val)}</text>`;
  }

  let xLabels = "";
  for (let e = 1; e <= maxEpoch; e++) {
    const x = xScale(e);
    xLabels += `<text x="${x}" y="${height - 12}" text-anchor="middle" font-size="11" font-family="Consolas,monospace" fill="#4f665a">E${e}</text>`;
  }

  let paths = "";
  for (const s of series) {
    const d = s.points
      .map((p, i) => `${i === 0 ? "M" : "L"}${xScale(p.x).toFixed(1)},${yScale(p.y).toFixed(1)}`)
      .join(" ");
    paths += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width || 2.5}" ${
      s.dashed ? 'stroke-dasharray="5,4"' : ""
    }/>`;
    for (const p of s.points) {
      const cx = xScale(p.x).toFixed(1);
      const cy = yScale(p.y).toFixed(1);
      paths += `<circle cx="${cx}" cy="${cy}" r="${p.highlight ? 5 : 3.5}" fill="${
        p.highlight ? "#c77b28" : s.color
      }" stroke="#fffef8" stroke-width="1.5"><title>${esc(s.label)} · Époque ${p.x} : ${yFmt(p.y)}</title></circle>`;
    }
  }

  return `<svg class="svg-chart" viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(yLabel)}">
    ${grid}
    <line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${height - pad.bottom}" stroke="#aeb8a5"/>
    <line x1="${pad.left}" y1="${height - pad.bottom}" x2="${width - pad.right}" y2="${height - pad.bottom}" stroke="#aeb8a5"/>
    ${paths}
    ${xLabels}
    <text x="14" y="${pad.top + innerH / 2}" transform="rotate(-90 14 ${pad.top + innerH / 2})" text-anchor="middle" font-size="11" font-family="Consolas,monospace" fill="#4f665a">${esc(yLabel)}</text>
  </svg>`;
}

function buildCalibrationSVG() {
  const pts = (data.f4_calibration && data.f4_calibration.grid) || [];
  if (!pts.length) return "";
  const gateThr = data.f4_calibration.gate && data.f4_calibration.gate.threshold;
  const width = 560;
  const height = 240;
  const pad = { top: 18, right: 22, bottom: 38, left: 54 };
  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;

  const sorted = [...pts].sort((a, b) => a.normal_fpr - b.normal_fpr);
  const maxFpr = Math.max(0.08, ...sorted.map((p) => p.normal_fpr));
  const xScale = (fpr) => pad.left + (fpr / maxFpr) * innerW;
  const yScale = (rec) => pad.top + innerH - rec * innerH;

  let grid = "";
  for (const r of [0, 0.25, 0.5, 0.75, 1.0]) {
    const y = yScale(r);
    grid += `<line x1="${pad.left}" y1="${y}" x2="${width - pad.right}" y2="${y}" stroke="#dde3d5" stroke-dasharray="3,3"/>`;
    grid += `<text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" font-size="11" font-family="Consolas,monospace" fill="#4f665a">${Math.round(r * 100)}%</text>`;
  }
  for (const f of [0, 0.02, 0.04, 0.06, 0.08]) {
    if (f > maxFpr + 0.001) continue;
    const x = xScale(f);
    grid += `<text x="${x}" y="${height - 14}" text-anchor="middle" font-size="11" font-family="Consolas,monospace" fill="#4f665a">${Math.round(f * 100)}%</text>`;
  }

  const d = sorted
    .map((p, i) => `${i === 0 ? "M" : "L"}${xScale(p.normal_fpr).toFixed(1)},${yScale(p.macro_recall).toFixed(1)}`)
    .join(" ");

  // Highlight chosen operating point closest to review_gate threshold
  let chosen = sorted[0];
  if (gateThr != null) {
    chosen = sorted.reduce((best, p) =>
      Math.abs(p.threshold - gateThr) < Math.abs(best.threshold - gateThr) ? p : best
    );
  }
  const cx = xScale(chosen.normal_fpr).toFixed(1);
  const cy = yScale(chosen.macro_recall).toFixed(1);

  return `<svg class="svg-chart" viewBox="0 0 ${width} ${height}" role="img" aria-label="Courbe compromis rappel validation vs taux de fausses alertes">
    ${grid}
    <line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${height - pad.bottom}" stroke="#aeb8a5"/>
    <line x1="${pad.left}" y1="${height - pad.bottom}" x2="${width - pad.right}" y2="${height - pad.bottom}" stroke="#aeb8a5"/>
    <path d="${d}" fill="none" stroke="#143d32" stroke-width="2.5"/>
    <circle cx="${cx}" cy="${cy}" r="6" fill="#c77b28" stroke="#fffef8" stroke-width="2">
      <title>Seuil retenu ${num(chosen.threshold, 2)} · Rappel val. ${pct(chosen.macro_recall, 1)} · Fausses alertes val. ${pct(chosen.normal_fpr, 2)}</title>
    </circle>
    <text x="${Number(cx) + 10}" y="${Math.max(28, Number(cy) + 4)}" font-size="11" font-family="Consolas,monospace" fill="#935412">Seuil ${num(gateThr ?? chosen.threshold, 2)}</text>
    <text x="${pad.left + innerW / 2}" y="${height - 2}" text-anchor="middle" font-size="11" font-family="Consolas,monospace" fill="#4f665a">Fausses alertes sur tuiles normales (validation)</text>
    <text x="14" y="${pad.top + innerH / 2}" transform="rotate(-90 14 ${pad.top + innerH / 2})" text-anchor="middle" font-size="11" font-family="Consolas,monospace" fill="#4f665a">Rappel macro F4</text>
  </svg>`;
}

function buildMoroccoMapSVG(selectedSector) {
  const width = 460;
  const height = 310;
  const pad = { top: 22, right: 24, bottom: 32, left: 44 };
  const lons = data.maroc.map((r) => Number(r.longitude));
  const lats = data.maroc.map((r) => Number(r.latitude));
  const minLon = Math.min(...lons) - 0.55;
  const maxLon = Math.max(...lons) + 0.55;
  const minLat = Math.min(...lats) - 0.5;
  const maxLat = Math.max(...lats) + 0.5;

  const xScale = (lon) =>
    pad.left + ((lon - minLon) / (maxLon - minLon)) * (width - pad.left - pad.right);
  const yScale = (lat) =>
    pad.top + (1 - (lat - minLat) / (maxLat - minLat)) * (height - pad.top - pad.bottom);

  const sectorColors = [
    "#143d32",
    "#2e7d5b",
    "#c77b28",
    "#2f6f9f",
    "#8c4a32",
    "#688547",
    "#7c4d8b",
    "#b05b2c",
    "#246a73",
    "#556b2f",
  ];
  const sectors = [...new Set(data.maroc.map((r) => r.sector))].sort();
  const colorMap = Object.fromEntries(sectors.map((s, i) => [s, sectorColors[i % sectorColors.length]]));

  // Graticule
  let grid = "";
  for (let lat = 30; lat <= 35; lat++) {
    const y = yScale(lat);
    grid += `<line x1="${pad.left}" y1="${y}" x2="${width - pad.right}" y2="${y}" stroke="#e1e6d8"/>`;
    grid += `<text x="${pad.left - 6}" y="${y + 4}" text-anchor="end" font-size="10" font-family="Consolas,monospace" fill="#4f665a">${lat}°N</text>`;
  }
  for (let lon = -9; lon <= -5; lon++) {
    const x = xScale(lon);
    grid += `<line x1="${x}" y1="${pad.top}" x2="${x}" y2="${height - pad.bottom}" stroke="#e1e6d8"/>`;
    grid += `<text x="${x}" y="${height - 12}" text-anchor="middle" font-size="10" font-family="Consolas,monospace" fill="#4f665a">${Math.abs(lon)}°O</text>`;
  }

  // Sector centroid labels
  let labels = "";
  for (const s of sectors) {
    const pts = data.maroc.filter((r) => r.sector === s);
    const avgLon = pts.reduce((a, b) => a + Number(b.longitude), 0) / pts.length;
    const avgLat = pts.reduce((a, b) => a + Number(b.latitude), 0) / pts.length;
    const active = !selectedSector || selectedSector === s;
    const shortName = s === "El Jadida et Jorf Lasfar" ? "El Jadida" : s;
    labels += `<text x="${(xScale(avgLon) + 8).toFixed(1)}" y="${(yScale(avgLat) - 6).toFixed(1)}" font-size="10" font-family="Segoe UI,sans-serif" font-weight="${selectedSector === s ? "700" : "600"}" fill="${active ? "#122e29" : "#a5b0a6"}">${esc(shortName)}</text>`;
  }

  // Tile points
  const points = data.maroc
    .map((r) => {
      const cx = xScale(Number(r.longitude)).toFixed(1);
      const cy = yScale(Number(r.latitude)).toFixed(1);
      const active = !selectedSector || selectedSector === r.sector;
      return `<circle class="map-pt" data-tile-id="${r.id}" cx="${cx}" cy="${cy}" r="${active ? 5.2 : 3.4}" fill="${colorMap[r.sector]}" fill-opacity="${active ? 0.9 : 0.22}" stroke="#fffef8" stroke-width="1.2" style="cursor:pointer">
        <title>${esc(r.id)} · ${esc(r.sector)} (${Number(r.latitude).toFixed(2)}°N, ${Number(r.longitude).toFixed(2)}°)</title>
      </circle>`;
    })
    .join("");

  return `<svg class="svg-chart" viewBox="0 0 ${width} ${height}" role="img" aria-label="Carte géographique des 50 tuiles Sentinel-2 au Maroc">
    <rect x="${pad.left}" y="${pad.top}" width="${width - pad.left - pad.right}" height="${height - pad.top - pad.bottom}" fill="#f8f9f3" stroke="#ccd3c4" rx="4"/>
    ${grid}
    ${points}
    ${labels}
  </svg>`;
}

/* ---------- Views ---------- */

function overview() {
  const scratch = data.models[0];
  const resnet = data.models[1];
  const deltaF1 = (resnet.f1_macro - scratch.f1_macro) * 100;
  const wall = [0, 1, 2, 3, 4, 5]
    .map((i) => data.maroc[i])
    .map(
      (r) =>
        `<button type="button" class="tile" data-maroc-id="${r.id}"><img src="${imagePath(r.id)}" alt="Tuile de ${esc(r.sector)}"><span>${esc(r.id)} · ${esc(r.sector)}</span></button>`
    )
    .join("");

  view.innerHTML = `
    <div class="hero">
      <div>
        ${heading(
          "Vision satellite · Atlas complet",
          "Lire l’occupation<br>du sol",
          "Pipeline complet sur EuroSAT RGB : préparation stratifiée, comparaison ScratchCNN vs ResNet18, explicabilité Grad-CAM, calibration du doute (F4) et protocole externe au Maroc."
        )}
        <div class="row">
          <a class="btn" href="#modeles">Comparer les modèles →</a>
          <a class="btn secondary" href="#donnees">Explorer EuroSAT</a>
        </div>
      </div>
      <div class="wall">
        ${wall}
        <div class="caption"><span>Maroc · Sentinel-2 · 10 m/pixel</span><span>Cliquer une tuile pour inspecter</span></div>
      </div>
    </div>

    <div class="stats">
      ${stat(pct(resnet.f1_macro), "F1 macro · ResNet18", `+${num(deltaF1, 2)} pts vs ScratchCNN (${pct(scratch.f1_macro)})`, true)}
      ${stat(fmt.format(data.dataset.total), "Tuiles EuroSAT RGB", "10 classes · 64 × 64 px · 0 image corrompue")}
      ${stat("20 / 20", "Images difficiles F4 signalées", "5,02 % fausses alertes (203 / 4 043 normales)")}
      ${stat(String(data.maroc.length), "Tuiles Maroc (Sentinel-2)", "10 secteurs · double annotation en cours")}
    </div>

    <span class="tag">Parcours du projet</span>
    <h2 style="margin-top:6px">Toutes les étapes réalisées</h2>
    <div class="pipeline">
      <a class="step-card" href="#donnees">
        <span class="badge ok">1 · Validé</span>
        <strong>Jeu de données</strong>
        <small>27 000 tuiles EuroSAT, split stratifié 70/15/15 (seed 42)</small>
      </a>
      <a class="step-card" href="#modeles">
        <span class="badge ok">2 · Validé</span>
        <strong>ScratchCNN &amp; ResNet18</strong>
        <small>92,74 % → 96,69 % F1 macro sur 4 050 tuiles de test</small>
      </a>
      <a class="step-card" href="#gradcam">
        <span class="badge ok">3 · Validé</span>
        <strong>Grad-CAM &amp; Top-3</strong>
        <small>6 cas analysés (succès &amp; erreurs sur 3 classes)</small>
      </a>
      <a class="step-card" href="#doute">
        <span class="badge ok">4 · Calibré</span>
        <strong>Détection du doute F4</strong>
        <small>2/20 → 20/20 images atypiques détectées</small>
      </a>
      <a class="step-card" href="#maroc">
        <span class="badge warn">5 · Annotation</span>
        <strong>Atlas Maroc50</strong>
        <small>50 tuiles Sentinel-2 prêtes pour double lecture</small>
      </a>
    </div>

    <div class="grid">
      <article class="panel">
        <span class="tag">Jeu de données</span>
        <h3>27 000 tuiles EuroSAT RGB</h3>
        <p>Dix catégories d’occupation du sol en 64 × 64 pixels. Le découpage stratifié (70 % / 15 % / 15 %) est strictement partagé par les deux architectures sans fuite de données.</p>
        <div class="split" aria-hidden="true"><i></i><i></i><i></i></div>
        <div class="mono">18 900 entraînement · 4 050 validation · 4 050 test</div>
        <p style="margin-top:14px;margin-bottom:0">${link("#donnees", "Voir les 10 classes et échantillons →")}</p>
      </article>
      <article class="panel">
        <span class="tag">Explicabilité &amp; robustesse</span>
        <h3>Au-delà de la précision globale</h3>
        <p>ResNet18 atteint 96,69 % de F1 macro, mais reste surconfiant sur certaines images hors domaine (ex. nuages classés <em>SeaLake</em> à 100 %). Le module F4 calibré + Grad-CAM encadrent ces limites.</p>
        <div class="row" style="margin-top:14px">
          ${link("#gradcam", "Inspecter Grad-CAM →")}
          <span class="mono" style="color:var(--line)">|</span>
          ${link("#doute", "Inspecter les 20 cas F4 →")}
        </div>
      </article>
    </div>`;

  view.querySelectorAll("[data-maroc-id]").forEach((btn) => {
    btn.onclick = () => {
      const tile = data.maroc.find((m) => m.id === btn.dataset.marocId);
      if (tile) openMarocTileModal(tile);
    };
  });
}

function datasetView() {
  const ds = data.dataset;
  const maxCount = Math.max(...ds.classes.map((c) => c.total));
  const minCount = Math.min(...ds.classes.map((c) => c.total));

  const barsHtml = ds.classes
    .map((c) => {
      const share = ((100 * c.total) / ds.total).toFixed(2).replace(".", ",");
      const widthPct = ((100 * c.total) / maxCount).toFixed(1);
      return `<div class="bar-row">
        <div><strong>${esc(c.name)}</strong><div class="sub" style="font-size:12px">${esc(classLabelsFr[c.name] || "")}</div></div>
        <div class="track" style="height:14px"><div class="fill resnet" style="width:${widthPct}%"></div></div>
        <div class="mono" style="text-align:right">${fmt.format(c.total)} (${share}%)</div>
      </div>`;
    })
    .join("");

  const classCards = ds.classes
    .map(
      (c) => `
      <article class="class-card">
        <div class="row" style="justify-content:space-between">
          <strong>${esc(c.name)}</strong>
          <span class="badge neutral">${fmt.format(c.total)}</span>
        </div>
        <small class="sub">${esc(classLabelsFr[c.name] || "")}</small>
        <div class="class-thumbs">
          ${c.samples
            .map(
              (src) =>
                `<img loading="lazy" src="${src}" data-zoom-src="${src}" data-zoom-title="${esc(c.name)} · ${esc(src.split("/").pop())}" data-zoom-tag="EuroSAT RGB · 64 × 64 px" alt="Exemple ${esc(c.name)}">`
            )
            .join("")}
        </div>
        <div class="mono" style="font-size:11px;color:var(--muted)">Train ${fmt.format(c.train)} · Val ${fmt.format(c.val)} · Test ${fmt.format(c.test)}</div>
      </article>`
    )
    .join("");

  view.innerHTML = `
    ${heading(
      "Jeu de données · EuroSAT RGB",
      "27 000 tuiles satellites",
      "Toutes les images ont été vérifiées une par une (scripts/audit_eurosat.py & src/vision/check_eurosat.py) : 64 × 64 pixels RGB uint8, zéro fichier corrompu, découpage stratifié fixe (seed 42)."
    )}
    <div class="stats">
      ${stat(fmt.format(ds.total), "Images totales", "0 fichier corrompu · RGB [0, 255]", true)}
      ${stat(fmt.format(ds.splits.train), "Entraînement (70 %)", "Augmentations géométriques isolées")}
      ${stat(fmt.format(ds.splits.val), "Validation (15 %)", "Sélection checkpoint · zéro augmentation")}
      ${stat(fmt.format(ds.splits.test), "Test final (15 %)", "Évaluation unique · zéro fuite")}
    </div>

    <div class="grid">
      <article class="panel">
        <span class="tag">Équilibre des classes</span>
        <h2>Distribution par catégorie</h2>
        <p class="sub">Ratio max/min de ${(maxCount / minCount).toFixed(2).replace(".", ",")}× (3 000 vs 2 000 images pour <em>Pasture</em>), ce qui justifie le découpage stratifié et la métrique principale <strong>F1 macro</strong>.</p>
        <div class="bar-list">${barsHtml}</div>
      </article>
      <article class="panel">
        <span class="tag">Découpage stratifié</span>
        <h2>Table des effectifs</h2>
        <div class="split" aria-hidden="true"><i></i><i></i><i></i></div>
        ${table(
          ["Classe", "Total", "Train (70%)", "Val (15%)", "Test (15%)"],
          ds.classes.map((c) => [
            `<strong>${esc(c.name)}</strong>`,
            fmt.format(c.total),
            fmt.format(c.train),
            fmt.format(c.val),
            fmt.format(c.test),
          ])
        )}
      </article>
    </div>

    <article class="panel wide">
      <span class="tag">Aperçu visuel</span>
      <h2>Échantillons réels des 10 classes</h2>
      <p class="sub">Trois tuiles représentatives par classe issues directement de <code>data/raw/eurosat/eurosat/2750/</code>. Cliquer sur une vignette pour l’agrandir.</p>
      <div class="class-grid">${classCards}</div>
    </article>`;

  bindZoomImages();
}

function models(index = 1) {
  const scratch = data.models[0];
  const resnet = data.models[1];
  const model = data.models[index];
  const names = model.classes;
  const short = ["Ann.", "For.", "Herb.", "Auto.", "Ind.", "Pât.", "Perm.", "Rés.", "Riv.", "Eau"];

  const matrix = model.confusion_matrix
    .map(
      (row, i) =>
        `<tr><th scope="row">${esc(names[i])}</th>${row
          .map(
            (n, j) =>
              `<td title="${esc(names[i])} → ${esc(names[j])} : ${n}" style="background:rgba(${
                i === j ? "20,61,50" : "199,123,40"
              },${
                n === 0 ? 0.02 : (i === j ? 0.08 + 0.65 * (n / model.support_per_class[names[i]]) : 0.14 + 0.65 * Math.min(1, n / 25)).toFixed(3)
              });color:${i === j && n / model.support_per_class[names[i]] > 0.55 ? "#fffef8" : "inherit"}">${n}</td>`
          )
          .join("")}</tr>`
    )
    .join("");

  // Extract top confusion pairs for selected model
  const confusions = [];
  model.confusion_matrix.forEach((row, i) => {
    row.forEach((count, j) => {
      if (i !== j && count > 0) confusions.push({ actual: names[i], pred: names[j], count });
    });
  });
  confusions.sort((a, b) => b.count - a.count);
  const topConfusions = confusions.slice(0, 6);

  // Per-class F1 grouped comparison
  const perClassBars = names
    .map((cls) => {
      const fS = scratch.per_class_f1[cls];
      const fR = resnet.per_class_f1[cls];
      const delta = (fR - fS) * 100;
      return `<div class="bar-row">
        <div><strong>${esc(cls)}</strong><div class="sub" style="font-size:11px">${esc(classLabelsFr[cls])}</div></div>
        <div class="bar-tracks">
          <div class="track" title="ResNet18 : ${pct(fR)}"><div class="fill resnet" style="width:${(fR * 100).toFixed(2)}%"></div></div>
          <div class="track" title="ScratchCNN : ${pct(fS)}"><div class="fill scratch" style="width:${(fS * 100).toFixed(2)}%"></div></div>
        </div>
        <div class="delta-pos">+${num(delta, 2)} pts<div class="mono" style="font-weight:normal;color:var(--muted)">${pct(fR, 1)}</div></div>
      </div>`;
    })
    .join("");

  // Training curves SVG
  const histS = data.histories.ScratchCNN;
  const histR = data.histories.ResNet18;
  const f1Chart = buildLineChartSVG({
    yLabel: "F1 macro (validation)",
    yMin: 0.65,
    yMax: 1.0,
    yFmt: (v) => `${Math.round(v * 100)}%`,
    series: [
      {
        label: "ResNet18",
        color: "#143d32",
        width: 2.8,
        points: histR.map((r) => ({ x: r.epoch, y: r.val_macro_f1, highlight: r.epoch === resnet.epoch })),
      },
      {
        label: "ScratchCNN",
        color: "#8ca66b",
        width: 2.4,
        points: histS.map((r) => ({ x: r.epoch, y: r.val_macro_f1, highlight: r.epoch === scratch.epoch })),
      },
    ],
  });

  const lossChart = buildLineChartSVG({
    yLabel: "Loss (validation)",
    yMin: 0,
    yMax: 0.9,
    yFmt: (v) => num(v, 2),
    series: [
      {
        label: "ResNet18 val_loss",
        color: "#143d32",
        width: 2.8,
        points: histR.map((r) => ({ x: r.epoch, y: r.val_loss, highlight: r.epoch === resnet.epoch })),
      },
      {
        label: "ScratchCNN val_loss",
        color: "#8ca66b",
        width: 2.4,
        points: histS.map((r) => ({ x: r.epoch, y: r.val_loss, highlight: r.epoch === scratch.epoch })),
      },
    ],
  });

  const totalSecS = histS.reduce((a, r) => a + r.seconds, 0);
  const totalSecR = histR.reduce((a, r) => a + r.seconds, 0);
  const modelName = data.comparison[index].modele;

  view.innerHTML = `
    ${heading(
      "Évaluation EuroSAT",
      "Comparaison des modèles",
      "Le F1 macro accorde le même poids aux dix classes. Le meilleur checkpoint de chaque architecture est sélectionné sur validation avant l’unique passage sur le jeu de test (4 050 tuiles)."
    )}

    <article class="panel">
      ${table(
        ["Modèle", "Époque retenue", "Durée totale (GPU)", "F1 validation", "F1 test", "Accuracy test"],
        data.comparison.map((r, i) => [
          `<strong>${esc(r.modele)}</strong>`,
          `Époque ${esc(r.epoch)} / ${i === 0 ? histS.length : histR.length}`,
          `${Math.round((i === 0 ? totalSecS : totalSecR) / 60)} min ${Math.round((i === 0 ? totalSecS : totalSecR) % 60)} s`,
          pct(r.val_f1_macro),
          `<strong>${pct(r.test_f1_macro)}</strong>`,
          pct(r.test_accuracy),
        ])
      )}
    </article>

    <div class="grid wide">
      <article class="panel">
        <span class="tag">Apprentissage</span>
        <h3>Progression du F1 macro (validation)</h3>
        <div class="legend">
          <span><i class="dot" style="background:#143d32"></i>ResNet18 (6 époques)</span>
          <span><i class="dot" style="background:#8ca66b"></i>ScratchCNN (8 époques)</span>
          <span><i class="dot" style="background:#c77b28"></i>Checkpoint retenu</span>
        </div>
        <div class="svg-wrap">${f1Chart}</div>
      </article>
      <article class="panel">
        <span class="tag">Convergence</span>
        <h3>Perte de validation (val_loss)</h3>
        <div class="legend">
          <span><i class="dot" style="background:#143d32"></i>ResNet18 (min 0,110 à E4)</span>
          <span><i class="dot" style="background:#8ca66b"></i>ScratchCNN (min 0,243 à E8)</span>
        </div>
        <div class="svg-wrap">${lossChart}</div>
      </article>
    </div>

    <article class="panel wide">
      <span class="tag">Détail par classe · Test EuroSAT</span>
      <h2>F1 par catégorie : ResNet18 vs ScratchCNN</h2>
      <div class="legend">
        <span><i class="dot" style="background:#143d32"></i>ResNet18</span>
        <span><i class="dot" style="background:#98b07b"></i>ScratchCNN</span>
      </div>
      <div class="bar-list" style="margin-top:12px">${perClassBars}</div>
    </article>

    <article class="panel wide">
      <div class="row" style="justify-content:space-between">
        <div>
          <span class="tag">Analyse d’erreurs</span>
          <h2 style="margin-top:4px">Matrice de confusion · ${esc(modelName)}</h2>
        </div>
        <button type="button" class="btn secondary" id="open-conf-img">Voir la planche PNG comparée</button>
      </div>
      <p class="sub">Lignes : classes réelles. Colonnes : classes prédites. Diagonale en vert (prédictions exactes), hors diagonale en ambre (confusions).</p>
      <div class="controls">
        ${data.comparison
          .map(
            (r, i) =>
              `<button type="button" class="chip" data-model="${i}" aria-pressed="${i === index}">${esc(r.modele)} (${pct(r.test_f1_macro)})</button>`
          )
          .join("")}
      </div>
      <div class="scroll">
        <table class="tbl heat">
          <thead><tr><th>Classe réelle</th>${short
            .map((s, i) => `<th title="${esc(names[i])}">${s}</th>`)
            .join("")}</tr></thead>
          <tbody>${matrix}</tbody>
        </table>
      </div>
      <h3 style="margin-top:20px">Principales confusions (${esc(modelName)})</h3>
      ${table(
        ["Classe réelle", "Prédite comme", "Nombre de tuiles"],
        topConfusions.map((c) => [
          `${esc(c.actual)} <span class="sub">(${esc(classLabelsFr[c.actual])})</span>`,
          `${esc(c.pred)} <span class="sub">(${esc(classLabelsFr[c.pred])})</span>`,
          `<strong>${c.count}</strong>`,
        ])
      )}
    </article>`;

  view.querySelectorAll("[data-model]").forEach((b) => {
    b.onclick = () => models(Number(b.dataset.model));
  });
  const btnImg = view.querySelector("#open-conf-img");
  if (btnImg) {
    btnImg.onclick = () =>
      openImageModal(
        `${res}/comparison_confusion.png`,
        "Matrices de confusion comparées (ScratchCNN vs ResNet18)",
        "Évaluation EuroSAT",
        `Fichier source : ${res}/comparison_confusion.png`
      );
  }
}

function grad(group = "SeaLake") {
  const labels = {
    SeaLake: "Mer ou lac",
    PermanentCrop: "Cultures permanentes",
    AnnualCrop: "Cultures annuelles",
  };
  const notes = {
    SeaLake:
      "Sur SeaLake_2182, la forêt obtient 96,63 % et la vraie classe arrive troisième avec 0,98 %. À l’inverse, sur SeaLake_1735 (prédiction correcte à 47,84 %), le système déclenche bien un drapeau « à vérifier ».",
    PermanentCrop:
      "Sur PermanentCrop_2423, la végétation herbacée arrive première (80,57 %). La vraie classe reste deuxième avec 16,46 % : le Top-3 conserve la bonne piste.",
    AnnualCrop:
      "Sur AnnualCrop_238, le modèle privilégie la culture permanente à 99,02 %. Une seule date renseigne peu sur le cycle annuel vs pérenne des parcelles.",
  };

  const groupRows = data.grad.filter((r) => r.actual === group);
  const cardsHtml = groupRows
    .map((r) => {
      const file = r.path.split("/").pop();
      const correct = r.classe_1 === r.actual;
      const toVerify = String(r.a_verifier).toLowerCase() === "true";
      const top3 = [
        { cls: r.classe_1, score: Number(r.score_1) },
        { cls: r.classe_2, score: Number(r.score_2) },
        { cls: r.classe_3, score: Number(r.score_3) },
      ];
      return `
        <div class="grad-card">
          <div class="grad-head">
            <img class="grad-thumb" src="${eurosatPath(r.path)}" data-zoom-src="${eurosatPath(r.path)}" data-zoom-title="${esc(file)} (réel : ${esc(r.actual)})" data-zoom-tag="Tuile EuroSAT · 64 × 64 px" alt="Tuile ${esc(file)}">
            <div>
              <div class="row" style="gap:6px">
                <span class="badge ${correct ? "ok" : "err"}">${correct ? "Prédiction correcte" : "Erreur de test"}</span>
                ${toVerify ? '<span class="badge warn">À vérifier</span>' : ""}
              </div>
              <strong style="display:block;margin-top:5px">${esc(file)}</strong>
              <small class="sub">Classe réelle : <b>${esc(r.actual)}</b></small>
            </div>
          </div>
          ${top3
            .map(
              (t, idx) => `
            <div class="top3-row">
              <span>${idx + 1}. ${esc(t.cls)}${t.cls === r.actual ? " ★" : ""}</span>
              <div class="track"><div class="fill prob${idx > 0 ? " alt" : ""}" style="width:${Math.max(1, t.score * 100).toFixed(1)}%"></div></div>
              <span class="mono" style="text-align:right">${pct(t.score)}</span>
            </div>`
            )
            .join("")}
        </div>`;
    })
    .join("");

  view.innerHTML = `
    ${heading(
      "Interprétation · ResNet18",
      "Les prédictions à la loupe",
      "Pour chaque classe, comparez un exemple correct et une erreur du jeu de test. Les scores Top-3 et les cartes Grad-CAM expliquent la classe prédite au premier rang."
    )}
    <div class="controls">
      ${Object.entries(labels)
        .map(
          ([k, l]) =>
            `<button type="button" class="chip" data-group="${k}" aria-pressed="${group === k}">${l} (${k})</button>`
        )
        .join("")}
    </div>
    <article class="panel">
      <img class="fluid zoomable" src="${res}/gradcam/${group}.png" data-zoom-src="${res}/gradcam/${group}.png" data-zoom-title="Grad-CAM · ${esc(labels[group])}" data-zoom-tag="ResNet18 · Couche layer4[-1]" alt="Exemples ${esc(labels[group])}, images originales, cartes Grad-CAM et scores Top-3">
      <p class="activeInfo" style="margin-top:14px">${notes[group]}</p>
      <small class="sub">Cliquer sur la planche ou les vignettes pour agrandir. La carte issue de la dernière couche convolutionnelle est interpolée depuis une grille de 2 × 2.</small>
      <div class="grad-cards">${cardsHtml}</div>
    </article>`;

  view.querySelectorAll("[data-group]").forEach((b) => {
    b.onclick = () => grad(b.dataset.group);
  });
  bindZoomImages();
}

function doubt(categoryFilter = "all") {
  const french = {
    nuage: "Nuages",
    echelle: "Hors échelle",
    hors_sujet: "Hors sujet",
    normale: "Tuiles normales · fausses alertes",
  };
  const catShort = { all: "Toutes (20)", nuage: "Nuages (7)", echelle: "Hors échelle (7)", hors_sujet: "Hors sujet (6)" };
  const gateThr = data.f4_calibration && data.f4_calibration.gate ? data.f4_calibration.gate.threshold : null;
  const items = (data.f4_items || []).filter(
    (it) => categoryFilter === "all" || it.category === categoryFilter
  );

  const cardsHtml = items
    .map(
      (it) => `
      <div class="f4-card">
        <div class="f4-top">
          <img loading="lazy" src="${it.img}" data-zoom-src="${it.img}" data-zoom-title="${esc(it.file)} · ${esc(french[it.category])}" data-zoom-tag="Lot F4 · Distance ${num(it.distance, 2)}" alt="${esc(it.file)}">
          <div class="f4-meta">
            <b>${esc(it.file)}</b>
            <div class="sub">${esc(french[it.category])}</div>
            <div style="margin-top:5px;display:flex;gap:4px;flex-wrap:wrap">
              <span class="badge ${it.baseline ? "ok" : "err"}">Avant : ${it.baseline ? "Alerte" : "Manqué"}</span>
              <span class="badge ${it.flag ? "ok" : "err"}">Après : ${it.flag ? "Signalé" : "Manqué"}</span>
            </div>
          </div>
        </div>
        <div class="kv" style="padding:4px 0;font-size:12px">
          <span>Prédit par ResNet18</span>
          <span class="mono">${esc(it.prediction)} (${pct(it.score, 1)})</span>
        </div>
        <div class="kv" style="padding:4px 0;font-size:12px">
          <span>Distance atypique</span>
          <strong class="mono">${num(it.distance, 2)}${gateThr ? ` / seuil ${num(gateThr, 2)}` : ""}</strong>
        </div>
        <div class="f4-reason">${esc(it.reasons)}</div>
      </div>`
    )
    .join("");

  view.innerHTML = `
    ${heading(
      "Contrôle de qualité · F4",
      "Quand demander une vérification ?",
      "L’incertitude softmax seule ne signale que 2 images difficiles sur 20 car ResNet18 reste surconfiant hors domaine. Le filtre calibré associe incertitude et distance d’aspect (couleur/texture) apprise sur EuroSAT normal."
    )}
    <div class="stats">
      ${stat("2 → 20", "Alertes sur 20 images F4", "Objectif du projet : ≥ 14 / 20", true)}
      ${stat("5,02 %", "Fausses alertes (test)", "203 / 4 043 tuiles normales (vs 2,05 % avant)")}
      ${stat(gateThr ? num(gateThr, 2) : "2,60", "Seuil de distance retenu", "Calibré sur 26 F4 + 4 040 normales (val)")}
      ${stat("26", "Lot de validation séparé", "Évite le sur-ajustement sur les 20 cas de test")}
    </div>

    <div class="grid">
      <article class="panel">
        <span class="tag">Synthèse avant / après</span>
        <h2>Le compromis sur le test</h2>
        ${table(
          ["Type d’entrée", "Images", "Alertes avant", "Alertes après"],
          data.f4.map((r) => [
            french[r.category] || r.category,
            fmt.format(r.total),
            r.avant,
            `<strong>${r.apres}</strong>`,
          ])
        )}
        <p class="activeInfo" style="margin-top:14px">
          Le réglage a utilisé un lot de validation indépendant. Sur les tuiles normales du test, la détection à 100 % des 20 cas difficiles coûte 120 alertes supplémentaires (83 → 203).
        </p>
        <div class="row">
          <button type="button" class="btn secondary" id="open-f4-planche">Voir la planche F4 complète</button>
          ${link(`${res}/f4_calibre/test.csv`, "Télécharger test.csv")}
        </div>
      </article>
      <article class="panel">
        <span class="tag">Calibration · 102 seuils évalués</span>
        <h2>Courbe Rappel vs Fausses alertes</h2>
        <p class="sub">Compromis mesuré sur le lot de validation séparé (<code>calibration_grid.csv</code>). Le point ambre indique le seuil retenu dans <code>review_gate.npz</code>.</p>
        <div class="svg-wrap">${buildCalibrationSVG()}</div>
      </article>
    </div>

    <article class="panel wide">
      <span class="tag">Inspection par image · 20 cas difficiles</span>
      <h2>Galerie des images F4 testées</h2>
      <p class="sub">Chaque carte montre l’image réelle, la prédiction surconfiante de ResNet18, la distance atypique et le changement de statut avant/après calibration.</p>
      <div class="controls">
        ${Object.entries(catShort)
          .map(
            ([k, label]) =>
              `<button type="button" class="chip" data-f4cat="${k}" aria-pressed="${categoryFilter === k}">${label}</button>`
          )
          .join("")}
      </div>
      <div class="f4-grid">${cardsHtml}</div>
    </article>`;

  view.querySelectorAll("[data-f4cat]").forEach((b) => {
    b.onclick = () => doubt(b.dataset.f4cat);
  });
  const btnPlanche = view.querySelector("#open-f4-planche");
  if (btnPlanche) {
    btnPlanche.onclick = () =>
      openImageModal(
        `${res}/f4/planche.png`,
        "Planche complète des 20 images difficiles F4",
        "Contrôle de qualité F4",
        `Fichier source : ${res}/f4/planche.png`
      );
  }
  bindZoomImages();
}

function atlas(initialSector = "", initialQuery = "") {
  const sectors = [...new Set(data.maroc.map((r) => r.sector))].sort();
  let selectedSector = initialSector;
  let searchQuery = initialQuery;

  view.innerHTML = `
    ${heading(
      "Test externe · Sentinel-2 L2A",
      "Atlas du Maroc",
      "50 tuiles de 640 × 640 m (10 m/pixel), acquises en mai et juin 2024 sur 10 secteurs marocains sans nuages (SCL = 0 %). Le F1 marocain sera calculé après la double annotation indépendante et l’arbitrage."
    )}

    <div class="row">
      <a class="btn" download href="${res}/maroc50/membre_1.zip">Kit membre 1 ↓</a>
      <a class="btn" download href="${res}/maroc50/membre_2.zip">Kit membre 2 ↓</a>
      <button type="button" class="btn secondary" id="open-maroc-planche">Planche des 50 tuiles</button>
      ${link(`${res}/maroc50/manifest.csv`, "Manifeste & coordonnées (CSV)")}
    </div>

    <div class="atlas-top">
      <article class="panel">
        <span class="tag">Répartition géographique</span>
        <h3>10 secteurs · 5 sites par secteur</h3>
        <p class="sub" style="margin-bottom:8px">Cliquer un point sur la carte pour ouvrir les métadonnées Sentinel-2 de la tuile.</p>
        <div class="svg-wrap" id="maroc-map"></div>
      </article>
      <article class="panel">
        <span class="tag">${data.maroc_eval ? "Résultats après double lecture" : "Protocole de double lecture"}</span>
        <h3>${data.maroc_eval ? "Évaluation externe Maroc50" : "Évaluation en aveugle"}</h3>
        ${
          data.maroc_eval
            ? `
          <div class="kv"><span>Tuiles évaluables</span><strong>${data.maroc_eval.n_evaluable} / ${data.maroc_eval.n_total}</strong></div>
          <div class="kv"><span>Accord brut / Kappa</span><span class="mono">${pct(data.maroc_eval.accord, 1)}${data.maroc_eval.kappa != null ? ` · κ = ${num(data.maroc_eval.kappa, 3)}` : ""}</span></div>
          <div class="kv"><span>F1 Maroc (classes présentes)</span><strong>${pct(data.maroc_eval.f1_maroc_classes_presentes)}</strong></div>
          <div class="kv"><span>F1 EuroSAT (mêmes classes)</span><span class="mono">${pct(data.maroc_eval.f1_eurosat_memes_classes)}</span></div>
          <div class="kv"><span>Écart Maroc vs EuroSAT</span><span class="badge ${data.maroc_eval.ecart_points >= -10 ? "ok" : "warn"}">${num(data.maroc_eval.ecart_points, 2)} pts</span></div>
          <div class="kv"><span>Classes absentes</span><span class="mono" style="font-size:11px">${data.maroc_eval.classes_absentes.length ? esc(data.maroc_eval.classes_absentes.join(", ")) : "Aucune"}</span></div>`
            : `
          <div class="kv"><span>Tuiles / Secteurs</span><strong>50 tuiles · 10 secteurs</strong></div>
          <div class="kv"><span>Période d’acquisition</span><span class="mono">Mai – Juin 2024</span></div>
          <div class="kv"><span>Couverture nuageuse SCL</span><span class="badge ok">0 % sur toutes les tuiles</span></div>
          <div class="kv"><span>Prédictions modèle</span><span class="badge warn">Réservées (aveugle)</span></div>
          <p class="activeInfo" style="margin-top:12px;font-size:13px">
            Après retour des deux fichiers d’annotation, lancer :<br>
            <code>python -m scripts.maroc50 evaluate annotation_membre_1.csv annotation_membre_2.csv</code>
          </p>`
        }
      </article>
    </div>

    <div class="controls">
      <label for="sector">Secteur</label>
      <select id="sector">
        <option value="">Tous les secteurs (${sectors.length})</option>
        ${sectors.map((s) => `<option value="${esc(s)}"${s === selectedSector ? " selected" : ""}>${esc(s)}</option>`).join("")}
      </select>
      <input type="search" id="tile-search" placeholder="Rechercher ID (ex. MA012) ou secteur…" value="${esc(searchQuery)}" aria-label="Rechercher une tuile">
      <span id="count" class="mono"></span>
    </div>

    <div class="gallery" id="tiles"></div>`;

  const sel = view.querySelector("#sector");
  const searchInput = view.querySelector("#tile-search");
  const mapHost = view.querySelector("#maroc-map");
  const tilesHost = view.querySelector("#tiles");
  const countEl = view.querySelector("#count");

  function updateAtlas() {
    selectedSector = sel.value;
    searchQuery = searchInput.value.trim().toLowerCase();

    mapHost.innerHTML = buildMoroccoMapSVG(selectedSector);
    mapHost.querySelectorAll(".map-pt").forEach((pt) => {
      pt.addEventListener("click", () => {
        const tile = data.maroc.find((m) => m.id === pt.dataset.tileId);
        if (tile) openMarocTileModal(tile);
      });
    });

    const rows = data.maroc.filter((r) => {
      const matchSector = !selectedSector || r.sector === selectedSector;
      const matchQuery =
        !searchQuery ||
        r.id.toLowerCase().includes(searchQuery) ||
        r.sector.toLowerCase().includes(searchQuery) ||
        r.scene.toLowerCase().includes(searchQuery);
      return matchSector && matchQuery;
    });

    countEl.textContent = `${rows.length} tuile${rows.length > 1 ? "s" : ""} affichée${rows.length > 1 ? "s" : ""}`;
    tilesHost.innerHTML = rows
      .map(
        (r) => `
      <figure tabindex="0" role="button" data-tile-id="${r.id}" aria-label="Inspecter ${esc(r.id)}, ${esc(r.sector)}">
        <img loading="lazy" src="${imagePath(r.id)}" alt="Tuile ${esc(r.id)}, ${esc(r.sector)}">
        <figcaption>
          <b>${esc(r.id)}</b> · ${esc(r.sector)}
          <small>${esc(r.date.slice(0, 10))} · ${Number(r.latitude).toFixed(2)}°N</small>
        </figcaption>
      </figure>`
      )
      .join("");

    tilesHost.querySelectorAll("[data-tile-id]").forEach((fig) => {
      const open = () => {
        const tile = data.maroc.find((m) => m.id === fig.dataset.tileId);
        if (tile) openMarocTileModal(tile);
      };
      fig.onclick = open;
      fig.onkeydown = (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          open();
        }
      };
    });
  }

  sel.onchange = updateAtlas;
  searchInput.oninput = updateAtlas;
  view.querySelector("#open-maroc-planche").onclick = () =>
    openImageModal(
      `${res}/maroc50/planche.png`,
      "Planche complète des 50 tuiles Sentinel-2 (Maroc50)",
      "Test externe Maroc50",
      `Fichier source : ${res}/maroc50/planche.png`
    );

  updateAtlas();
}

function bindZoomImages() {
  view.querySelectorAll("[data-zoom-src]").forEach((img) => {
    img.onclick = () =>
      openImageModal(
        img.dataset.zoomSrc,
        img.dataset.zoomTitle || img.alt || "Aperçu",
        img.dataset.zoomTag || "TerraVue",
        "",
        img.classList.contains("grad-thumb") || img.closest(".class-thumbs") || img.closest(".f4-top")
      );
  });
}

function ragView() {
  view.innerHTML =
    heading(
      "Recherche documentaire",
      "Explorer les sources",
      "Recherchez un passage parmi les documents territoriaux. Chaque résultat indique son organisme, sa date et sa page."
    ) +
    `<form id="rag-form" class="panel rag-form">
      <label for="rag-question">Votre question</label>
      <div class="rag-controls"><input id="rag-question" name="question" maxlength="500" required placeholder="Quelle est la résolution spatiale de Sentinel-2 ?"><button class="btn" type="submit">Rechercher</button><button class="btn secondary" id="rag-generate" type="button">Réponse NVIDIA</button></div>
    </form>
    <div id="rag-status" class="activeInfo" role="status">La recherche couvre 30 documents indexés, dont deux par OCR. La réponse NVIDIA nécessite une clé API côté serveur. Vérifiez les passages et les réponses.</div>
    <div id="rag-answer" class="panel rag-hit" hidden></div>
    <div id="rag-results" class="rag-results"></div>`;

  const form = view.querySelector("#rag-form");
  const status = view.querySelector("#rag-status");
  const answerBox = view.querySelector("#rag-answer");
  const results = view.querySelector("#rag-results");
  const runRag = async (generated) => {
    const question = form.elements.question.value.trim();
    if (!question) return;
    status.textContent = generated ? "Génération NVIDIA en cours…" : "Recherche en cours…";
    answerBox.hidden = true;
    results.replaceChildren();
    try {
      const response = generated
        ? await fetch("/api/rag/answer", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ question })
          })
        : await fetch(`/api/rag/search?q=${encodeURIComponent(question)}`);
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.error || "Recherche indisponible.");
      if (!payload.passages.length) {
        status.textContent = payload.answer;
        return;
      }
      const label = payload.mode === "verification_required"
        ? "Réponse NVIDIA à vérifier"
        : generated ? "Réponse provisoire NVIDIA" : "Extrait retrouvé";
      answerBox.innerHTML = `<span class="tag">${label}</span><p>${esc(payload.answer).replaceAll("\n", "<br>")}</p>`;
      answerBox.hidden = false;
      status.textContent = `${payload.passages.length} passage${payload.passages.length > 1 ? "s" : ""} retrouvé${payload.passages.length > 1 ? "s" : ""}. Vérifiez la source avant de conclure.`;
      results.innerHTML = payload.passages.map((hit) => {
        const source = new URL(hit.source_url);
        const safeUrl = ["https:", "http:"].includes(source.protocol) ? source.href : "#";
        return `<article class="panel rag-hit"><span class="tag">${esc(hit.organization)} · ${esc(hit.publication_date)} · p. ${Number(hit.page)}</span><h2>${esc(hit.title)}</h2><p>${esc(hit.text)}</p><a class="link" href="${esc(safeUrl)}" target="_blank" rel="noopener noreferrer">Ouvrir la source ↗</a></article>`;
      }).join("");
    } catch (error) {
      status.textContent = error instanceof TypeError
        ? "Démarrez le serveur local avec python -m src.rag.web, puis ouvrez http://127.0.0.1:8765."
        : error.message;
    }
  };
  form.onsubmit = (event) => { event.preventDefault(); runRag(false); };
  view.querySelector("#rag-generate").onclick = () => runRag(true);
}

function render() {
  const raw = location.hash.slice(1);
  const key = Object.hasOwn(sections, raw) ? raw : "synthese";
  document.querySelector("nav").innerHTML = Object.entries(sections)
    .map(
      ([id, label]) =>
        `<a href="#${id}" ${id === key ? 'aria-current="page"' : ""}>${label}</a>`
    )
    .join("");
  ({
    synthese: overview,
    donnees: datasetView,
    modeles: () => models(1),
    gradcam: () => grad("SeaLake"),
    doute: () => doubt("all"),
    maroc: () => atlas(),
    rag: ragView,
  })[key]();
  document.title = `${sections[key]} · TerraVue`;
  window.scrollTo(0, 0);
}

window.addEventListener("hashchange", render);
render();
