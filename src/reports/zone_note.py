"""Build a provisional, source-checked territorial note for a real local zone."""

from __future__ import annotations

import io
import json
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.geospatial.zones import summarize_zone


def _mosaic(zone: dict, label: str) -> io.BytesIO:
    rows, cols = zone["grille_tuiles"]
    canvas = PILImage.new("RGB", (cols * 64, rows * 64))
    for tile in zone["tuiles"]:
        analysis = json.loads(Path(tile["path"]).read_text(encoding="utf-8-sig"))
        source = Path(analysis["sources"][f"{label}_rgb"]["path"])
        if not source.is_absolute():
            source = Path(__file__).resolve().parents[2] / source
        import rasterio

        with rasterio.open(source) as dataset:
            rgb = dataset.read((1, 2, 3)).transpose(1, 2, 0)
        canvas.paste(PILImage.fromarray(rgb), (tile["col"] * 64, tile["row"] * 64))
    buffer = io.BytesIO()
    canvas.save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


def build_zone_note(zone_json: Path, output: Path) -> Path:
    """Recompute the input summary before writing; never turn a pilot tile into a zone."""
    if output.exists():
        raise FileExistsError(f"PDF déjà présent : {output}")
    zone = json.loads(zone_json.read_text(encoding="utf-8-sig"))
    paths = [Path(tile["path"]) for tile in zone["tuiles"]]
    checked = summarize_zone(paths, zone["zone_id"])
    if json.dumps(zone, sort_keys=True) != json.dumps(checked, sort_keys=True):
        raise ValueError("Le résumé de zone ne correspond plus aux analyses sources.")
    styles = getSampleStyleSheet()
    story = [Paragraph(f"TerraVue - note territoriale provisoire : {escape(zone['zone_id'])}",
                       styles["Title"]),
             Paragraph("Les classes et les surfaces ci-dessous sont des sorties du modèle. "
                       "Cette note ne confirme aucun changement réel ni décision foncière.",
                       styles["BodyText"]), Spacer(1, 0.4 * cm),
             Paragraph(f"Dates : {escape(zone['dates'][0])} et {escape(zone['dates'][1])}. "
                       f"CRS : {escape(zone['crs'])}. Emprise : {zone['surface_emprise_km2']:.4f} km² "
                       f"({zone['grille_tuiles'][0]} × {zone['grille_tuiles'][1]} tuiles à 10 m/pixel).",
                       styles["BodyText"])]
    buffers = []
    maps = []
    map_width = min(7.7, 12 * zone["grille_tuiles"][1] / zone["grille_tuiles"][0])
    for label in ("t1", "t2"):
        buffer = _mosaic(zone, label)
        buffers.append(buffer)
        maps.append([Paragraph(f"Composite RGB {label.upper()} - "
                               f"{escape(zone['surfaces_par_date'][label]['date'])}",
                               styles["Heading2"]),
                     Image(buffer, width=map_width * cm, height=map_width * cm *
                           zone["grille_tuiles"][0] / zone["grille_tuiles"][1])])
    map_table = Table([[maps[0][0], maps[1][0]], [maps[0][1], maps[1][1]]],
                      colWidths=[8.4 * cm, 8.4 * cm])
    map_table.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story.extend([Spacer(1, 0.5 * cm), map_table, PageBreak()])
    story.append(Paragraph("Surfaces par classe prédite", styles["Heading2"]))
    rows = [["Date", "Classe", "Prédite km²", "Basse F4", "Haute F4"]]
    for label in ("t1", "t2"):
        for name, values in zone["surfaces_par_date"][label]["classes"].items():
            if values["surface_predite_km2"] or values["borne_haute_f4_km2"]:
                rows.append([label.upper(), name,
                             f"{values['surface_predite_km2']:.4f}",
                             f"{values['borne_basse_f4_km2']:.4f}",
                             f"{values['borne_haute_f4_km2']:.4f}"])
    table = Table(rows, repeatRows=1, colWidths=[2 * cm, 5 * cm, 3 * cm, 3 * cm, 3 * cm])
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#173e32")),
                               ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                               ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
                               ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story.extend([table, Spacer(1, 0.35 * cm),
                  Paragraph(f"Transitions de classes candidates : {zone['transitions_de_classe_candidates']} "
                            f"tuile(s), soit {zone['surface_tuiles_avec_transition_candidate_km2']:.4f} km² "
                            "de tuiles concernées, sans mesure du changement réel.", styles["BodyText"]),
                  Paragraph(escape(zone["limite"]), styles["BodyText"]),
                  Paragraph("Sources locales contrôlées", styles["Heading2"])])
    for tile in zone["tuiles"]:
        story.append(Paragraph(f"{escape(tile['site_id'])} : {escape(tile['path'])} "
                               f"(SHA-256 {tile['sha256'][:16]}...).", styles["BodyText"]))
    story.append(Paragraph("Relecture visuelle, validation terrain et corrections éventuelles "
                           "à documenter avant usage décisionnel.", styles["BodyText"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(str(output), pagesize=(21 * cm, 29.7 * cm),
                                 leftMargin=2 * cm, rightMargin=2 * cm,
                                 topMargin=1.7 * cm, bottomMargin=1.7 * cm,
                                 title=f"TerraVue - note provisoire {zone['zone_id']}")
    document.build(story)
    return output
