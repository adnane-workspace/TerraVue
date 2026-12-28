"""Package a blind visual review of the six preselected T1/T2 image pairs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image, ImageDraw, ImageFont

from scripts.run_bitemporal_cohort import COHORT, RESULT_ROOT, _read_csv


OUTPUT = RESULT_ROOT / "revue_visuelle_6_sites.zip"
BOARD = RESULT_ROOT / "planche_6_sites.png"


def prepare(output: Path = OUTPUT) -> Path:
    cohort = _read_csv(COHORT)
    if len(cohort) != 6:
        raise ValueError("La cohorte fixée doit contenir six sites.")
    sheet = Image.new("RGB", (510, len(cohort) * 250 + 20), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    rows = []
    for index, row in enumerate(cohort):
        site_id = row["site_id"]
        folder = RESULT_ROOT / site_id
        source = json.loads((folder / "sources.json").read_text(encoding="utf-8"))
        t1_date, t2_date = source["t1"]["date"][:10], source["t2"]["date"][:10]
        y = 20 + index * 250
        draw.text((16, y), f"{site_id} - {row['sector']}", fill="#17392f", font=font)
        for label, x, day in (("t1", 16, t1_date), ("t2", 270, t2_date)):
            path = folder / f"{label}.png"
            with Image.open(path) as image:
                if image.size != (64, 64):
                    raise ValueError(f"Image non conforme : {path}")
                sheet.paste(image.convert("RGB").resize((224, 224), Image.Resampling.NEAREST),
                            (x, y + 18))
            draw.text((x + 4, y + 224), f"{label.upper()} {day}", fill="white",
                      stroke_width=2, stroke_fill="black", font=font)
        rows.append({"site_id": site_id, "secteur": row["sector"], "date_t1": t1_date,
                     "date_t2": t2_date, "changement_visible": "",
                     "indice_visuel": "", "relecteur": ""})

    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Kit déjà présent : {output}")
    sheet.save(BOARD)
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        from io import BytesIO, StringIO

        picture = BytesIO()
        sheet.save(picture, format="PNG")
        archive.writestr("planche.png", picture.getvalue())
        grid = StringIO(newline="")
        writer = csv.DictWriter(grid, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
        archive.writestr("annotation_visuelle.csv", "\ufeff" + grid.getvalue())
        archive.writestr("guide.md", """# Relecture visuelle indépendante T1/T2

Observer chaque paire à partir des images seules, avant de consulter les prédictions.
Chaque tuile couvre la même emprise de 640 x 640 m, à 10 m/pixel.
Dans annotation_visuelle.csv, utiliser oui, non ou incertain pour changement_visible.
Décrire l'indice visuel et inscrire le nom du relecteur sur chaque ligne.
Un changement de couleur ou de végétation saisonnière ne prouve pas une conversion
durable de l'occupation du sol. Noter ces cas comme incertains et expliquer pourquoi.
Après cette lecture, comparer les observations au résumé du modèle.
""")
        for row in cohort:
            for label in ("t1", "t2"):
                site_id = row["site_id"]
                archive.write(RESULT_ROOT / site_id / f"{label}.png",
                              f"tuiles/{site_id}_{label}.png")
    return output


if __name__ == "__main__":
    print(prepare())
