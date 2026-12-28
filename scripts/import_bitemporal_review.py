"""Validate and preserve the independent six-site visual review CSV."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

from scripts.run_bitemporal_cohort import COHORT, RESULT_ROOT, _read_csv, run


OUTPUT = RESULT_ROOT / "visual_review.csv"
FIELDS = ("site_id", "secteur", "date_t1", "date_t2", "changement_visible",
          "indice_visuel", "relecteur")


def import_review(input_path: Path, output: Path = OUTPUT) -> Path:
    rows = _read_csv(input_path)
    cohort = {row["site_id"]: row for row in _read_csv(COHORT)}
    if not rows or set(rows[0]) != set(FIELDS):
        raise ValueError("Colonnes attendues : " + ", ".join(FIELDS))
    if len(rows) != len(cohort) or len({row["site_id"] for row in rows}) != len(cohort):
        raise ValueError("La relecture doit contenir les six sites distincts.")
    if output.exists():
        raise FileExistsError(f"Une relecture importée existe déjà : {output}")
    for row in rows:
        site_id = row["site_id"]
        summary = RESULT_ROOT / site_id / "analysis.json"
        if site_id not in cohort or not summary.is_file():
            raise ValueError(f"Site absent du pilote : {site_id}")
        analysis = json.loads(summary.read_text(encoding="utf-8"))
        if (row["secteur"] != cohort[site_id]["sector"] or
                row["date_t1"] != analysis["date_t1"] or
                row["date_t2"] != analysis["date_t2"]):
            raise ValueError(f"Secteur ou dates incompatibles : {site_id}")
        if (row["changement_visible"] not in {"oui", "non", "incertain"} or
                not row["indice_visuel"].strip() or not row["relecteur"].strip()):
            raise ValueError(f"Avis, indice et relecteur obligatoires : {site_id}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, output)
    run()
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    print(import_review(args.csv))


if __name__ == "__main__":
    main()
