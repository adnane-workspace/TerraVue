"""Run the preselected six-site bitemporal pilot without replacing human reviews."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import date
from pathlib import Path

from scripts.bitemporal import analyze_pair
from scripts.prepare_bitemporal import MANIFEST, prepare


COHORT = Path("data/bitemporal_cohort.csv")
PAIR_ROOT = Path("data/external/bitemporal")
RESULT_ROOT = Path("results/bitemporal")
SUMMARY = RESULT_ROOT / "cohort_summary.csv"
FIELDS = ("site_id", "sector", "status", "date_t1", "date_t2", "scene_t1",
          "scene_t2", "classe_t1", "score_t1", "a_verifier_t1", "classe_t2",
          "score_t2", "a_verifier_t2", "transition_candidate",
          "human_review_required", "human_review_completed", "error")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _cohort() -> list[dict[str, str]]:
    cohort = _read_csv(COHORT)
    manifest = {row["id"]: row for row in _read_csv(MANIFEST)}
    if len(cohort) != 6 or len({row["site_id"] for row in cohort}) != 6:
        raise ValueError("Le pilote doit comprendre six sites distincts fixés à l'avance.")
    for row in cohort:
        site = manifest.get(row["site_id"])
        if site is None or site["sector"] != row["sector"]:
            raise ValueError(f"Site ou secteur invalide : {row['site_id']}")
        if row["site_id"] != min(item["id"] for item in manifest.values()
                                 if item["sector"] == row["sector"]):
            raise ValueError(f"Ce n'est pas le premier identifiant du secteur : {row['site_id']}")
        anniversary = date.fromisoformat(site["date"][:10]).replace(year=2025)
        before = (anniversary - date.fromisoformat(row["t2_start"])).days
        after = (date.fromisoformat(row["t2_end"]) - anniversary).days
        if not (0 <= before <= 30 and 0 <= after <= 30):
            raise ValueError(f"Fenêtre saisonnière trop large : {row['site_id']}")
    return cohort


def _review_completed(path: Path) -> bool:
    if path.is_file():
        rows = _read_csv(path)
        if (len(rows) == 1 and bool(rows[0]["changement_visuel"].strip())
                and bool(rows[0]["relecteur"].strip())
                and bool(rows[0]["observations"].strip())):
            return True
    aggregate = RESULT_ROOT / "visual_review.csv"
    if aggregate.is_file():
        rows = [row for row in _read_csv(aggregate) if row["site_id"] == path.parent.name]
        return (len(rows) == 1 and rows[0]["changement_visible"] in {"oui", "non", "incertain"}
                and bool(rows[0]["indice_visuel"].strip())
                and bool(rows[0]["relecteur"].strip()))
    return False


def _run_site(row: dict[str, str], device: str | None) -> dict[str, object]:
    site_id = row["site_id"]
    pair_dir, result_dir = PAIR_ROOT / site_id, RESULT_ROOT / site_id
    source_path = pair_dir / "sources.json"
    if not source_path.is_file():
        prepare(site_id, row["t2_start"], row["t2_end"], pair_dir)
    source = json.loads(source_path.read_text(encoding="utf-8"))
    t1_date, t2_date = source["t1"]["date"][:10], source["t2"]["date"][:10]
    if not (row["t2_start"] <= t2_date <= row["t2_end"]):
        raise ValueError("La scène T2 est hors de la fenêtre fixée.")
    analysis_path = result_dir / "analysis.json"
    if not analysis_path.is_file():
        analyze_pair(pair_dir / "t1_rgb.tif", pair_dir / "t1_scl.tif", t1_date,
                     pair_dir / "t2_rgb.tif", pair_dir / "t2_scl.tif", t2_date,
                     result_dir, device=device)
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    if (analysis["date_t1"] != t1_date or analysis["date_t2"] != t2_date or
            analysis["scene_t1"] != source["t1"]["scene"] or
            analysis["scene_t2"] != source["t2"]["scene"]):
        raise ValueError("Analyse existante incompatible avec les scènes préparées.")
    return {
        "site_id": site_id, "sector": row["sector"], "status": "analyzed",
        "date_t1": t1_date, "date_t2": t2_date,
        "scene_t1": analysis["scene_t1"], "scene_t2": analysis["scene_t2"],
        "classe_t1": analysis["t1"]["classe"], "score_t1": analysis["t1"]["confiance"],
        "a_verifier_t1": analysis["t1"]["a_verifier"],
        "classe_t2": analysis["t2"]["classe"], "score_t2": analysis["t2"]["confiance"],
        "a_verifier_t2": analysis["t2"]["a_verifier"],
        "transition_candidate": analysis["class_transition_candidate"],
        "human_review_required": analysis["human_review_required"],
        "human_review_completed": _review_completed(result_dir / "review.csv"),
        "error": "",
    }


def run(device: str | None = None) -> Path:
    rows = _cohort()
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    summary: list[dict[str, object]] = []
    for row in rows:
        try:
            result = _run_site(row, device)
            print(f"{row['site_id']}: analysed ({result['classe_t1']} -> {result['classe_t2']})",
                  flush=True)
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            result = {"site_id": row["site_id"], "sector": row["sector"],
                      "status": "error", "error": str(exc)}
            print(f"{row['site_id']}: erreur : {exc}", flush=True)
        summary.append(result)
        temporary = SUMMARY.with_suffix(".csv.tmp")
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(summary)
        temporary.replace(SUMMARY)
    return SUMMARY


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    print(run(args.device))


if __name__ == "__main__":
    main()
