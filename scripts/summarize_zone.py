"""Summarize local, adjacent bitemporal analyses as a cautious zone candidate."""

import argparse
import json
from pathlib import Path

from src.geospatial.zones import summarize_zone


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zone-id", required=True)
    parser.add_argument("--analysis", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"Résultat déjà présent : {args.out}")
    result = summarize_zone(args.analysis, args.zone_id)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
