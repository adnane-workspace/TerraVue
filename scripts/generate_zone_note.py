"""Generate an F15 provisional PDF from a verified contiguous zone JSON."""

import argparse
from pathlib import Path

from src.reports.zone_note import build_zone_note


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zone_json", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(build_zone_note(args.zone_json, args.out))


if __name__ == "__main__":
    main()
