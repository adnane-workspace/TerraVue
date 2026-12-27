"""Validate the TerraVue RAG document corpus and `data/inventory.csv`.

Checks:
    - Exact schema compliance of `data/inventory.csv`.
    - Local file presence and orphan file detection under `data/documents/`.
    - PDF structural validity and exact page counts via PyMuPDF.
    - Extractable text detection and identification of scanned PDFs requiring OCR.
    - SHA-256 integrity and duplicate detection across the corpus.
    - Missing or `unknown` metadata audit.

Usage:
    python scripts/validate_documents.py
    python scripts/validate_documents.py --json-out logs/validation_summary.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCUMENTS_ROOT = PROJECT_ROOT / "data" / "documents"
INVENTORY_PATH = PROJECT_ROOT / "data" / "inventory.csv"

EXPECTED_COLUMNS = [
    "id",
    "title",
    "organization",
    "publication_date",
    "source_url",
    "download_url",
    "license",
    "language",
    "theme",
    "filename",
    "file_path",
    "page_count",
    "sha256",
    "download_date",
    "status",
]


def compute_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def analyze_pdf(path: Path) -> Dict[str, Any]:
    """Validate PDF integrity and measure text extractability across pages."""
    with pymupdf.open(path) as doc:
        page_count = doc.page_count
        if page_count <= 0:
            raise ValueError("PDF has 0 pages.")

        # Inspect every page for smaller PDFs, or up to 50 evenly spaced pages for very large manuals
        if page_count <= 50:
            indices = list(range(page_count))
        else:
            step = max(1, page_count // 50)
            indices = list(range(0, page_count, step))[:50]

        non_empty_pages = 0
        total_chars = 0
        for idx in indices:
            text = (doc[idx].get_text("text") or "").strip()
            total_chars += len(text)
            if len(text) >= 20:
                non_empty_pages += 1

        avg_chars = total_chars / len(indices)
        text_coverage = non_empty_pages / len(indices)
        needs_ocr = avg_chars < 50.0 or text_coverage < 0.25

        return {
            "page_count": page_count,
            "sampled_pages": len(indices),
            "avg_chars_per_page": round(avg_chars, 1),
            "text_page_ratio": round(text_coverage, 3),
            "needs_ocr": needs_ocr,
            "file_size_bytes": path.stat().st_size,
        }


def validate_corpus(inventory_path: Path = INVENTORY_PATH) -> Dict[str, Any]:
    errors: List[str] = []
    warnings: List[str] = []

    if not inventory_path.is_file():
        raise FileNotFoundError(f"Inventory file not found: {inventory_path}")

    with inventory_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != EXPECTED_COLUMNS:
            errors.append(
                f"Inventory columns mismatch. Expected {EXPECTED_COLUMNS}, got {reader.fieldnames}"
            )
        rows = list(reader)

    if len(rows) < 20:
        errors.append(f"Expected at least 20 documents in inventory, found {len(rows)}.")

    seen_ids: Dict[str, int] = {}
    seen_hashes: Dict[str, str] = {}
    duplicates: List[Dict[str, str]] = []
    ocr_needed: List[Dict[str, Any]] = []
    unknown_metadata: List[Dict[str, Any]] = []
    per_document: List[Dict[str, Any]] = []
    referenced_paths: set[Path] = set()

    by_category: Counter[str] = Counter()
    by_language: Counter[str] = Counter()
    by_license: Counter[str] = Counter()
    by_status: Counter[str] = Counter()
    total_pages = 0
    total_bytes = 0

    for row in rows:
        doc_id = (row.get("id") or "").strip()
        if not doc_id:
            errors.append("Found inventory row with empty 'id'.")
            continue
        if doc_id in seen_ids:
            errors.append(f"Duplicate document id in inventory: {doc_id}")
        seen_ids[doc_id] = 1

        # Missing or unknown metadata check
        missing_cols = [c for c in EXPECTED_COLUMNS if not (row.get(c) or "").strip()]
        if missing_cols:
            errors.append(f"{doc_id}: missing required columns {missing_cols}")

        unknown_cols = [c for c in EXPECTED_COLUMNS if (row.get(c) or "").strip().lower() == "unknown"]
        if unknown_cols:
            unknown_metadata.append({"id": doc_id, "columns": unknown_cols})

        rel_path = (row.get("file_path") or "").strip()
        full_path = (PROJECT_ROOT / rel_path).resolve()
        referenced_paths.add(full_path)

        if not full_path.is_file():
            errors.append(f"{doc_id}: file missing on disk at {rel_path}")
            continue

        category = Path(rel_path).parent.name
        by_category[category] += 1
        by_language[(row.get("language") or "unknown").strip()] += 1
        by_license[(row.get("license") or "unknown").strip()] += 1
        by_status[(row.get("status") or "unknown").strip()] += 1

        actual_sha = compute_sha256(full_path)
        expected_sha = (row.get("sha256") or "").strip()
        if actual_sha != expected_sha:
            errors.append(f"{doc_id}: SHA-256 mismatch (inventory={expected_sha[:12]} vs disk={actual_sha[:12]})")

        if actual_sha in seen_hashes:
            duplicates.append({"id": doc_id, "duplicate_of": seen_hashes[actual_sha], "sha256": actual_sha})
            errors.append(f"{doc_id}: duplicate content of {seen_hashes[actual_sha]}")
        else:
            seen_hashes[actual_sha] = doc_id

        try:
            pdf_info = analyze_pdf(full_path)
        except Exception as exc:
            errors.append(f"{doc_id}: invalid PDF ({exc})")
            continue

        expected_pages = int(row.get("page_count") or 0)
        if pdf_info["page_count"] != expected_pages:
            errors.append(
                f"{doc_id}: page_count mismatch (inventory={expected_pages} vs PyMuPDF={pdf_info['page_count']})"
            )

        total_pages += pdf_info["page_count"]
        total_bytes += pdf_info["file_size_bytes"]

        if pdf_info["needs_ocr"]:
            ocr_needed.append(
                {
                    "id": doc_id,
                    "filename": row["filename"],
                    "avg_chars_per_page": pdf_info["avg_chars_per_page"],
                    "text_page_ratio": pdf_info["text_page_ratio"],
                }
            )
            if (row.get("status") or "").strip() != "needs_ocr":
                warnings.append(
                    f"{doc_id}: detected low extractable text (avg {pdf_info['avg_chars_per_page']} chars/page); consider marking needs_ocr"
                )

        per_document.append(
            {
                "id": doc_id,
                "category": category,
                "title": row["title"],
                "organization": row["organization"],
                "publication_date": row["publication_date"],
                "language": row["language"],
                "license": row["license"],
                "theme": row["theme"],
                "filename": row["filename"],
                "file_path": rel_path,
                "page_count": pdf_info["page_count"],
                "file_size_mb": round(pdf_info["file_size_bytes"] / (1024 * 1024), 2),
                "avg_chars_per_page": pdf_info["avg_chars_per_page"],
                "text_page_ratio": pdf_info["text_page_ratio"],
                "needs_ocr": pdf_info["needs_ocr"],
                "sha256": actual_sha,
                "status": row["status"],
            }
        )

    # Detect untracked orphan files under data/documents/
    orphan_files: List[str] = []
    if DOCUMENTS_ROOT.is_dir():
        for disk_file in sorted(DOCUMENTS_ROOT.rglob("*")):
            if disk_file.is_file() and disk_file.name != ".gitkeep":
                if disk_file.resolve() not in referenced_paths:
                    orphan_files.append(disk_file.relative_to(PROJECT_ROOT).as_posix())
    if orphan_files:
        warnings.append(f"Found {len(orphan_files)} file(s) in data/documents/ not listed in inventory.csv")

    # Source coverage check (minimum 5 per official family)
    for required_cat in ("copernicus", "hcp", "fao", "urbanisme"):
        if by_category[required_cat] < 5:
            errors.append(f"Category '{required_cat}' has {by_category[required_cat]} documents (< 5 required).")

    return {
        "valid": len(errors) == 0,
        "total_documents": len(rows),
        "validated_documents": len(per_document),
        "total_pages": total_pages,
        "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        "by_category": dict(by_category),
        "by_language": dict(by_language),
        "by_license": dict(by_license),
        "by_status": dict(by_status),
        "duplicates": duplicates,
        "ocr_needed": ocr_needed,
        "unknown_metadata": unknown_metadata,
        "orphan_files": orphan_files,
        "errors": errors,
        "warnings": warnings,
        "documents": per_document,
    }


def print_summary(summary: Dict[str, Any]) -> None:
    print("=" * 72)
    print("TerraVue — RAG Document Corpus Validation Report")
    print("=" * 72)
    print(f"Documents in inventory : {summary['total_documents']}")
    print(f"Valid PDFs verified    : {summary['validated_documents']}")
    print(f"Total pages            : {summary['total_pages']:,}")
    print(f"Total size             : {summary['total_size_mb']:.2f} MB")
    print(f"By category            : {summary['by_category']}")
    print(f"By language            : {summary['by_language']}")
    print(f"By status              : {summary['by_status']}")
    print(f"Duplicates             : {len(summary['duplicates'])}")
    print(f"PDFs needing OCR       : {len(summary['ocr_needed'])}")
    print(f"Rows with 'unknown'    : {len(summary['unknown_metadata'])}")
    print(f"Orphan files           : {len(summary['orphan_files'])}")

    if summary["ocr_needed"]:
        print("\n--- Documents Requiring OCR ---")
        for item in summary["ocr_needed"]:
            print(
                f"  - {item['id']} ({item['filename']}): "
                f"avg_chars={item['avg_chars_per_page']}, text_pages={item['text_page_ratio']*100:.1f}%"
            )

    if summary["warnings"]:
        print("\n--- Warnings ---")
        for w in summary["warnings"]:
            print(f"  [WARN] {w}")

    if summary["errors"]:
        print("\n--- Errors ---")
        for e in summary["errors"]:
            print(f"  [ERR]  {e}")
    else:
        print("\n[OK] All corpus validation checks PASSED.")
    print("=" * 72)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate the TerraVue RAG corpus and inventory.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to save JSON summary.")
    args = parser.parse_args()

    summary = validate_corpus()
    print_summary(summary)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved JSON report to: {args.json_out}")

    return 0 if summary["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
