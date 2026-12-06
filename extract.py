"""Document analysis + extraction.

This is a cleaned-up port of the original notebook pipeline:

  Stage 1  PyMuPDF   -> per-page text + embedded images
  Stage 2  RapidOCR  -> OCR fallback for pages without selectable text
  Stage 3  pdfplumber -> tables converted to Markdown
  Stage 4  Groq vision -> description of every extracted image
  Stage 5  merge     -> one JSON + one Markdown file

Run it through `ingest.py`, or directly:

    python extract.py data/sample_pdfs/report.pdf
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pymupdf

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _clean_cell(value: Any) -> str:
    text = "" if value is None else str(value)
    return text.replace("\n", " ").replace("|", "\\|").strip()


def _table_to_markdown(table: list[list[Any]]) -> str | None:
    """Convert a pdfplumber table (list of rows) to a Markdown table."""
    if not table:
        return None

    header = table[0]
    if not header:
        return None

    cols = len(header)
    lines = [
        "| " + " | ".join(_clean_cell(c) for c in header) + " |",
        "|" + "|".join(["---"] * cols) + "|",
    ]
    for row in table[1:]:
        cells = list(row) + [""] * (cols - len(row))
        lines.append("| " + " | ".join(_clean_cell(c) for c in cells[:cols]) + " |")
    return "\n".join(lines)


def page_to_text(page: dict[str, Any]) -> str:
    """Merge text + tables + image descriptions for one page.

    This merged text is what gets chunked and embedded, so tables and image
    descriptions are searchable too.
    """
    parts: list[str] = []

    if page.get("text"):
        parts.append(page["text"])

    for table in page.get("tables", []):
        parts.append(table["markdown"])

    for desc in page.get("image_descriptions", []):
        parts.append(f"[Image: {desc['image']}]\n{desc['description']}")

    return "\n\n".join(parts).strip()


# ---------------------------------------------------------------------------
# Stage 1 — text + images with PyMuPDF
# ---------------------------------------------------------------------------


def _extract_text_and_images(
    pdf_path: Path,
    output_dir: Path,
    max_pages: int | None,
    min_text_chars: int,
    verbose: bool,
) -> list[dict[str, Any]]:
    doc = pymupdf.open(str(pdf_path))
    total = len(doc) if max_pages is None else min(len(doc), max_pages)
    image_dir = output_dir / "images" / pdf_path.stem
    image_dir.mkdir(parents=True, exist_ok=True)

    pages: list[dict[str, Any]] = []

    for page_index in range(total):
        page = doc[page_index]
        text = page.get_text("text") or ""

        page_data: dict[str, Any] = {
            "pdf_name": pdf_path.name,
            "page_number": page_index + 1,
            "text": text.strip(),
            "has_text": len(text.strip()) > min_text_chars,
            "images": [],
            "tables": [],
            "image_descriptions": [],
        }

        for img_index, img in enumerate(page.get_images(full=True)):
            try:
                xref = img[0]
                image = doc.extract_image(xref)
                image_bytes = image["image"]
                ext = image["ext"]
                filename = f"page_{page_index + 1}_img_{img_index}.{ext}"
                path = image_dir / filename
                path.write_bytes(image_bytes)

                page_data["images"].append(
                    {
                        "filename": filename,
                        "path": str(path),
                        "format": ext,
                    }
                )
            except Exception as exc:  # noqa: BLE001 - pragma: no cover - corrupt images
                if verbose:
                    print(f"  Could not extract image {img_index} on page {page_index + 1}: {exc}")

        pages.append(page_data)

        if verbose and (page_index + 1) % 20 == 0:
            print(f"  text/images: {page_index + 1}/{total} pages")

    doc.close()
    return pages


# ---------------------------------------------------------------------------
# Stage 2 — OCR fallback
# ---------------------------------------------------------------------------


def _run_ocr(
    pdf_path: Path,
    pages: list[dict[str, Any]],
    dpi: int,
    min_text_chars: int,
    verbose: bool,
) -> None:
    needing = [p for p in pages if not p["has_text"]]
    if not needing:
        if verbose:
            print("  OCR: every page already has selectable text")
        return

    from rapidocr_onnxruntime import RapidOCR

    if verbose:
        print(f"  OCR: {len(needing)} page(s) need OCR")

    engine = RapidOCR()
    doc = pymupdf.open(str(pdf_path))

    for page_data in needing:
        page = doc[page_data["page_number"] - 1]
        try:
            pix = page.get_pixmap(dpi=dpi)
            result, _ = engine(pix.tobytes("png"))
            if result:
                text = "\n".join(line[1] for line in result)
                page_data["text"] = text.strip()
                page_data["has_text"] = len(text.strip()) > min_text_chars
                page_data["ocr_applied"] = True
                if verbose:
                    print(f"    page {page_data['page_number']}: OCR {len(text)} chars")
            else:
                page_data["ocr_applied"] = False
                if verbose:
                    print(f"    page {page_data['page_number']}: no text detected")
        except Exception as exc:  # noqa: BLE001 - pragma: no cover - OCR engine issues
            page_data["ocr_applied"] = False
            if verbose:
                print(f"    page {page_data['page_number']}: OCR failed - {exc}")

    doc.close()


# ---------------------------------------------------------------------------
# Stage 3 — tables with pdfplumber
# ---------------------------------------------------------------------------


def _extract_tables(
    pdf_path: Path,
    pages: list[dict[str, Any]],
    verbose: bool,
) -> None:
    import pdfplumber

    limit = len(pages)
    total_tables = 0

    with pdfplumber.open(str(pdf_path)) as pdf:
        for index, pdf_page in enumerate(pdf.pages[:limit]):
            try:
                tables = pdf_page.extract_tables()
            except Exception as exc:  # noqa: BLE001 - pragma: no cover - malformed page
                if verbose:
                    print(f"  table extraction failed on page {index + 1}: {exc}")
                continue

            if not tables:
                continue

            page_data = pages[index]
            for table_index, table in enumerate(tables):
                markdown = _table_to_markdown(table)
                if not markdown:
                    continue
                page_data["tables"].append(
                    {
                        "table_index": table_index,
                        "markdown": markdown,
                        "row_count": len(table),
                        "col_count": len(table[0]) if table else 0,
                    }
                )
                total_tables += 1

            if verbose:
                print(f"  page {index + 1}: {len(tables)} table(s)")

    if verbose:
        print(f"  tables: {total_tables} total")


# ---------------------------------------------------------------------------
# Stage 4 — vision descriptions
# ---------------------------------------------------------------------------


def _describe_images(
    pages: list[dict[str, Any]],
    model: str | None,
    max_images: int | None,
    verbose: bool,
) -> None:
    from llm import describe_image

    done = 0
    for page_data in pages:
        for image in page_data.get("images", []):
            if max_images is not None and done >= max_images:
                if verbose:
                    print(f"  vision: stopped at --max-images={max_images}")
                return

            path = Path(image["path"])
            try:
                description = describe_image(path.read_bytes(), image["format"], model=model)
                page_data["image_descriptions"].append(
                    {"image": image["filename"], "description": description}
                )
                done += 1
                if verbose:
                    print(f"  vision: page {page_data['page_number']} {image['filename']} done")
            except Exception as exc:  # noqa: BLE001 - pragma: no cover - API issues
                if verbose:
                    print(f"  vision: {image['filename']} failed - {exc}")


# ---------------------------------------------------------------------------
# Stage 5 — save results
# ---------------------------------------------------------------------------


def _save_outputs(pdf_path: Path, pages: list[dict[str, Any]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / f"{pdf_path.stem}.json"
    json_path.write_text(
        json.dumps(pages, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    lines: list[str] = [
        "# Extracted Content",
        "",
        f"**Source:** `{pdf_path}`",
        f"**Total pages:** {len(pages)}",
        "",
        "---",
        "",
    ]

    for page in pages:
        lines.append(f"## Page {page['page_number']}")
        lines.append("")

        if page.get("text"):
            lines.append("### Text")
            if page.get("ocr_applied"):
                lines.append("*[Extracted via OCR]*")
            lines.append(page["text"])
            lines.append("")

        if page.get("tables"):
            lines.append("### Tables")
            for table in page["tables"]:
                lines.append(
                    f"**Table {table['table_index'] + 1}** "
                    f"({table['row_count']} rows x {table['col_count']} cols)"
                )
                lines.append(table["markdown"])
                lines.append("")

        if page.get("images"):
            lines.append("### Images")
            for image in page["images"]:
                lines.append(f"- `{image['filename']}` ({image['format']})")
            if page.get("image_descriptions"):
                lines.append("")
                lines.append("**Image Descriptions:**")
                for desc in page["image_descriptions"]:
                    lines.append(f"- {desc['image']}: {desc['description']}")
            lines.append("")

        lines.append("---")
        lines.append("")

    (output_dir / f"{pdf_path.stem}.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def extract(
    pdf_path: str | Path,
    output_dir: str | Path | None = None,
    *,
    ocr: bool = True,
    tables: bool = True,
    vision: bool = True,
    max_pages: int | None = None,
    max_images: int | None = None,
    ocr_dpi: int = 200,
    min_text_chars: int = 50,
    vision_model: str | None = None,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Analyze and extract one PDF, returning a list of page dictionaries."""
    from config import settings

    pdf_path = Path(pdf_path).resolve()
    output_dir = Path(output_dir or settings.extracted_dir)

    if verbose:
        print(f"Extracting: {pdf_path.name}")
        print(f"Output:     {output_dir}")

    pages = _extract_text_and_images(pdf_path, output_dir, max_pages, min_text_chars, verbose)

    if verbose:
        needs_ocr = sum(1 for p in pages if not p["has_text"])
        images = sum(len(p["images"]) for p in pages)
        print(
            f"  analysis: {len(pages)} pages | "
            f"{len(pages) - needs_ocr} with text | "
            f"{needs_ocr} need OCR | {images} image(s)"
        )

    if ocr and settings.enable_ocr:
        _run_ocr(pdf_path, pages, ocr_dpi, min_text_chars, verbose)

    if tables and settings.enable_tables:
        _extract_tables(pdf_path, pages, verbose)

    if vision and settings.enable_vision:
        _describe_images(pages, vision_model or settings.vision_model_name, max_images, verbose)

    _save_outputs(pdf_path, pages, output_dir)

    if verbose:
        stats = summarize(pages)
        print("\nExtraction complete")
        print(f"  pages:  {stats['pages']}")
        print(f"  text:   {stats['pages_with_text']} page(s) with text")
        print(f"  OCR:    {stats['ocr_pages']} page(s)")
        print(f"  tables: {stats['tables']}")
        print(f"  images: {stats['images']} ({stats['image_descriptions']} described)")
        print(f"  JSON:   {output_dir / (pdf_path.stem + '.json')}")

    return pages


def summarize(pages: list[dict[str, Any]]) -> dict[str, int]:
    return {
        "pages": len(pages),
        "pages_with_text": sum(1 for p in pages if p.get("has_text")),
        "ocr_pages": sum(1 for p in pages if p.get("ocr_applied")),
        "tables": sum(len(p.get("tables", [])) for p in pages),
        "images": sum(len(p.get("images", [])) for p in pages),
        "image_descriptions": sum(len(p.get("image_descriptions", [])) for p in pages),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract text, tables, and images from a PDF.")
    parser.add_argument("pdf_path", help="Path to the PDF")
    parser.add_argument("--output-dir", default=None, help="Where to save JSON/Markdown/images")
    parser.add_argument("--max-pages", type=int, default=None, help="Only process the first N pages")
    parser.add_argument("--max-images", type=int, default=None, help="Describe at most N images")
    parser.add_argument("--no-ocr", action="store_true", help="Skip OCR")
    parser.add_argument("--no-tables", action="store_true", help="Skip table extraction")
    parser.add_argument("--no-vision", action="store_true", help="Skip image descriptions")
    args = parser.parse_args()

    extract(
        args.pdf_path,
        args.output_dir,
        ocr=not args.no_ocr,
        tables=not args.no_tables,
        vision=not args.no_vision,
        max_pages=args.max_pages,
        max_images=args.max_images,
    )
