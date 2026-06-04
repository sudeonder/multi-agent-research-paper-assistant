"""PDF ingestion: extract text, figures, and metadata for downstream agents."""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

import fitz
from pydantic import BaseModel, Field

# Common section headings in research papers (case-insensitive line match).
_SECTION_HEADING_RE = re.compile(
    r"^(\d+\.?\s+)?("
    r"Abstract|Introduction|Background|Related Work|"
    r"Method(?:s|ology)?|Approach|Model|Architecture|"
    r"Experiment(?:s)?|Evaluation|Results|Discussion|"
    r"Conclusion(?:s)?|Future Work|Acknowledgments?|References|Appendix"
    r")\s*$",
    re.IGNORECASE | re.MULTILINE,
)


class Figure(BaseModel):
    """One extracted figure image saved to disk."""

    path: str
    page: int  # 1-based page number
    width: int
    height: int
    xref: int = 0


class PaperDoc(BaseModel):
    """Structured representation of an ingested research paper."""

    source_path: str
    title: str
    n_pages: int
    full_text: str
    pages: list[str] = Field(default_factory=list)
    sections: dict[str, str] = Field(default_factory=dict)
    figures: list[Figure] = Field(default_factory=list)
    metadata: dict[str, str] = Field(default_factory=dict)


def ingest_pdf(
    pdf_path: str | Path,
    out_dir: str | Path = "outputs",
    *,
    min_fig_px: int = 128,
    min_fig_bytes: int = 8_000,
    max_figures: int = 12,
) -> PaperDoc:
    """Ingest a PDF and return text, figures, and metadata.

    Args:
        pdf_path: Path to the input PDF.
        out_dir: Base directory for extracted assets (figures under
            ``<out_dir>/<stem>/figures/``).
        min_fig_px: Minimum width and height for saved figure images.
        min_fig_bytes: Minimum PNG size in bytes (filters tiny icons).
        max_figures: Cap on number of figures saved.
    """
    pdf_path = Path(pdf_path).resolve()
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    stem = pdf_path.stem
    fig_dir = Path(out_dir).resolve() / stem / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(pdf_path)
    try:
        raw_pages = [_page_text(page) for page in doc]
        pages = _strip_repeated_margin_lines(raw_pages)
        full_text = _join_pages(pages)
        sections = _detect_sections(full_text)
        figures = _extract_figures(
            doc,
            fig_dir,
            min_fig_px=min_fig_px,
            min_fig_bytes=min_fig_bytes,
            max_figures=max_figures,
        )
        meta = dict(doc.metadata) if doc.metadata else {}
        title = (meta.get("title") or "").strip() or stem.replace("-", " ")
    finally:
        doc.close()

    return PaperDoc(
        source_path=str(pdf_path),
        title=title,
        n_pages=len(pages),
        full_text=full_text,
        pages=pages,
        sections=sections,
        figures=figures,
        metadata={k: str(v) for k, v in meta.items() if v},
    )


def _page_text(page: fitz.Page) -> str:
    return page.get_text("text").strip()


def _join_pages(pages: list[str]) -> str:
    parts: list[str] = []
    for i, text in enumerate(pages, start=1):
        if text:
            parts.append(f"[Page {i}]\n{text}")
    return "\n\n".join(parts)


def _strip_repeated_margin_lines(pages: list[str], threshold: float = 0.5) -> list[str]:
    """Remove lines repeated on many pages (headers/footers/page numbers)."""
    if len(pages) < 3:
        return pages

    line_counts: dict[str, int] = {}
    page_lines: list[list[str]] = []
    for text in pages:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        page_lines.append(lines)
        for ln in lines[:2] + lines[-2:]:
            line_counts[ln] = line_counts.get(ln, 0) + 1

    min_count = max(2, int(len(pages) * threshold))
    drop = {ln for ln, c in line_counts.items() if c >= min_count and len(ln) < 120}

    cleaned: list[str] = []
    for lines in page_lines:
        kept = [ln for ln in lines if ln not in drop]
        cleaned.append("\n".join(kept).strip())
    return cleaned


def _detect_sections(full_text: str) -> dict[str, str]:
    """Split full text into named sections using heading regex."""
    matches = list(_SECTION_HEADING_RE.finditer(full_text))
    if not matches:
        return {}

    sections: dict[str, str] = {}
    for i, m in enumerate(matches):
        name = m.group(2).strip()
        # Normalize key: title-case first word cluster
        key = name.title() if name.isupper() else name
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(full_text)
        body = full_text[start:end].strip()
        if body:
            # Keep longest chunk if duplicate headings appear
            if key not in sections or len(body) > len(sections[key]):
                sections[key] = body
    return sections


def _extract_figures(
    doc: fitz.Document,
    fig_dir: Path,
    *,
    min_fig_px: int,
    min_fig_bytes: int,
    max_figures: int,
) -> list[Figure]:
    seen_hashes: set[str] = set()
    figures: list[Figure] = []
    fig_idx = 0

    for page_num, page in enumerate(doc, start=1):
        if len(figures) >= max_figures:
            break
        for img_info in page.get_images(full=True):
            if len(figures) >= max_figures:
                break
            xref = img_info[0]
            try:
                pix = fitz.Pixmap(doc, xref)
            except Exception:
                continue

            try:
                if pix.width < min_fig_px or pix.height < min_fig_px:
                    continue
                if pix.n - pix.alpha > 3:
                    pix = fitz.Pixmap(fitz.csRGB, pix)
                width, height = pix.width, pix.height
                png_bytes = pix.tobytes("png")
            finally:
                pix = None  # release pixmap memory

            if len(png_bytes) < min_fig_bytes:
                continue

            digest = hashlib.sha256(png_bytes).hexdigest()
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)

            fig_idx += 1
            out_path = fig_dir / f"fig{fig_idx:03d}_p{page_num:02d}.png"
            out_path.write_bytes(png_bytes)

            figures.append(
                Figure(
                    path=str(out_path),
                    page=page_num,
                    width=width,
                    height=height,
                    xref=xref,
                )
            )

    return figures


def _print_summary(doc: PaperDoc) -> None:
    print(f"Source     : {doc.source_path}")
    print(f"Title      : {doc.title}")
    print(f"Pages      : {doc.n_pages}")
    print(f"Text chars : {len(doc.full_text):,}")
    print(f"Sections   : {', '.join(doc.sections) or '(none detected)'}")
    print(f"Figures    : {len(doc.figures)}")
    for fig in doc.figures:
        print(f"  - {fig.path} ({fig.width}x{fig.height}, page {fig.page})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest a research paper PDF.")
    parser.add_argument("pdf", type=Path, help="Path to the PDF file")
    parser.add_argument(
        "-o",
        "--out-dir",
        type=Path,
        default=Path("outputs"),
        help="Base output directory (default: outputs)",
    )
    parser.add_argument("--min-fig-px", type=int, default=128)
    parser.add_argument("--max-figures", type=int, default=12)
    args = parser.parse_args(argv)

    doc = ingest_pdf(
        args.pdf,
        args.out_dir,
        min_fig_px=args.min_fig_px,
        max_figures=args.max_figures,
    )
    _print_summary(doc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
