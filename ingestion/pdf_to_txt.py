from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader


def extract_text_from_pdf(pdf_path: str | Path) -> str:
    """
    Extract text from a PDF using pypdf.

    Returns a single string containing all page text.
    """
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    page_texts: list[str] = []

    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        text = text.strip()
        if text:
            page_texts.append(text)

    return "\n\n".join(page_texts).strip()


def pdf_to_txt_file(pdf_path: str | Path, output_txt_path: str | Path | None = None) -> Path:
    """
    Extract text from one PDF and save it as a .txt file.

    If output_txt_path is not provided, saves alongside the PDF with the same stem.
    """
    pdf_path = Path(pdf_path)

    if output_txt_path is None:
        output_txt_path = pdf_path.with_suffix(".txt")
    else:
        output_txt_path = Path(output_txt_path)

    text = extract_text_from_pdf(pdf_path)
    output_txt_path.write_text(text, encoding="utf-8")

    return output_txt_path


def convert_pdf_folder_to_txt(
    input_dir: str | Path,
    output_dir: str | Path | None = None,
) -> list[Path]:
    """
    Convert all PDFs in a folder to .txt files.

    If output_dir is not provided, .txt files are written into the same folder.
    """
    input_dir = Path(input_dir)

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    if output_dir is None:
        output_dir = input_dir
    else:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    written_files: list[Path] = []

    for pdf_path in sorted(input_dir.glob("*.pdf")):
        output_txt_path = output_dir / f"{pdf_path.stem}.txt"
        pdf_to_txt_file(pdf_path, output_txt_path)
        written_files.append(output_txt_path)

    return written_files


if __name__ == "__main__":
    # Example manual test:
    # python -m ingestion.pdf_to_txt
    input_folder = Path("data/raw_knowledge")
    output_folder = Path("data/raw_knowledge_txt")

    output_folder.mkdir(parents=True, exist_ok=True)
    written = convert_pdf_folder_to_txt(input_folder, output_folder)

    print(f"Converted {len(written)} PDF files:")
    for path in written:
        print(f" - {path}")