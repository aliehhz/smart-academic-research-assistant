from config import RAW_DIR
from pathlib import Path
import json
from typing import Any
from pdf_reader import extract_pages_from_pdf, extract_title_from_first_page
from chunker import create_chunks_from_pages
from vector_store import add_chunks_to_vector_store

INDEX_METADATA_FILE = Path("indexed_papers.json")

def save_indexed_papers_registry(registry_data: list[dict]):
    with open(INDEX_METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(registry_data, f, ensure_ascii=False, indent=2)

def load_indexed_papers_registry() -> list[dict]:
    if INDEX_METADATA_FILE.exists():
        with open(INDEX_METADATA_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

def index_pdf(pdf_path: Path) -> dict[str, Any]:
    """Index one PDF unless its filename is already recorded in the registry.

    The read, title, chunk, and store steps are the same functions ``main``
    used. A filename already present in ``indexed_papers.json`` is skipped, so
    its chunks are not embedded again. New chunk ids are still stored with
    ``add_chunks_to_vector_store``, which upserts by ``chunk_id``.
    """
    pdf_path = Path(pdf_path)
    registry = load_indexed_papers_registry()
    if not isinstance(registry, list):
        raise ValueError("فایل indexed_papers.json باید شامل یک لیست باشد.")

    for paper in registry:
        if isinstance(paper, dict) and paper.get("filename") == pdf_path.name:
            print(f"⏭️ فایل قبلاً ایندکس شده و رد شد: {pdf_path.name}")
            return {
                "status": "skipped",
                "filename": pdf_path.name,
                "title": paper.get("title"),
                "total_pages": paper.get("total_pages"),
                "chunk_count": 0,
            }

    if not pdf_path.is_file():
        raise FileNotFoundError(f"فایلی در مسیر '{pdf_path}' پیدا نشد!")

    print(f"\n⏳ در حال خواندن فایل PDF: {pdf_path.name}")
    pages_data = extract_pages_from_pdf(str(pdf_path))
    print(f"✅ تعداد صفحات: {len(pages_data)}")

    paper_title = extract_title_from_first_page(
        pages_data[0]["text"] if pages_data else "",
        pdf_path.name,
    )
    print(f"📌 عنوان شناسایی‌شده: {paper_title}")

    print("⏳ در حال تبدیل صفحات به چانک‌های معنایی...")
    chunks = create_chunks_from_pages(
        pages_data=pages_data,
        source_name=pdf_path.name,
        paper_title=paper_title,
    )
    print(f"✅ تعداد چانک‌های این فایل: {len(chunks)}")

    if chunks:
        print("\n⏳ در حال ذخیره‌سازی چانک‌ها در ChromaDB...")
        add_chunks_to_vector_store(chunks)
        print("✅ ذخیره‌سازی با موفقیت انجام شد.")

    entry = {
        "filename": pdf_path.name,
        "title": paper_title,
        "total_pages": len(pages_data),
    }
    registry.append(entry)
    save_indexed_papers_registry(registry)
    return {
        "status": "indexed",
        "filename": entry["filename"],
        "title": entry["title"],
        "total_pages": entry["total_pages"],
        "chunk_count": len(chunks),
    }


def main():
    pdf_files = sorted(RAW_DIR.glob("*.pdf"))

    if not pdf_files:
        print(f"❌ هیچ فایل PDF در این پوشه پیدا نشد: {RAW_DIR}")
        return

    new_chunks = 0
    newly_indexed = 0
    for pdf_path in pdf_files:
        result = index_pdf(pdf_path)
        if result["status"] == "indexed":
            newly_indexed += 1
            new_chunks += int(result["chunk_count"])

    registry = load_indexed_papers_registry()
    print(f"\n✅ تعداد چانک‌های تازه‌افزوده‌شده: {new_chunks}")
    print(
        f"✅ فهرست {len(registry)} مقاله در indexed_papers.json موجود است "
        f"({newly_indexed} مورد در این اجرا اضافه شد)."
    )


if __name__ == "__main__":
    main()
