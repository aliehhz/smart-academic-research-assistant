from config import RAW_DIR
from pathlib import Path
import json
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

def main():
    pdf_files = sorted(RAW_DIR.glob("*.pdf"))

    if not pdf_files:
        print(f"❌ هیچ فایل PDF در این پوشه پیدا نشد: {RAW_DIR}")
        return

    all_chunks = []
    papers_registry = [] # تعریف لیست مقالات در داخل تابع main

    for pdf_path in pdf_files:
        print(f"\n⏳ در حال خواندن فایل PDF: {pdf_path.name}")
        pages_data = extract_pages_from_pdf(str(pdf_path))
        print(f"✅ تعداد صفحات: {len(pages_data)}")

        paper_title = extract_title_from_first_page(
            pages_data[0]["text"] if pages_data else "",
            pdf_path.name
        )
        print(f"📌 عنوان شناسایی‌شده: {paper_title}")
       
        print("⏳ در حال تبدیل صفحات به چانک‌های معنایی...")

        papers_registry.append({
            "filename": pdf_path.name,
            "title": paper_title,
            "total_pages": len(pages_data)
        })

        chunks = create_chunks_from_pages(
            pages_data=pages_data,
            source_name=pdf_path.name,
            paper_title=paper_title
        )
        print(f"✅ تعداد چانک‌های این فایل: {len(chunks)}")

        all_chunks.extend(chunks)

    print(f"\n✅ تعداد کل چانک‌های استخراج‌شده: {len(all_chunks)}")

    if all_chunks:
        print("\n⏳ در حال ذخیره‌سازی چانک‌ها در ChromaDB...")
        add_chunks_to_vector_store(all_chunks)
        print("✅ ذخیره‌سازی با موفقیت انجام شد.")

    # 📌 این دو خط آمدند داخل تابع main و هم‌سطح بقیه دستورات
    save_indexed_papers_registry(papers_registry)
    print(f"\n✅ فهرست {len(papers_registry)} مقاله در indexed_papers.json ذخیره شد.")


if __name__ == "__main__":
    main()
