from config import RAW_DIR
from pdf_reader import extract_pages_from_pdf
from chunker import create_chunks_from_pages
from vector_store import add_chunks_to_vector_store


def main():
    pdf_files = sorted(RAW_DIR.glob("*.pdf"))

    if not pdf_files:
        print(f"❌ هیچ فایل PDF در این پوشه پیدا نشد: {RAW_DIR}")
        return

    all_chunks = []

    for pdf_path in pdf_files:
        print(f"\n⏳ در حال خواندن فایل PDF: {pdf_path.name}")
        pages_data = extract_pages_from_pdf(str(pdf_path))
        print(f"✅ تعداد صفحات: {len(pages_data)}")

        print("⏳ در حال تبدیل صفحات به چانک‌های معنایی...")
        chunks = create_chunks_from_pages(
            pages_data,
            source_name=pdf_path.name
        )
        print(f"✅ تعداد چانک‌های این فایل: {len(chunks)}")

        all_chunks.extend(chunks)

    print(f"\n✅ تعداد کل چانک‌های استخراج‌شده: {len(all_chunks)}")

    if all_chunks:
        print("\n⏳ در حال ذخیره‌سازی چانک‌ها در ChromaDB...")
        add_chunks_to_vector_store(all_chunks)
        print("✅ ذخیره‌سازی با موفقیت انجام شد.")


if __name__ == "__main__":
    main()
