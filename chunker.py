"""
ماژول خرد کردن متن (Chunking) برای پایپ‌لاین RAG.
"""

from typing import List, Dict, Any
from pathlib import Path
from config import CHUNK_SIZE, CHUNK_OVERLAP


def create_chunks_from_pages(
    pages_data: List[Dict[str, Any]], 
    source_name: str = "document.pdf"
) -> List[Dict[str, Any]]:
    """
    دریافت لیست صفحات استخراج‌شده و تبدیل آن‌ها به چانک‌های کوچک‌تر همراه با نام سند و شماره صفحه.
    """
    all_chunks = []
    chunk_counter = 0
    # پاک‌سازی نام فایل برای استفاده در ID (حذف پسوند و فاصله‌ها)
    clean_source = Path(source_name).stem.replace(" ", "_")

    for page in pages_data:
        page_number = page.get("page_number", 0)
        text = page.get("text", "").strip()

        if not text:
            continue

        start = 0
        text_length = len(text)

        while start < text_length:
            end = start + CHUNK_SIZE
            chunk_text = text[start:end]

            chunk_counter += 1
            # ایجاد یک ID کاملاً یکتا بر اساس نام فایل، شماره صفحه و ایندکس چانک
            chunk_id = f"{clean_source}_p{page_number}_c{chunk_counter}"

            all_chunks.append({
                "chunk_id": chunk_id,
                "source": Path(source_name).name,  # نام تمیز فایل مانند sample.pdf
                "page_number": page_number,
                "text": chunk_text
            })

            start += (CHUNK_SIZE - CHUNK_OVERLAP)

    return all_chunks
