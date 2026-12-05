"""
ماژول خرد کردن متن (Chunking) برای پایپ‌لاین RAG.
"""

from typing import List, Dict, Any
from pathlib import Path
from config import CHUNK_SIZE, CHUNK_OVERLAP


def create_chunks_from_pages(
    pages_data: list[dict[str, Any]],
    source_name: str,
) -> list[dict[str, Any]]:
    """
    دریافت لیست صفحات استخراج‌شده و تبدیل آن‌ها به چانک‌های کوچک‌تر همراه با نام سند و شماره صفحه.
    """
    all_chunks = []
    chunk_counter = 0
    clean_source = Path(source_name).stem.replace(" ", "_")

    for page in pages_data:
        page_number = page.get("page_number", 0)
        text = page.get("text", "").strip()

        if not text:
            continue

        text_length = len(text)
        start = 0  # <--- دقیقاً اینجا: برای هر صفحه جدید باید از ایندکس صفر شروع کنیم

        while start < text_length:
            end = start + CHUNK_SIZE
            chunk_text = text[start:end]

            chunk_counter += 1
            chunk_id = f"{clean_source}_p{page_number}_c{chunk_counter}"

            all_chunks.append({
                "chunk_id": chunk_id,
                "source": Path(source_name).name,
                "page_number": page_number,
                "text": chunk_text
            })

            start += (CHUNK_SIZE - CHUNK_OVERLAP)

    return all_chunks
