"""
ماژول خرد کردن متن (Chunking) برای پایپ‌لاین RAG.
"""

from typing import List, Dict, Any
from pathlib import Path
from config import CHUNK_SIZE, CHUNK_OVERLAP


def create_chunks_from_pages(
    pages_data: list[dict[str, Any]],
    source_name: str,
    paper_title: str = "Unknown"  # <-- پارامتر جدید
) -> list[dict[str, Any]]:
    all_chunks = []
    chunk_counter = 0
    clean_source = Path(source_name).stem.replace(" ", "_")

    for page in pages_data:
        start = 0
        text = page.get("text", "")
        page_number = page.get("page_number", 1)

        while start < len(text):
            end = start + CHUNK_SIZE
            chunk_text = text[start:end]

            chunk_id = f"{clean_source}_p{page_number}_c{chunk_counter}"
            all_chunks.append({
                "chunk_id": chunk_id,
                "text": chunk_text,
                "page_number": page_number,
                "source": source_name,
                "paper_title": paper_title,  # <-- ذخیره عنوان در چانک
            })
            chunk_counter += 1
            start += CHUNK_SIZE - CHUNK_OVERLAP

    return all_chunks