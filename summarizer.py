from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from config import PROCESSED_DIR
from llm_service import get_gemini_response
from document_resolver import resolve_paper_from_query
from ingest import load_indexed_papers_registry

logger = logging.getLogger(__name__)
_ERROR = "متأسفانه در خلاصه‌سازی سند خطایی رخ داد."


def _load_single_document(target_filename: str) -> tuple[dict[str, Any], str]:
    """لود کردن یک فایل پردازش‌شده مشخص"""
    files = list(PROCESSED_DIR.glob("*.json"))
    stem = Path(target_filename).stem

    for f in files:
        if f.stem == stem or f.name == target_filename:
            with f.open("r", encoding="utf-8") as source:
                return json.load(source), f.name

    raise FileNotFoundError(f"فایل پردازش‌شده متناظر با {target_filename} یافت نشد.")


def _summarize_text_with_gemini(title: str, full_text: str, is_batch: bool = False) -> str:
    """ارسال متن به جمینای برای تولید خلاصه استاندارد"""
    # در حالت خلاصه چند مقاله همزمان، طول متن و پرامپت را جمع‌وجورتر نگه می‌داریم
    text_slice = full_text[:8000] if is_batch else full_text[:16000]

    prompt = f"""شما یک دستیار پژوهشی دانشگاهی هستید.
لطفاً یک خلاصه دقیق، ساختاریافته و آکادمیک به زبان فارسی از مقاله زیر ارائه دهید:

عنوان مقاله: {title}

متن مقاله:
{text_slice}

ساختار پاسخ:
- هدف و مسئله اصلی پژوهش
- متدولوژی و نوآوری پیشنهادی
- دستاوردها و نتایج کلیدی
"""
    response = get_gemini_response(prompt)
    if isinstance(response, str) and response.strip():
        return response.strip()
    return "خطا در دریافت خلاصه از سرویس مدل زبانی."


def summarize_document(query: str = "") -> str:
    """
    خلاصه‌سازی سند:
    - اگر مقاله مشخصی در پرسش ذکر شده باشد -> خلاصه تفصیلی همان مقاله.
    - اگر هیچ مقاله‌ای مشخص نشده باشد -> خلاصه تفکیک‌شده تک‌تک مقالات به ترتیب ایندکس.
    """
    if not PROCESSED_DIR.is_dir():
        return f"پوشه داده‌های پردازش‌شده یافت نشد: {PROCESSED_DIR}"

    registry = load_indexed_papers_registry()
    papers = registry if isinstance(registry, list) else (registry.get("papers", []) if registry else [])

    # ۱. بررسی اینکه آیا کاربر مقاله خاصی را خواسته است؟
    target_paper = resolve_paper_from_query(query) if query else None

    # حالت اول: کاربر مقاله خاصی را مشخص کرده است
    if target_paper:
        filename = target_paper.get("filename", "")
        title = target_paper.get("title", filename)
        try:
            doc_data, _ = _load_single_document(filename)
            full_text = doc_data.get("full_text", "")
            print(f"DEBUG: filename={filename} | payload length={len(full_text)}")
            summary = _summarize_text_with_gemini(title, doc_data.get("full_text", ""))
 
            return f"### خلاصه مقاله: {title}\n(فایل: `{filename}`)\n\n{summary}"
        except Exception as e:
            logger.exception("خطا در خلاصه‌سازی تک‌مقاله: %s", e)
            return f"خطا در خلاصه‌سازی مقاله {title}: {e}"

    # حالت دوم: تارگت مشخص نیست -> ارائه خلاصه تمامی مقالات موجود با تفکیک ایندکس و عنوان
    if not papers:
        # اگر رجیستری خالی بود، بر اساس فایل‌های موجود در PROCESSED_DIR عمل می‌کنیم
        json_files = sorted(PROCESSED_DIR.glob("*.json"))
        papers = [{"filename": f.name, "title": f.stem} for f in json_files]

    if not papers:
        return "هیچ مقاله‌ای در سیستم برای خلاصه‌سازی یافت نشد."

    all_summaries = []

    for idx, paper in enumerate(papers, 1):
        filename = paper.get("filename", "")
        title = paper.get("title", filename)

        try:
            doc_data, _ = _load_single_document(filename)
            paper_summary = _summarize_text_with_gemini(title, doc_data.get("full_text", ""), is_batch=True)

            section_text = (
                f"### [ایندکس {idx}] {title}\n"
                f"**نام فایل:** `{filename}`\n\n"
                f"{paper_summary}"
            )
            all_summaries.append(section_text)

        except Exception as err:
            logger.warning("خطا در پردازش خلاصه مقاله ایندکس %d (%s): %s", idx, filename, err)
            all_summaries.append(
                f"### [ایندکس {idx}] {title}\n"
                f"متأسفانه متن این مقاله برای خلاصه‌سازی بارگذاری نشد."
            )

    # اتصال خلاصه‌ها با دو خط فاصله واضح
    return "\n\n---\n\n".join(all_summaries)
