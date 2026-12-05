from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from config import PROCESSED_DIR
from llm_service import get_gemini_response

logger = logging.getLogger(__name__)
_ERROR = "متأسفانه در خلاصه‌سازی سند خطایی رخ داد."


def _load_document() -> dict[str, Any]:
    """Load the most recently processed JSON document generated from PDF."""
    if not PROCESSED_DIR.is_dir():
        raise FileNotFoundError(f"پوشه داده‌های پردازش‌شده یافت نشد: {PROCESSED_DIR}")

    files = sorted(PROCESSED_DIR.glob("*.json"), key=lambda path: (path.stat().st_mtime, path.name))
    if not files:
        raise FileNotFoundError(f"هیچ فایل JSON پردازش‌شده‌ای در {PROCESSED_DIR} وجود ندارد.")

    target_file = files[-1]
    with target_file.open("r", encoding="utf-8") as source:
        document = json.load(source)

    if not isinstance(document, dict) or "full_text" not in document:
        raise ValueError(f"فایل {target_file.name} فاقد کلید full_text معتبر است.")

    full_text = document["full_text"].strip()
    if not full_text:
        raise ValueError(f"متن سند در {target_file.name} خالی است.")

    return document


def _fallback_summary(text: str, limit: int = 1500) -> str:
    """Return a readable local excerpt if Gemini is unavailable."""
    excerpt = " ".join(text.split())[:limit].strip()
    if len(" ".join(text.split())) > limit:
        excerpt = excerpt.rsplit(" ", 1)[0].rstrip(".,;:") + "…"
    return (
        "سرویس هوش مصنوعی در دسترس نبود. بخش آغازین سند جهت مطالعه:\n\n"
        + excerpt
    )


def summarize_document() -> str:
    """Summarize the full processed document without depending on a query."""
    try:
        document = _load_document()
        file_name = document.get("metadata", {}).get("file_name", "سند")

        prompt = (
            "You are an expert academic research assistant.\n"
            "Provide a comprehensive, high-level summary of the entire research paper provided below in Persian.\n"
            "Structure your summary with clear sections:\n"
            "1. هدف اصلی و مسئله پژوهش (Main Problem & Objective)\n"
            "2. نوآوری‌ها و متدولوژی پیشنهادی (Key Innovations & Proposed Method)\n"
            "3. یافته‌ها، نتایج و دستاوردهای کلیدی (Main Findings & Experimental Results)\n"
            "4. نتیجه‌گیری کلی (Overall Conclusion)\n\n"
            "Keep the tone objective, technical, and academic. Do not hallucinate facts outside this text.\n\n"
            f"Document Title/File: {file_name}\n"
            f"Full Text:\n{document['full_text']}"
        )
    except Exception as e:
        logger.exception("خطا در بارگذاری فایل جهت خلاصه‌سازی: %s", e)
        return _ERROR

    try:
        response = get_gemini_response(prompt)
        if isinstance(response, str) and response.strip():
            return response.strip()
    except Exception as e:
        logger.warning("ارتباط با سرویس هوش مصنوعی برقرار نشد، استفاده از فال‌بک: %s", e)

    return _fallback_summary(document["full_text"])

