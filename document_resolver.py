from __future__ import annotations

import re
from typing import Any, Dict, Optional
from ingest import load_indexed_papers_registry

# نگاشت اعداد ترتیبی و متنی فارسی/انگلیسی به عدد صحیح (1-based)
ORDINAL_MAP = {
    "اول": 1,
    "اولین": 1,
    "نخست": 1,
    "نخستین": 1,
    "یک": 1,
    "دوم": 2,
    "دومین": 2,
    "دو": 2,
    "سوم": 3,
    "سومین": 3,
    "سه": 3,
    "چهارم": 4,
    "چهارمین": 4,
    "چهار": 4,
    "پنجم": 5,
    "پنجمین": 5,
    "پنج": 5,
    "ششم": 6,
    "ششمین": 6,
    "شش": 6,
    "هفتم": 7,
    "هفتمین": 7,
    "هفت": 7,
    "هشتم": 8,
    "هشتمین": 8,
    "هشت": 8,
    "نهم": 9,
    "نهمین": 9,
    "نه": 9,
    "دهم": 10,
    "دهمین": 10,
    "ده": 10,
    # ارقام انگلیسی
    "1": 1, "2": 2, "3": 3, "4": 4, "5": 5,
    "first": 1, "1st": 1,
    "second": 2, "2nd": 2,
    "third": 3, "3rd": 3,
    
}

# تبدیل اعداد فارسی/عربی به انگلیسی
PERSIAN_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")


def extract_paper_index(query: str) -> Optional[int]:
    """استخراج شماره مقاله از پرسش کاربر (1-based)"""
    q = query.translate(PERSIAN_DIGITS).lower()

    # ۱. الگوهایی مثل: مقاله اول، مقاله ۱، مقاله دوم، سند سوم، paper 1, paper first
    patterns = [
        r"(?:مقاله|سند|پی‌دی‌اف|فایل|paper|doc|document)\s*(?:شماره|number|\#)?\s*([آ-ی0-9a-zA-Z]+)",
        r"([آ-ی0-9a-zA-Z]+)\s*(?:مین)?\s*(?:مقاله|سند|paper)",
    ]

    for pat in patterns:
        matches = re.findall(pat, q)
        for m in matches:
            m_clean = m.strip()
            # آیا عدد ترتیبی حروفی است؟
            if m_clean in ORDINAL_MAP:
                return ORDINAL_MAP[m_clean]
            # آیا عدد رقمی است؟
            if m_clean.isdigit():
                return int(m_clean)

    # ۲. جستجوی مستقیم کلمات ترتیبی اگر کلمه «مقاله» چسبیده نبود ولی مشخصاً آمده
    for word, idx in ORDINAL_MAP.items():
        if re.search(rf"\b{word}\b", q):
            # بررسی اینکه آیا زمینه سوال اشاره به مقاله دارد یا خیر
            if any(term in q for term in ["خلاصه", "مقاله", "سند", "تحقیق", "paper"]):
                return idx

    return None


def resolve_paper_from_query(query: str) -> Optional[Dict[str, Any]]:
    """
    بررسی کوئری و یافتن مقاله متناظر از رجیستری:
    ۱. بر اساس ایندکس (مثلاً مقاله اول -> ایندکس ۱)
    ۲. بر اساس شباهت عنوان یا نام فایل
    """
    registry = load_indexed_papers_registry()
    if not registry:
        return None

    papers = registry if isinstance(registry, list) else registry.get("papers", [])
    if not papers:
        return None

    # گام الف: تلاش برای استخراج بر اساس ایندکس عددی/ترتیبی
    paper_idx = extract_paper_index(query)
    if paper_idx is not None:
        # چون ایندکس‌ها از ۱ شروع می‌شوند (1-based)
        array_index = paper_idx - 1
        if 0 <= array_index < len(papers):
            return papers[array_index]

    # گام ب: تلاش برای تطبیق با عنوان یا نام فایل
    q_lower = query.lower()
    for paper in papers:
        title = paper.get("title", "").lower()
        filename = paper.get("filename", "").lower()

        # تطبیق کلمات کلیدی با عنوان
        if title and len(title) > 5 and title in q_lower:
            return paper
        # تطبیق نام فایل
        if filename and filename in q_lower:
            return paper

    return None
