
import re
from typing import Optional, Dict, Any
from __future__ import annotations
from ingest import load_indexed_papers_registry

# نگاشت اعداد ترتیبی و حروفی (فارسی و انگلیسی)
WORD_TO_INDEX: dict[str, int] = {
    # ترتیبی انگلیسی (Ordinal)
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
    "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
    "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14, "fifteenth": 15,
    
    # حروفی عادی انگلیسی (Cardinal)
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,

    # فارسی
    "اول": 1, "یکم": 1, "نخست": 1, "دوم": 2, "سوم": 3, "چهارم": 4,
    "پنجم": 5, "ششم": 6, "هفتم": 7, "هشتم": 8, "نهم": 9, "دهم": 10,
    "یازدهم": 11, "دوازدهم": 12, "سیزدهم": 13, "چهاردهم": 14, "پانزدهم": 15,
    "۱": 1, "۲": 2, "۳": 3, "۴": 4, "۵": 5,
    "۶": 6, "۷": 7, "۸": 8, "۹": 9, "۱۰": 10,
}

def extract_paper_index(query: str) -> Optional[int]:
    """
    استخراج شماره یا ایندکس مقاله از کوئری‌های انگلیسی و فارسی
    پشتیبانی از ساختارهای:
    - What is the summary of the fifth paper?
    - Summarize paper 5 / paper #5 / 5th paper
    - Can you summarize the third paper?
    - خلاصه مقاله پنجم / مقاله شماره ۵
    """
    if not query:
        return None

    q = query.lower().strip()

    # ۱. استخراج اعداد ترتیبی اختصاری مثل 1st, 2nd, 3rd, 5th
    # مثال: "the 5th paper", "summarize 3rd paper"
    ordinal_digit_match = re.search(r'\b(\d+)(?:st|nd|rd|th)\b', q)
    if ordinal_digit_match:
        return int(ordinal_digit_match.group(1))

    # ۲. استخراج ساختارهای "paper 5", "paper #5", "paper no. 5"
    # مثال: "What is paper 5 about?", "summary of paper #5"
    paper_num_match = re.search(r'\bpaper\s*(?:#|no\.?|number)?\s*(\d+)\b', q)
    if paper_num_match:
        return int(paper_num_match.group(1))

    # ساختار مشابه برای فارسی: "مقاله ۵"، "مقاله شماره ۵"
    fa_num_match = re.search(r'(?:مقاله|سند)\s*(?:شماره|شماره‌ی)?\s*(\d+)', q)
    if fa_num_match:
        return int(fa_num_match.group(1))

    # ۳. بررسی کلمات ترتیبی انگلیسی قبل از کلمه paper/article
    # مثال: "the fifth paper", "5th article", "third paper"
    ordinal_word_pattern = r'\b(' + '|'.join(WORD_TO_INDEX.keys()) + r')\s+(?:paper|article|document)\b'
    match_before = re.search(ordinal_word_pattern, q)
    if match_before:
        word = match_before.group(1)
        return WORD_TO_INDEX.get(word)

    # ۴. ساختار فارسی: "مقاله پنجم"، "سند سوم"
    fa_ordinal_pattern = r'(?:مقاله|سند)\s+(' + '|'.join(WORD_TO_INDEX.keys()) + r')\b'
    match_fa = re.search(fa_ordinal_pattern, q)
    if match_fa:
        word = match_fa.group(1)
        return WORD_TO_INDEX.get(word)

    # ۵. تطبیق مستقیم کلیدواژه‌های عددی/ترتیبی در کل متن (حالت منعطف)
    for word, idx in WORD_TO_INDEX.items():
        if re.search(rf'\b{re.escape(word)}\b', q):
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
