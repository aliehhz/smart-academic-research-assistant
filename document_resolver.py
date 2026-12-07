"""Resolve paper references (e.g. 'مقاله اول', 'paper 1', title) to indexed files."""
from __future__ import annotations

import re
from typing import Optional, Dict, Any
from ingest import load_indexed_papers_registry


def extract_paper_index(query: str) -> Optional[int]:
    """استخراج شماره مقاله از پرسش (ایندکس 1-based)"""
    num_map = {
        "اول": 1, "نخست": 1, "یک": 1, "اولین": 1, "1": 1,
        "دوم": 2, "دو": 2, "دومین": 2, "2": 2,
        "سوم": 3, "سه": 3, "سومین": 3, "3": 3,
        "چهارم": 4, "چهار": 4, "چهارمین": 4, "4": 4,
        "پنجم": 5, "پنج": 5, "پنجمین": 5, "5": 5,
        "ششم": 6, "شش": 6, "6": 6,
        "هفتم": 7, "هفت": 7, "7": 7,
        "هشتم": 8, "هشت": 8, "8": 8,
        "نهم": 9, "نه": 9, "9": 9,
        "دهم": 10, "ده": 10, "10": 10,
    }
    q = query.lower()
    for key, val in num_map.items():
        if f"مقاله {key}" in q or f"مقالهٔ {key}" in q or f"paper {key}" in q:
            return val

    match = re.search(r'(?:مقاله|paper)\s*(?:شماره\s*)?(\d+)', q)
    if match:
        return int(match.group(1))
    return None


def resolve_paper_from_query(query: str) -> Optional[Dict[str, Any]]:
    """یافتن مقاله منطبق از روی indexed_papers.json بر اساس شماره یا عنوان"""
    registry = load_indexed_papers_registry()
    if not registry:
        return None

    papers = registry if isinstance(registry, list) else registry.get("papers", [])
    if not papers:
        return None

    # ۱. جستجو بر اساس شماره ایندکس (1-based)
    idx = extract_paper_index(query)
    if idx is not None and 1 <= idx <= len(papers):
        return papers[idx - 1]

    # ۲. جستجو بر اساس تطبیق کلمات عنوان مقاله
    q_lower = query.lower()
    for paper in papers:
        title = paper.get("title", "").strip().lower()
        if len(title) > 6 and title in q_lower:
            return paper

    return None
