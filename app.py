"""Local Streamlit UI over the existing query and ingestion functions."""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import streamlit as st
from pypdf.errors import PyPdfError

from config import RAW_DIR
from ingest import INDEX_METADATA_FILE, index_pdf, load_indexed_papers_registry
from main import answer_query_with_details

logger = logging.getLogger("app")

_PROJECT_LOGGERS = ("app", "router", "rag_chain", "summarizer", "ingest")
_INTENT_LABELS = {
    "SUMMARY": "خلاصه‌سازی کل سند",
    "RAG": "پرسش‌وپاسخ از متن",
    "OVERVIEW": "فهرست مقاله‌های ایندکس‌شده",
    "AMBIGUOUS": "مبهم",
}


class _RedactingFormatter(logging.Formatter):
    """Write log lines without the Gemini API key."""

    def format(self, record: logging.LogRecord) -> str:
        rendered = super().format(record)
        secret = os.getenv("GOOGLE_API_KEY")
        if secret:
            rendered = rendered.replace(secret, "[REDACTED]")
        return rendered


def configure_logging() -> None:
    """Append project errors to app.log. Streamlit reruns reuse the handler."""
    already_configured = any(
        getattr(existing, "_app_log", False)
        for name in _PROJECT_LOGGERS
        for existing in logging.getLogger(name).handlers
    )
    if already_configured:
        return

    log_path = Path(__file__).resolve().parent / "app.log"
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setFormatter(
        _RedactingFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    handler._app_log = True  # type: ignore[attr-defined]

    for name in _PROJECT_LOGGERS:
        project_logger = logging.getLogger(name)
        project_logger.setLevel(logging.INFO)
        project_logger.propagate = False
        if any(getattr(existing, "_app_log", False) for existing in project_logger.handlers):
            continue
        project_logger.addHandler(handler)


def _safe_pdf_filename(original_name: str) -> str:
    """Keep only a bare PDF file name, with no directory parts."""
    filename = Path(str(original_name)).name.strip()
    if not filename or filename in {".", ".."} or Path(filename).name != filename:
        raise ValueError("نام فایل نامعتبر است.")
    if not filename.lower().endswith(".pdf") or not Path(filename).stem.strip():
        raise ValueError("فقط فایل PDF با نام معتبر پذیرفته می‌شود.")
    return filename


def _registered_filenames() -> set[str]:
    if not INDEX_METADATA_FILE.exists():
        return set()
    registry = load_indexed_papers_registry()
    if not isinstance(registry, list):
        raise ValueError("فایل indexed_papers.json باید شامل یک لیست باشد.")
    names: set[str] = set()
    for paper in registry:
        if isinstance(paper, dict) and isinstance(paper.get("filename"), str):
            names.add(paper["filename"])
    return names


def _destination_for_upload(filename: str) -> tuple[str, Path]:
    """Choose a path that does not overwrite a PDF or a registered name."""
    registered = _registered_filenames()
    if filename in registered:
        return "already_indexed", RAW_DIR / filename

    taken = set(registered)
    taken.update(path.name for path in RAW_DIR.glob("*.pdf"))
    candidate = filename
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    number = 1
    while candidate in taken:
        candidate = f"{stem}_{number}{suffix}"
        number += 1
        if number > 10000:
            raise RuntimeError("نام یکتای امن برای فایل پیدا نشد.")

    destination = (RAW_DIR / candidate).resolve()
    if destination.parent != RAW_DIR.resolve():
        raise ValueError("نام فایل نامعتبر است.")
    return "write", destination


def _field_text(paper: dict[str, Any], field: str) -> str:
    if field not in paper or paper[field] is None:
        return f"فیلد {field} موجود نیست"
    return str(paper[field])


def _render_registry() -> None:
    st.subheader("مقاله‌های ایندکس‌شده")
    try:
        if not INDEX_METADATA_FILE.exists():
            st.warning(
                "فایل indexed_papers.json در پوشه جاری پیدا نشد. "
                "برنامه را از ریشه پروژه اجرا کنید."
            )
            return
        registry = load_indexed_papers_registry()
    except Exception:
        logger.exception("Failed to read the papers registry")
        st.error("خواندن indexed_papers.json ممکن نشد. جزئیات در app.log ثبت شد.")
        return

    if not isinstance(registry, list):
        st.error("ساختار indexed_papers.json باید یک لیست باشد.")
        return
    if not registry:
        st.info("رجیستری پیدا شد، ولی هنوز مقاله‌ای در آن ثبت نشده است.")
        return

    st.write(f"تعداد مقاله‌ها: {len(registry)}")
    for index, paper in enumerate(registry, start=1):
        if not isinstance(paper, dict):
            st.error(f"رکورد {index} در رجیستری یک شیء نیست.")
            continue
        st.markdown(f"**{index}.** {_field_text(paper, 'title')}")
        st.caption(
            f"فایل: {_field_text(paper, 'filename')} | "
            f"تعداد صفحه: {_field_text(paper, 'total_pages')}"
        )


def _ingest_upload(uploaded: Any) -> str:
    filename = _safe_pdf_filename(getattr(uploaded, "name", ""))
    action, destination = _destination_for_upload(filename)
    if action == "already_indexed":
        return (
            f"فایل «{filename}» قبلاً در رجیستری ثبت شده است و دوباره ایندکس نشد. "
            "برای افزودن نسخه‌ای دیگر، نام فایل را عوض کنید."
        )

    if destination.exists():
        raise FileExistsError(f"مسیر مقصد از قبل وجود دارد: {destination.name}")

    destination.write_bytes(uploaded.getvalue())
    try:
        result = index_pdf(destination)
    except Exception:
        try:
            destination.unlink()
        except OSError:
            logger.exception("Could not remove the failed upload %s", destination.name)
        raise

    if result.get("status") == "skipped":
        return (
            f"فایل «{result.get('filename')}» در رجیستری بود و ایندکس تکراری انجام نشد."
        )

    return (
        f"فایل ذخیره و ایندکس شد: {result.get('filename')}\n\n"
        f"عنوان: {result.get('title')}\n\n"
        f"تعداد صفحه: {result.get('total_pages')}\n\n"
        f"تعداد چانک: {result.get('chunk_count')}"
    )


def _render_upload() -> None:
    st.subheader("افزودن PDF")
    uploaded = st.file_uploader("فایل PDF", type=["pdf"])
    feedback = st.session_state.get("upload_feedback")
    if isinstance(feedback, tuple) and len(feedback) == 2:
        level, text = feedback
        if level == "error":
            st.error(text)
        else:
            st.success(text)

    if uploaded is None:
        return

    token = f"{uploaded.name}:{getattr(uploaded, 'size', 0)}"
    if st.session_state.get("processed_upload") == token:
        st.caption("این فایل در همین نشست پردازش شده است.")
        return

    if not st.button("ذخیره و ایندکس"):
        return

    try:
        message = _ingest_upload(uploaded)
    except PyPdfError:
        logger.exception("Rejected an unreadable PDF")
        st.session_state.upload_feedback = (
            "error",
            "این فایل PDF معتبر نیست یا قابل خواندن نیست. جزئیات در app.log ثبت شد.",
        )
    except ValueError as exc:
        logger.exception("Rejected an upload before ingestion")
        st.session_state.upload_feedback = ("error", str(exc))
    except Exception:
        logger.exception("PDF ingestion failed")
        st.session_state.upload_feedback = (
            "error",
            "ذخیره یا ایندکس PDF انجام نشد. جزئیات در app.log ثبت شد.",
        )
    else:
        logger.info("Processed upload named %s", Path(str(uploaded.name)).name)
        st.session_state.processed_upload = token
        st.session_state.upload_feedback = ("success", message)
    st.rerun()


def _render_intent(intent: str | None) -> None:
    if not intent:
        return
    label = _INTENT_LABELS.get(intent, intent)
    st.caption(f"نیت تشخیص‌داده‌شده: {intent} ({label})")


def _render_sources(sources: list[dict[str, Any]]) -> None:
    if not sources:
        return
    with st.expander("منابع"):
        for source in sources:
            if not isinstance(source, dict):
                continue
            parts: list[str] = []
            reference = source.get("reference")
            if reference:
                parts.append(str(reference))
            title = source.get("paper_title")
            if title:
                parts.append(str(title))
            filename = source.get("source")
            if filename:
                parts.append(f"فایل: {filename}")
            if "page" in source and source.get("page") is not None:
                parts.append(f"صفحه: {source.get('page')}")
            distance = source.get("distance")
            if isinstance(distance, (int, float)):
                parts.append(f"فاصله: {distance:.4f}")
            st.markdown(" | ".join(parts) if parts else "این منبع فیلد قابل‌نمایشی ندارد.")


def _render_chat() -> None:
    st.title("دستیار پژوهشی آکادمیک")
    st.caption("پاسخ‌ها با همان تنظیم پیش‌فرض ترمینال ساخته می‌شوند: top_k=3 و آستانه فاصله ۱٫۸.")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                _render_intent(message.get("intent"))
                _render_sources(message.get("sources") or [])

    prompt = st.chat_input("پرسش خود را بنویسید")
    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("در حال آماده‌سازی پاسخ..."):
                result = answer_query_with_details(prompt)
        except Exception:
            logger.exception("Failed to answer a query")
            error_text = "پردازش پرسش با خطا مواجه شد. جزئیات در app.log ثبت شد."
            st.error(error_text)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": error_text,
                    "intent": None,
                    "sources": [],
                }
            )
            return

        st.markdown(result.text)
        _render_intent(result.intent)
        _render_sources(result.sources)
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result.text,
                "intent": result.intent,
                "sources": result.sources,
            }
        )


def _apply_rtl() -> None:
    st.markdown(
        """
        <style>
        .stApp, [data-testid="stSidebar"], [data-testid="stChatMessage"] {
            direction: rtl;
            text-align: right;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Render the local research-assistant chat."""
    st.set_page_config(page_title="دستیار پژوهشی آکادمیک", layout="wide")
    configure_logging()
    _apply_rtl()
    with st.sidebar:
        _render_registry()
        st.divider()
        _render_upload()
    _render_chat()


if __name__ == "__main__":
    main()
