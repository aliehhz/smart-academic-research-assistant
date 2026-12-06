import re
import json
from pathlib import Path
from pypdf import PdfReader
from config import PROCESSED_DIR # وارد کردن مسیر از کانفیگ

def extract_pages_from_pdf(pdf_path: str, save_json: bool = True):
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"فایلی در مسیر '{pdf_path}' پیدا نشد!")

    reader = PdfReader(str(path))
    total_pages = len(reader.pages)
    print(f"📄 فایل با موفقیت باز شد. تعداد کل صفحات: {total_pages}")

    extracted_documents = []
    full_text = ""

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = text.strip()

        if text:
            extracted_documents.append({
                "page_number": page_number,
                "text": text,
                "char_count": len(text),
            })
            full_text += text + "\n\n"
        else:
            print(f"⚠️ صفحه {page_number} خالی یا شامل تصویر بدون متن بود.")

    # ذخیره‌سازی استاندارد در پوشه مشخص‌شده در config.py
    if save_json:
        # نام فایل json بر اساس نام PDF ساخته می‌شود
        json_filename = f"{path.stem}.json"
        json_path = PROCESSED_DIR / json_filename
        
        data_to_save = {
            "metadata": {
                "source": str(path),
                "total_pages": total_pages,
                "file_name": path.name
            },
            "full_text": full_text,
            "pages": extracted_documents
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(data_to_save, f, ensure_ascii=False, indent=4)
        print(f"💾 نسخه متنی مقاله در '{json_path}' ذخیره شد.")

    return extracted_documents


def _is_noise_or_header(line: str) -> bool:
    """تشخیص خطوط هدر ژورنال، آرکایو، شماره صفحات و متادیتای چاپی."""
    lower = line.lower()
    noise_keywords = [
        "arxiv", "proceedings", "copyright", "issn", "isbn", "doi:",
        "vol.", "issue", "http", "www.", "conference", "all rights reserved"
    ]
    return any(kw in lower for kw in noise_keywords) or len(line.strip()) < 5


def _is_author_or_affiliation(line: str) -> bool:
    """
    تشخیص خطوط اسامی نویسندگان، ایمیل، دانشگاه یا چکیده.
    از نشانه‌های بارز: ارقام متصل به نام (1, 2)، علامت *، کاماهای متعدد میان اسامی،
    و کلیدواژه‌های دانشگاهی/ایمیل.
    """
    text = line.strip()
    lower = text.lower()

    # ۱. نشانه‌های سازمانی و چکیده
    org_markers = [
        "abstract", "department", "university", "institute", "college",
        "school of", "laboratory", "email", "@", "faculty", "center",
        "correspond", "author"
    ]
    if any(marker in lower for marker in org_markers):
        return True

    # ۲. ساختار اسامی افراد با بالانویس عددی یا ستاره (مانند Fang1, Fang2*)
    if re.search(r"[A-Za-z]+[\d\*†‡]+", text):
        return True

    # ۳. خطوط کوتاه با کاماهای متعدد که نشان‌دهنده فهرست نویسندگان است
    comma_count = text.count(",")
    if comma_count >= 2 and len(text) < 130:
        return True

    return False


def extract_title_from_first_page(first_page_text: str, fallback_filename: str) -> str:
    """
    استخراج دقیق عنوان مقاله (حتی چندخطی) و توقف پیش از رسیدن به اسامی نویسندگان.
    همچنین حذف سربرگ‌های تکراری Running Title.
    """
    if not first_page_text:
        return fallback_filename

    lines = [re.sub(r"\s+", " ", l).strip() for l in first_page_text.splitlines() if l.strip()]
    if not lines:
        return fallback_filename

    title_parts: list[str] = []
    collecting = False

    for line in lines[:12]:
        # نادیده گرفتن متادیتای کنفرانس قبل از شروع عنوان
        if not collecting:
            if _is_noise_or_header(line):
                continue

        # به محض دیدن ساختار نام نویسنده، افیلیشن یا چکیده، پایان پردازش عنوان
        if _is_author_or_affiliation(line):
            if collecting:
                break
            else:
                continue

        # رد کردن پاراگراف‌های بدنه یا چکیده که خیلی طولانی‌اند
        if len(line) > 170:
            if collecting:
                break
            continue

        title_parts.append(line)
        collecting = True

    if not title_parts:
        clean_name = fallback_filename.removesuffix(".pdf").replace("_", " ").strip()
        return clean_name

    # رفع مشکل مقاله ۳: اگر خط اول دقیقاً تکرار یا خلاصه تمام‌بزرگِ (Running Header) خط بعدی باشد
    if len(title_parts) >= 2:
        first = title_parts[0]
        second = title_parts[1]
        # اگر خط اول ALL-CAPS بود و کلماتش در خط دوم وجود داشتند، خط اول سربرگ بوده و باید حذف شود
        if first.isupper() and (first.lower() in second.lower() or len(first.split()) <= len(second.split())):
            title_parts.pop(0)

    full_title = " ".join(title_parts).strip()
    full_title = re.sub(r"\s+", " ", full_title)

    # پاک‌سازی نقطه‌گذاری پایانی غیرضروری
    full_title = full_title.rstrip(" .-*:")

    if 10 <= len(full_title) <= 250:
        return full_title

    clean_fallback = fallback_filename.removesuffix(".pdf").replace("_", " ").strip()
    return clean_fallback


