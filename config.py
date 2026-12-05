from curses import raw
import os
from pathlib import Path
from print_format import format_farsi

# --- مسیرهای پروژه (Project Paths) ---
# پیدا کردن مسیر اصلی پروژه به صورت داینامیک

# مسیر اصلی پروژه
BASE_DIR = Path(__file__).resolve().parent

# پوشه داده‌ها
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

# پوشه فایل‌های خام (PDFها)
RAW_DIR = DATA_DIR / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# پوشه فایل‌های پردازش‌شده
PROCESSED_DIR = DATA_DIR / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# پوشه پایگاه داده برداری
CHROMA_DB_DIR = BASE_DIR / "chroma_db"
CHROMA_DB_DIR.mkdir(exist_ok=True)



# --- تنظیمات پردازش متن (Text Processing Settings) ---
# اندازه هر چانک (بر حسب کاراکتر)
CHUNK_SIZE = 1000

# میزان همپوشانی چانک‌ها برای حفظ پیوستگی معنایی
CHUNK_OVERLAP = 200


# --- تنظیمات مدل هوش مصنوعی (AI Model Settings) ---
# نام مدل امبدینگ که از Sentence-Transformers استفاده می‌کنیم
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

#فقط برای زبان انگلیسی- تک زبانه
#"all-MiniLM-L6-v2"



print(f"✅ تنظیمات با موفقیت از config.py بارگذاری شد.")
