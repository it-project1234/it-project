import math
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# بارگذاری دیتاست
# ----------------------------------------------------------------------------
CSV_NAME = "electric_cars_cleaned_v2.csv"
BASE_DIR = Path(__file__).resolve().parent

CSV_FILE = next(
    (p for p in (BASE_DIR / CSV_NAME, BASE_DIR.parent / CSV_NAME, Path(CSV_NAME)) if p.is_file()),
    None,
)
if CSV_FILE is None:
    raise FileNotFoundError(f"فایل دیتاسورس پیدا نشد: {CSV_NAME}")

NUMBER_RE = re.compile(r"[-+]?\d*\.?\d+")


def clean_numeric(val: Any) -> float:
    """استخراج اولین عدد از یک مقدار (مثل '218,000' یا '2.5 sec') و تبدیل به float."""
    if val is None:
        return np.nan
    if isinstance(val, (int, float, np.number)):
        return float(val) if not pd.isna(val) else np.nan
    if pd.isna(val):
        return np.nan
    # حذف کاما (جداکننده هزارگان) و استخراج اولین عدد
    match = NUMBER_RE.search(str(val).replace(",", ""))
    if not match:
        return np.nan
    try:
        return float(match.group())
    except ValueError:
        return np.nan


df = pd.read_csv(CSV_FILE, encoding="utf-8-sig")
df.columns = [c.strip() for c in df.columns]

REQUIRED_COLUMNS = [
    "Name", "Battery", "Availability", "Acceleration", "TopSpeed", "Range",
    "Efficiency", "FastChargeSpeed", "Drive", "NumberofSeats",
    "PriceinGermany_EUR", "PriceinUK_GBP", "Estimated_Fields",
]
missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
if missing:
    raise ValueError(f"ستون‌های زیر در دیتاست وجود ندارند: {missing}")

# ستون‌های عددی کمکی برای فیلتر و مرتب‌سازی
df["range_num"] = df["Range"].apply(clean_numeric)
df["accel_num"] = df["Acceleration"].apply(clean_numeric)
df["speed_num"] = df["TopSpeed"].apply(clean_numeric)
df["battery_num"] = df["Battery"].apply(clean_numeric)
df["price_eur_num"] = df["PriceinGermany_EUR"].apply(clean_numeric)
df["id"] = df.index.astype(int)

# ستون‌های متنی برای فیلتر سریع‌تر (یک‌بار محاسبه می‌شود)
df["_name_lower"] = df["Name"].fillna("").astype(str).str.lower()
df["_drive_lower"] = df["Drive"].fillna("").astype(str).str.strip().str.lower()

DISPLAY_COLS = [
    "id", "Name", "Battery", "Availability", "Acceleration", "TopSpeed",
    "Range", "Efficiency", "FastChargeSpeed", "Drive", "NumberofSeats",
    "PriceinGermany_EUR", "PriceinUK_GBP", "Estimated_Fields",
]
# ستون‌هایی که در جزئیات یک خودرو نباید نمایش داده شوند
HIDDEN_COLS = {c for c in df.columns if c.endswith("_num") or c.startswith("_")}


# ----------------------------------------------------------------------------
# توابع کمکی
# ----------------------------------------------------------------------------
def to_python(value: Any) -> Any:
    """تبدیل مقدارهای numpy/pandas به نوع‌های استاندارد پایتون؛ NaN/inf → None."""
    if value is None:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def to_records(frame: pd.DataFrame) -> list[dict]:
    return [
        {k: to_python(v) for k, v in row.items()}
        for row in frame.to_dict(orient="records")
    ]


def safe_float(value: Any, ndigits: Optional[int] = None) -> Optional[float]:
    value = to_python(value)
    if value is None:
        return None
    value = float(value)
    return round(value, ndigits) if ndigits is not None else value


def summary(series: pd.Series, ndigits: int) -> dict:
    s = series.dropna()
    if s.empty:
        return {"min": None, "max": None, "avg": None}
    return {
        "min": safe_float(s.min()),
        "max": safe_float(s.max()),
        "avg": safe_float(s.mean(), ndigits),
    }
