import math
from typing import Literal, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware

from backend.data import DISPLAY_COLS, HIDDEN_COLS, df, summary, to_python, to_records

# ----------------------------------------------------------------------------
# تنظیمات اپلیکیشن
# ----------------------------------------------------------------------------
app = FastAPI(
    title="Electric Cars API",
    version="1.1.0",
    description="API نمایش دیتاست خودروهای برقی (فیلتر، جستجو، مرتب‌سازی، صفحه‌بندی و آمار)",
)

# نکته: allow_origins=["*"] با allow_credentials=True طبق استاندارد مرورگرها معتبر نیست.
# چون کوکی/لاگین نداریم، credentials را False می‌گذاریم.
# اگر در آینده لاگین اضافه شد، آدرس دقیق فرانت را جای "*" بنویسید.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1000)

SortField = Literal["id", "price_eur_num", "range_num", "accel_num", "speed_num", "battery_num"]


# ----------------------------------------------------------------------------
# Endpoints
# ----------------------------------------------------------------------------
@app.get("/")
def root():
    return {"status": "online", "total_records": len(df)}


@app.get("/api/cars")
def get_cars(
    search: Optional[str] = Query(None, max_length=100, description="جستجو در نام خودرو"),
    drive: Optional[str] = Query(None, max_length=50, description="نوع Drive (مثلاً AWD)"),
    seats: Optional[int] = Query(None, ge=1, le=20),
    min_range: Optional[float] = Query(None, ge=0),
    max_range: Optional[float] = Query(None, ge=0),
    min_price: Optional[float] = Query(None, ge=0),
    max_price: Optional[float] = Query(None, ge=0),
    sort_by: SortField = Query("id"),
    sort_order: Literal["asc", "desc"] = Query("asc"),
    page: int = Query(1, ge=1),
    page_size: int = Query(12, ge=1, le=100),
):
    if min_range is not None and max_range is not None and min_range > max_range:
        raise HTTPException(status_code=400, detail="min_range نمی‌تواند از max_range بزرگ‌تر باشد.")
    if min_price is not None and max_price is not None and min_price > max_price:
        raise HTTPException(status_code=400, detail="min_price نمی‌تواند از max_price بزرگ‌تر باشد.")

    # ساخت ماسک فیلتر (بدون کپی کردن کل دیتافریم)
    mask = pd.Series(True, index=df.index)

    if search and search.strip():
        # regex=False تا کاراکترهای خاص مثل ( یا + باعث خطا نشوند
        mask &= df["_name_lower"].str.contains(search.strip().lower(), regex=False)

    if drive and drive.strip():
        mask &= df["_drive_lower"] == drive.strip().lower()

    if seats is not None:
        mask &= df["NumberofSeats"] == seats

    if min_range is not None:
        mask &= df["range_num"] >= min_range
    if max_range is not None:
        mask &= df["range_num"] <= max_range

    if min_price is not None:
        mask &= df["price_eur_num"] >= min_price
    if max_price is not None:
        mask &= df["price_eur_num"] <= max_price

    result = df[mask]

    # مرتب‌سازی پایدار؛ مقدارهای خالی همیشه آخر لیست؛ در تساوی بر اساس id
    result = result.sort_values(
        by=[sort_by, "id"] if sort_by != "id" else ["id"],
        ascending=[sort_order == "asc", True] if sort_by != "id" else [sort_order == "asc"],
        na_position="last",
        kind="mergesort",
    )

    total_items = len(result)
    total_pages = math.ceil(total_items / page_size) if total_items else 0
    start = (page - 1) * page_size
    page_df = result[DISPLAY_COLS].iloc[start:start + page_size]

    return {
        "page": page,
        "page_size": page_size,
        "total_items": total_items,
        "total_pages": total_pages,
        "items": to_records(page_df),
    }


@app.get("/api/cars/{car_id}")
def get_car_by_id(car_id: int):
    selected = df[df["id"] == car_id]
    if selected.empty:
        raise HTTPException(status_code=404, detail="خودرو یافت نشد.")

    row = selected.iloc[0].to_dict()
    return {k: to_python(v) for k, v in row.items() if k not in HIDDEN_COLS}


@app.get("/api/statistics")
def get_statistics():
    seats = pd.to_numeric(df["NumberofSeats"], errors="coerce").dropna().astype(int)
    drives = df["Drive"].dropna().astype(str).str.strip()

    return {
        "total_cars": len(df),
        "drive_types": {k: int(v) for k, v in drives.value_counts().items()},
        "seat_options": sorted(seats.unique().tolist()),
        "price_summary_eur": summary(df["price_eur_num"], 2),
        "range_summary_km": summary(df["range_num"], 1),
    }
