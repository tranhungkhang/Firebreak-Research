"""
2_thoi_tiet.py - Thời tiết lịch sử theo giờ cho vụ cháy Hương Thủy (28-30/6/2021) từ Open-Meteo.
Giống hệt 1_weather.py của Hoàng Liên, chỉ đổi tọa độ, ngày và tên file (không ghi đè file Hoàng Liên).
Chạy trên máy có Internet:  python -X utf8 2_thoi_tiet.py
Soạn với hỗ trợ của Claude (Anthropic).
"""
from pathlib import Path

import requests
import pandas as pd

THU_MUC = Path(__file__).resolve().parent
LAT, LON = 16.39297, 107.65736      # điểm phát cháy = tâm 8 điểm VIIRS giờ đầu (0_diem_chay.py)

params = {
    "latitude": LAT,
    "longitude": LON,
    "start_date": "2021-06-21",
    "end_date": "2021-07-04",         # đủ cho T0 + 120 giờ (GIO_TOI_DA trong 3_chay_nhieu_lan.py)
    "hourly": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,wind_direction_10m",
    "wind_speed_unit": "ms",          # m/s, đúng đơn vị mô hình dùng
    "timezone": "Asia/Bangkok",       # giờ Việt Nam
}
r = requests.get("https://archive-api.open-meteo.com/v1/archive", params=params, timeout=30)
r.raise_for_status()
data = r.json()

df = pd.DataFrame(data["hourly"]).rename(columns={
    "temperature_2m": "temp",
    "relative_humidity_2m": "humidity",
    "precipitation": "prcp",
    "wind_speed_10m": "wind_speed",
    "wind_direction_10m": "wind_deg",   # hướng gió THỔI TỪ, đúng quy ước của mô hình
})
df["time"] = pd.to_datetime(df["time"])
df.to_csv(THU_MUC / "thoi_tiet_huong_thuy.csv", index=False)

print(df[(df["time"] >= "2021-06-28 10:00") & (df["time"] <= "2021-06-30 03:00")].to_string(index=False))
print("Độ cao ô lưới thời tiết:", data.get("elevation"), "m")

df["ngay"] = df["time"].dt.date
tom_tat = df.groupby("ngay", as_index=False).agg(
    mua_mm=("prcp", "sum"), am_tb=("humidity", "mean"), am_min=("humidity", "min"),
    gio_max=("wind_speed", "max"), nhiet_max=("temp", "max"),
).round(1)
print(tom_tat.to_string(index=False))
print("Đã lưu thoi_tiet_huong_thuy.csv")
