"""
0_diem_chay.py - Gộp điểm cháy FIRMS vụ Hương Thủy (28-30/6/2021), giống cách làm diem_chay_sach.csv của Hoàng Liên.

Đầu vào: 3 file FIRMS trong thư mục firms/ (VIIRS NOAA-20, VIIRS S-NPP, MODIS), đã lọc theo vùng khi tải.
Đầu ra:  diem_chay_huong_thuy.csv (cùng các cột chính như diem_chay_sach.csv: time_vn, sensor, window)
In ra:   bảng các lượt bay, điểm phát cháy (tâm các điểm VIIRS trong giờ đầu), hướng dịch chuyển của tâm.
Soạn với hỗ trợ của Claude (Anthropic).
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

THU_MUC = Path(__file__).resolve().parent
GIO_DAU = 1.0          # điểm phát cháy = tâm các điểm VIIRS trong 1 giờ đầu (Hoàng Liên: 3 điểm trong 51 phút)

ds = []
for f in sorted(glob.glob(str(THU_MUC / "firms" / "fire_archive_*.csv"))):
    d = pd.read_csv(f)
    d["file"] = Path(f).name
    ds.append(d)
d = pd.concat(ds, ignore_index=True)

d["time_utc"] = pd.to_datetime(d["acq_date"] + " " + d["acq_time"].astype(str).str.zfill(4), format="%Y-%m-%d %H%M")
d["time_vn"] = d["time_utc"] + pd.Timedelta(hours=7)                 # giờ Việt Nam = UTC + 7
d["sensor"] = np.where(d["instrument"] == "MODIS", "MODIS", "VIIRS")  # file S-NPP ghi instrument = "SNPP"


def ten_giai_doan(t):
    """Gom theo buổi giờ Việt Nam: ban ngày (6h-18h) và ban đêm (18h hôm trước - 6h hôm sau)."""
    if 6 <= t.hour < 18:
        return f"Ngày {t:%d/%m}"
    dem = t if t.hour >= 18 else t - pd.Timedelta(days=1)
    return f"Đêm {dem:%d}→{dem + pd.Timedelta(days=1):%d/%m}"


d["window"] = d["time_vn"].apply(ten_giai_doan)
d = d.sort_values("time_utc").reset_index(drop=True)
d.to_csv(THU_MUC / "diem_chay_huong_thuy.csv", index=False)

v = d[d["sensor"] == "VIIRS"]
print(f"Tổng {len(d)} điểm: {len(v)} VIIRS, {len(d) - len(v)} MODIS")
print("\nCác lượt bay VIIRS (giờ Việt Nam):")
print(v.groupby(["window", "time_vn", "satellite"], sort=False).size().rename("so_diem").to_string())

t0 = v["time_vn"].min()
dau = v[v["time_vn"] <= t0 + pd.Timedelta(hours=GIO_DAU)]
lat_pc, lon_pc = dau["latitude"].mean(), dau["longitude"].mean()
print(f"\nT0 (điểm VIIRS đầu tiên) = {t0:%Y-%m-%d %H:%M}; T_KET_THUC (điểm VIIRS cuối) = {v['time_vn'].max():%Y-%m-%d %H:%M}")
print(f"Điểm phát cháy = tâm {len(dau)} điểm VIIRS trong {GIO_DAU:.0f} giờ đầu: {lat_pc:.5f}, {lon_pc:.5f}")

# Hướng dịch chuyển của tâm: lượt đầu -> đêm cuối (Bắc = 0°, Đông = 90°)
cuoi = v[v["window"] == v["window"].iloc[-1]]
m_lat = 111320.0
bac = (cuoi["latitude"].mean() - lat_pc) * m_lat
dong = (cuoi["longitude"].mean() - lon_pc) * m_lat * np.cos(np.radians(lat_pc))
print(f"Tâm dịch từ điểm phát cháy đến tâm '{cuoi['window'].iloc[0]}': "
      f"{np.degrees(np.arctan2(dong, bac)) % 360:.0f}°, {np.hypot(bac, dong):.0f} m")
print("Đã lưu diem_chay_huong_thuy.csv")
