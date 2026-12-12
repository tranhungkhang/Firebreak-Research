"""
1_vung_chay_dnbr.py - Vùng cháy thật vụ Hương Thủy bằng dNBR, rồi đưa về lưới mô hình 540 x 540.
Gộp 2 bước của Hoàng Liên (dnbr.py + 2_luoi.py), giữ nguyên cách làm:
  - NBR = (B8A - B12) / (B8A + B12); dNBR = NBR trước - NBR sau
  - che nước: NDWI = (B03 - B08) / (B03 + B08) > 0 ở một trong hai ngày
  - 3 ngưỡng 0,10 / 0,20 / 0,27; chỉ giữ các mảng cháy (liền 8 hướng) chạm vùng 500 m quanh điểm VIIRS
  - lên lưới mô hình: một ô 30 m là "cháy" nếu >= 50% diện tích bên trong cháy
Khác Hoàng Liên (ghi rõ trong báo cáo):
  - Ảnh lấy thẳng từ kho Sentinel-2 L2A công khai trên AWS (sentinel-cogs, bản COG của Element 84),
    không tải tay qua trình duyệt. Mọi băng được chiếu về lưới kinh/vĩ độ 0,0001° (~11 m).
  - Che mây bằng lớp SCL (lớp 3, 8, 9, 10 = bóng mây, mây, mây ti), vì không có đa giác vẽ tay.
  - Miền đánh giá (footprint, chỉ dùng cho Kappa) = ô có ảnh hợp lệ trong bán kính 1 km quanh điểm VIIRS.
Soạn với hỗ trợ của Claude (Anthropic).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

THU_MUC = Path(__file__).resolve().parent
KHO = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/48/Q/YD/2021"
ANH_TRUOC = f"{KHO}/6/S2A_48QYD_20210619_1_L2A"     # 19/6/2021: 100% không mây trên vùng cháy
ANH_SAU = f"{KHO}/7/S2B_48QYD_20210704_1_L2A"       # 4/7/2021: 94% trong, 0% mây trên vùng cháy
BANDS = ["B03", "B08", "B8A", "B12"]
SCL_MAY = [3, 8, 9, 10]

LAT_C, LON_C = 16.390, 107.660       # tâm ROI mô hình vụ Hương Thủy
SPAN, GRID = 0.15, (540, 540)        # giống 1_MODULE.py (LAT_SPAN_DEG, GRID_SHAPE)
DO_PHAN_GIAI = 0.0001                # độ, ~11 m
THRESHOLDS = [0.10, 0.20, 0.27]
BUFFER_M = 500                       # giữ mảng cháy chạm vùng 500 m quanh điểm VIIRS (giống dnbr.py)
MIEN_M = 1000                        # miền đánh giá: 1 km quanh điểm VIIRS

# ---------- 1. Lưới kinh/vĩ độ ~11 m phủ khung mô hình ----------
south, north = LAT_C - SPAN / 2, LAT_C + SPAN / 2
west, east = LON_C - SPAN / 2, LON_C + SPAN / 2
cols, rows = round((east - west) / DO_PHAN_GIAI), round((north - south) / DO_PHAN_GIAI)
tf = from_bounds(west, south, east, north, cols, rows)


def doc_bang(anh, bang, phan_loai=False):
    """Đọc 1 băng (COG trên AWS), chiếu về lưới tf. Phản xạ: song tuyến; SCL: lân cận gần nhất."""
    out = np.zeros((rows, cols), np.float32 if not phan_loai else np.uint8)
    with rasterio.open(f"/vsicurl/{anh}/{bang}.tif") as src:
        reproject(rasterio.band(src, 1), out, src_transform=src.transform, src_crs=src.crs,
                  src_nodata=0, dst_transform=tf, dst_crs="EPSG:4326", dst_nodata=0,
                  resampling=Resampling.nearest if phan_loai else Resampling.bilinear)
    return out


pre, post = {}, {}
valid = np.ones((rows, cols), bool)
for anh, store in [(ANH_TRUOC, pre), (ANH_SAU, post)]:
    for b in BANDS:
        store[b] = doc_bang(anh, b).astype("float64")
        valid &= store[b] > 0                       # 0 = không có dữ liệu
    scl = doc_bang(anh, "SCL", phan_loai=True)
    store["may"] = np.isin(scl, SCL_MAY)
    valid &= (scl > 0) & ~store["may"]
    print(f"{anh.split('/')[-1]}: mây/bóng mây {store['may'].mean() * 100:.1f}% khung")


def normalized_difference(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (a - b) / (a + b)
    out[~np.isfinite(out)] = np.nan
    return out


# ---------- 2. Nước, NBR, dNBR (giống dnbr.py) ----------
with np.errstate(invalid="ignore"):
    water = (normalized_difference(pre["B03"], pre["B08"]) > 0) | (normalized_difference(post["B03"], post["B08"]) > 0)
valid &= ~water
nbr_pre = normalized_difference(pre["B8A"], pre["B12"])
nbr_post = normalized_difference(post["B8A"], post["B12"])
dnbr = nbr_pre - nbr_post
dnbr[~valid] = np.nan
print(f"Số điểm ảnh nước bị che: {water.sum()}; dNBR trung vị toàn khung: {np.nanmedian(dnbr):.3f}")

lon = tf.c + (np.arange(cols) + 0.5) * tf.a
lat = tf.f + (np.arange(rows) + 0.5) * tf.e
LON, LAT = np.meshgrid(lon, lat)
m_per_deg_lat = 110_750
m_per_deg_lon = 111_320 * np.cos(np.radians(lat.mean()))
px_area_ha = (abs(tf.e) * m_per_deg_lat) * (tf.a * m_per_deg_lon) / 10_000

firms = pd.read_csv(THU_MUC / "diem_chay_huong_thuy.csv")
firms = firms[firms["sensor"] == "VIIRS"]
near_firms = np.zeros((rows, cols), bool)
mien_10m = np.zeros((rows, cols), bool)
for lat0, lon0 in zip(firms["latitude"], firms["longitude"]):
    d2 = ((LAT - lat0) * m_per_deg_lat) ** 2 + ((LON - lon0) * m_per_deg_lon) ** 2
    near_firms |= d2 <= BUFFER_M ** 2
    mien_10m |= d2 <= MIEN_M ** 2
print(f"Số điểm VIIRS dùng để lọc: {len(firms)}")

# ---------- 3. Vùng cháy theo ngưỡng (giống dnbr.py) ----------
eight = np.ones((3, 3), bool)
fire_10m, results = {}, []
for thr in THRESHOLDS:
    with np.errstate(invalid="ignore"):
        burned = dnbr >= thr
    labels, n_patches = ndimage.label(burned, structure=eight)
    keep = np.unique(labels[burned & near_firms])
    keep = keep[keep > 0]
    fire = np.isin(labels, keep)
    fire_10m[thr] = fire
    results.append({"nguong_dNBR": thr, "toan_khung_ha": round(burned.sum() * px_area_ha, 2),
                    "vu_chay_ha": round(fire.sum() * px_area_ha, 2),
                    "so_manh_giu_lai": len(keep), "so_manh_toan_khung": n_patches})

# ---------- 4. Lên lưới mô hình 540 x 540 (giống 2_luoi.py) ----------
luoi_tf = from_bounds(west, south, east, north, GRID[1], GRID[0])
meters_per_deg_lat = 111132.92 - 559.82 * np.cos(2 * np.radians(LAT_C))      # như compute_projected_pixel_scales
meters_per_deg_lon = 111412.84 * np.cos(np.radians(LAT_C))
o_ha = (SPAN * meters_per_deg_lat / GRID[0]) * (SPAN * meters_per_deg_lon / GRID[1]) / 10_000


def ve_luoi(mask):
    ty_le = np.zeros(GRID, np.float32)
    reproject(mask.astype(np.float32), ty_le, src_transform=tf, src_crs="EPSG:4326",
              dst_transform=luoi_tf, dst_crs="EPSG:4326", resampling=Resampling.average)
    return ty_le


ket_qua = {"footprint": ve_luoi(np.isfinite(dnbr) & mien_10m) >= 0.5}
for thr, r in zip(THRESHOLDS, results):
    chay = ve_luoi(fire_10m[thr]) >= 0.5
    ket_qua[f"obs_{int(round(thr * 100)):03d}"] = chay
    r["o_luoi"] = int(chay.sum())
    r["luoi_ha"] = round(chay.sum() * o_ha, 1)

table = pd.DataFrame(results)
print("\nDIỆN TÍCH VÙNG CHÁY (ảnh ~11 m và trên lưới mô hình):")
print(table.to_string(index=False))
print(f"Miền đánh giá (footprint): {int(ket_qua['footprint'].sum())} ô")
table.to_csv(THU_MUC / "dien_tich_vung_chay_huong_thuy.csv", index=False)
np.savez_compressed(THU_MUC / "vung_chay_luoi_huong_thuy.npz", **ket_qua)
with rasterio.open(THU_MUC / "dnbr_huong_thuy.tif", "w", driver="GTiff", height=rows, width=cols, count=1,
                   dtype="float32", crs="EPSG:4326", transform=tf, nodata=np.nan, compress="deflate") as dst:
    dst.write(dnbr.astype("float32"), 1)

# ---------- 5. Hình kiểm tra: dNBR quanh vùng cháy, viền vùng cháy 0,10, điểm VIIRS ----------
r_, c_ = np.nonzero(fire_10m[0.10] | near_firms)
r1, r2, c1, c2 = max(r_.min() - 150, 0), min(r_.max() + 150, rows), max(c_.min() - 150, 0), min(c_.max() + 150, cols)
ext = [lon[c1], lon[c2 - 1], lat[r2 - 1], lat[r1]]
fig, ax = plt.subplots(figsize=(9, 8))
im = ax.imshow(dnbr[r1:r2, c1:c2], cmap="RdYlGn_r", vmin=-0.2, vmax=0.8, extent=ext)
ax.contour(lon[c1:c2], lat[r1:r2], fire_10m[0.10][r1:r2, c1:c2].astype(float), levels=[0.5], colors="k", linewidths=0.8)
ax.scatter(firms["longitude"], firms["latitude"], s=14, c="blue", label="Điểm VIIRS 28-30/6/2021")
plt.colorbar(im, label="dNBR")
ax.legend()
ax.set_xlabel("Kinh độ")
ax.set_ylabel("Vĩ độ")
ax.ticklabel_format(useOffset=False)
ax.set_title("dNBR vụ cháy Hương Thủy (19/6 - 4/7/2021)\nViền đen: vùng cháy ngưỡng 0,10")
fig.savefig(THU_MUC / "dnbr_huong_thuy.png", dpi=170, bbox_inches="tight")
print("Đã lưu: vung_chay_luoi_huong_thuy.npz, dien_tich_vung_chay_huong_thuy.csv, dnbr_huong_thuy.tif, dnbr_huong_thuy.png")
