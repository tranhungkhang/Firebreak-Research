"""
1b_luu_anh_s2.py - Lưu bản cắt ảnh Sentinel-2 L2A (đúng độ phân giải gốc, hệ tọa độ gốc UTM 48N) của 2 ngày
dùng cho dNBR vụ Hương Thủy, làm bằng chứng dữ liệu: B03, B08 (10 m), B8A, B12, SCL (20 m), TCI (ảnh màu thật 10 m).
Nguồn: kho Sentinel-2 L2A COG công khai trên AWS (sentinel-cogs, Element 84), ô lưới 48QYD.
Soạn với hỗ trợ của Claude (Anthropic).
"""
from pathlib import Path
import numpy as np
import rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

THU_MUC = Path(__file__).resolve().parent
KHO = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/48/Q/YD/2021"
ANH = {"s2_0619": f"{KHO}/6/S2A_48QYD_20210619_1_L2A", "s2_0704": f"{KHO}/7/S2B_48QYD_20210704_1_L2A"}
KHUNG = (107.585, 16.315, 107.735, 16.465)          # tây, nam, đông, bắc = khung mô hình 0,15°
GAN = (107.640, 16.370, 107.680, 16.405)            # khung nhỏ quanh vùng cháy, cho hình PNG
tci = {}
for ten, anh in ANH.items():
    out = THU_MUC / ten
    out.mkdir(exist_ok=True)
    for b in ["B03", "B08", "B8A", "B12", "SCL", "TCI"]:
        with rasterio.open(f"/vsicurl/{anh}/{b}.tif") as ds:
            w = from_bounds(*transform_bounds("EPSG:4326", ds.crs, *KHUNG), ds.transform).round_offsets().round_lengths()
            a = ds.read(window=w)
            prof = ds.profile.copy()
            prof.update(width=a.shape[2], height=a.shape[1], transform=ds.window_transform(w),
                        driver="GTiff", compress="deflate", tiled=False)
            for k in ("blockxsize", "blockysize"):
                prof.pop(k, None)
            with rasterio.open(out / f"{anh.split('/')[-1]}_{b}.tif", "w", **prof) as o:
                o.write(a)
            if b == "TCI":
                w2 = from_bounds(*transform_bounds("EPSG:4326", ds.crs, *GAN), ds.transform).round_offsets().round_lengths()
                tci[ten] = np.moveaxis(ds.read(window=w2), 0, -1)
    print("Đã lưu", out.name)
fig, ax = plt.subplots(1, 2, figsize=(13, 6.5))
for a_, (ten, ngay) in zip(ax, [("s2_0619", "19/6/2021 (trước cháy)"), ("s2_0704", "4/7/2021 (sau cháy)")]):
    a_.imshow(tci[ten])
    a_.set_title(f"Sentinel-2 L2A màu thật, {ngay}")
    a_.axis("off")
fig.suptitle("Vùng cháy Hương Thủy, khung ~4,3 x 3,9 km. Nguồn: Copernicus Sentinel-2 (ESA), bản COG trên AWS")
fig.savefig(THU_MUC / "anh_mau_that_truoc_sau.png", dpi=150, bbox_inches="tight")
print("Đã lưu anh_mau_that_truoc_sau.png")
