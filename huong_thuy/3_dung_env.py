"""
3_dung_env.py - Dựng môi trường CA cho vụ Hương Thủy bằng đúng hàm build_env_ca() của 1_MODULE.py.
Chỉ khác Hoàng Liên ở: tâm ROI, và thư mục DEM / WorldCover trỏ vào huong_thuy/data/ (2 file đã cắt sẵn:
Copernicus GLO-30 và ESA WorldCover 2021 v200, giống nguồn của Hoàng Liên). Lớp đường / dân cư / nước lấy
từ OpenStreetMap qua Internet, nên phải chạy trên máy có mạng.
Chạy:  python -X utf8 3_dung_env.py          (thư mục huong_thuy đặt bên trong thư mục research)
Soạn với hỗ trợ của Claude (Anthropic).
"""
import importlib.util
from pathlib import Path

import numpy as np

THU_MUC = Path(__file__).resolve().parent
LAT_C, LON_C = 16.390, 107.660       # tâm ROI vụ Hương Thủy (khung 0,15° x 0,15°)
LAT_PC, LON_PC = 16.39297, 107.65736  # điểm phát cháy (0_diem_chay.py)

# Tìm 1_MODULE.py: cạnh script, thư mục cha, thư mục hiện tại, hoặc research/ của chúng
ung_vien = [THU_MUC, THU_MUC.parent, Path.cwd(), THU_MUC.parent / "research", Path.cwd() / "research"]
duong_dan = next((p / "1_MODULE.py" for p in ung_vien if (p / "1_MODULE.py").exists()), None)
if duong_dan is None:
    raise SystemExit("Không tìm thấy 1_MODULE.py. Đặt thư mục huong_thuy bên trong thư mục research.")
spec = importlib.util.spec_from_file_location("mo_hinh_ca_1", duong_dan)
mo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mo)

# Trỏ DEM và WorldCover vào dữ liệu vụ Hương Thủy (không động vào data/ của dashboard)
mo.LOCAL_DEM_DIR = THU_MUC / "data" / "dem"
mo.LOCAL_WORLDCOVER_DIR = THU_MUC / "data" / "worldcover"

env = mo.build_env_ca(LAT_C, LON_C, use_local_dem=True)
mo.save_env(env, THU_MUC / "env_huong_thuy.npz")

print("Nguồn DEM:", env["dem_source"])
print("Nguồn lớp phủ:", env["landcover_source"], f"({env['landcover_coverage_pct']:.1f}%)")
print("Nguồn OSM:", env["mirror_used"])
print(f"Độ cao: {env['elevation'].min():.0f} - {env['elevation'].max():.0f} m, "
      f"độ dốc trung bình {env['slope_deg'].mean():.1f} độ")
print("Số ô cháy được:", int((env["fuel_matrix"] > 0).sum()), "/", mo.GRID_SHAPE[0] * mo.GRID_SHAPE[1])
print("Số ô nước:", int(env["water_mask"].sum()), "| đường:", int(env["road_mask"].sum()),
      "| dân cư:", int(env["building_mask"].sum()))
r0, c0 = mo.latlon_to_grid_rc(LAT_PC, LON_PC, LAT_C, LON_C)
print(f"Ô phát cháy: hàng {r0}, cột {c0}; nhiên liệu = {env['fuel_matrix'][r0, c0]:.2f}; "
      f"lớp WorldCover = {int(env['worldcover_classes'][r0, c0])}")
o = np.load(THU_MUC / "vung_chay_luoi_huong_thuy.npz")["obs_010"] if (THU_MUC / "vung_chay_luoi_huong_thuy.npz").exists() else None
if o is not None:
    print(f"Trong vùng cháy thật (0,10): {int(o.sum())} ô, trong đó đường {int((o & env['road_mask']).sum())}, "
          f"không cháy được {int((o & (env['fuel_matrix'] == 0)).sum())}")
print("Đã lưu env_huong_thuy.npz")
