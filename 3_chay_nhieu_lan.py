"""
3_chay_nhieu_lan.py - Kiểm chứng lần đầu: chạy CA nhiều lần (nhiều seed), tính chỉ số thô và
chỉ số chuẩn hóa cho từng lần chạy, với ba mô hình M0a, M0b, M1.

  M0a  Vòng tròn đồng diện tích quanh điểm phát cháy. Mô hình tham chiếu, không có vật lý.
  M0b  CA của product nhưng tắt gió và dốc (k_wind = k_wind_up = k_slope = 0).
  M1   CA của product với hệ số gốc (k_wind = 0,085; k_wind_up = 0,25; k_slope = 0,035).

Chỉ số thô: so với vùng cháy thật tại lúc vụ cháy thật kết thúc (điểm VIIRS cuối cùng).
Chỉ số chuẩn hóa:
  (1) Đồng diện tích: so tại bước đầu tiên mà diện tích mô phỏng >= diện tích thật
      (quy tắc dừng của Filippi và cs. 2014, NHESS 14:3077, mục 3.4). Khi đó chỉ số chỉ còn
      đo hình dạng, còn thời điểm đạt diện tích là chỉ báo tốc độ.
  (2) Điểm kỹ năng: SS = (S - S_ref) / (1 - S_ref), tham chiếu là M0a hoặc trung bình M0b.

Cách chạy (đặt file này cạnh 1_MODULE.py; dữ liệu ở cùng thư mục hoặc trong research/):
    python 3_chay_nhieu_lan.py                  # 100 seed cho M0b và M1 (mặc định)
    python 3_chay_nhieu_lan.py --seeds 5        # chạy thử nhanh
    python 3_chay_nhieu_lan.py --workers 4      # chạy song song 4 tiến trình
    python 3_chay_nhieu_lan.py --bien-the "M1_chi_doc:k_wind=0,k_wind_up=0" "M1_chi_gio:k_slope=0"
                                                # thêm biến thể của M1 (dùng cho phần bỏ thành phần)
    python 3_chay_nhieu_lan.py --bien-the "M1_bo_am:tat_am=1" "M1_bo_duong:tat_duong=1"
                                                # biến thể tắt thành phần bằng công tắc (xem CONG_TAC)
Seed: script tự dùng seed 1, 2, ..., N (đổi seed đầu bằng --seed-dau). Cùng seed thì cùng kết quả,
nên người khác chạy lại sẽ ra đúng số của bạn. M0b và M1 dùng chung danh sách seed để so theo cặp.
Kết quả ghi vào thư mục ket_qua_M0_M1/ (đổi bằng --out).

Soạn với hỗ trợ của Claude (Anthropic).
"""
import argparse
import hashlib
import importlib.util
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import binary_dilation

# ==============================================================================
# THIẾT LẬP (giá trị mặc định; đổi được bằng tham số dòng lệnh)
# ==============================================================================
LAT_C, LON_C = 22.240, 103.875            # tâm ROI, giống 1_MODULE.py và 1_grid.py
LAT_PC, LON_PC = 22.24626, 103.87037      # tâm 3 điểm VIIRS đầu tiên = điểm phát cháy
T0 = "2024-02-19 12:53"                   # điểm VIIRS đầu tiên (NOAA-20), giờ Việt Nam
T_KET_THUC = "2024-02-22 01:34"           # điểm VIIRS cuối cùng (Suomi-NPP), giờ Việt Nam
BAN_KINH_BAN_DAU = 3                      # ô; mặc định của app (thanh trượt 2-10)
P_BASE = 0.24                             # mặc định của app (thanh trượt 0,12-0,38)
BURN_DURATION = 3                         # bước; app viết cứng (firebreak_hardened_r1_english.py dòng 1531)
NGUONG = ["010", "020", "027"]            # ngưỡng dNBR 0,10 / 0,20 / 0,27 (vung_chay_luoi.npz)
NGUONG_CHINH = "010"                      # ngưỡng chính cho bảng và hình (đổi từ "020" ngày 4/12/2026)
SO_SEED = 100
GIO_TOI_DA = 120.0                        # chạy quá T_KET_THUC tối đa đến đây nếu chưa đạt diện tích thật

# Mỗi mô hình CA = một bộ tham số truyền vào run_ca_step_vectorized().
# Muốn thêm phiên bản (ví dụ cho phần bỏ thành phần) thì thêm một dòng ở đây.
MO_HINH_CA = {
    "M0b": {"k_wind": 0.0, "k_wind_up": 0.0, "k_slope": 0.0},
    "M1": {"k_wind": 0.085, "k_wind_up": 0.25, "k_slope": 0.035},
}
KHOA_K = ("k_wind", "k_wind_up", "k_slope")
# Tham số tốc độ riêng cho từng biến thể (mục 4). Không khai báo thì dùng --p-base và c1 = 0 (giống app).
#   p_base: xác suất nền (app: 0,24).
#   c1: hệ số tốc độ gió của Alexandridis và cs. (2008), 0,045 s/m: nhân xác suất lan theo mọi hướng với
#       exp(c1 * V), V là tốc độ gió của bước đó. Code nhân p_base với exp(c1 * V); hai cách bằng nhau
#       vì xác suất lan tỉ lệ thuận với p_base trước khi bị chặn ở 0,95.
KHOA_TOC_DO = ("p_base", "c1")
CHI_SO_CHINH = ["sorensen", "jaccard", "kappa"]

# ==============================================================================
# CÔNG TẮC TẮT THÀNH PHẦN (phần bỏ thành phần, mục 2). Bật bằng --bien-the "TEN:cong_tac=1".
# "Tắt" = cho thừa số đó bằng 1 (nhân với 1 thì không đổi gì), không phải bằng 0.
# Số dòng ghi bên cạnh là số dòng trong 1_MODULE.py.
# ==============================================================================
CONG_TAC = {
    "tat_am": "độ ẩm: w_moisture = 1 (dòng 687), bằng cách đặt độ ẩm = 30%",
    "tat_mua": "mưa: w_rain = 1 (dòng 688), bằng cách đặt lượng mưa = 0",
    "tat_nhiet": "nhiệt độ: w_temp = 1 (dòng 689), bằng cách đặt nhiệt độ = 20 °C",
    "thoi_tiet_co_dinh": "thời tiết theo giờ: mọi bước dùng thời tiết lúc phát cháy T0 (giống product)",
    "thuc_vat_deu": "loại thực vật: mọi ô có thực vật lấy cùng một giá trị = trung bình (dòng 585-592)",
    "tat_huong_suon": "hướng sườn: aspect_flammability = 1 (dòng 574-577)",
    "tat_duong": "đường: ô đường cháy được, nhiên liệu theo WorldCover (dòng 600-602)",
}
# Nhiên liệu theo lớp WorldCover, chép đúng từ build_env_ca() trong 1_MODULE.py dòng 585-592
NHIEN_LIEU_WORLDCOVER = {10: 1.00, 20: 0.82, 30: 0.58, 40: 0.28, 90: 0.12, 95: 0.90, 100: 0.10}


def dung_env_bien_the(env, ts):
    """Dựng lại fuel_matrix (và road_mask) theo các công tắc thuc_vat_deu, tat_huong_suon, tat_duong.
    Không bật công tắc nào trong ba cái này thì trả về đúng env gốc. Trả về (env, ghi_chu)."""
    if not (ts.get("thuc_vat_deu") or ts.get("tat_huong_suon") or ts.get("tat_duong")):
        return env, ""
    # Dựng lại nhiên liệu theo lớp phủ, y như 1_MODULE.py dòng 585-592
    lop = np.zeros(env["fuel_matrix"].shape, dtype=np.float32)
    for ma, gia_tri in NHIEN_LIEU_WORLDCOVER.items():
        lop[env["worldcover_classes"] == ma] = gia_tri
    vat_can = env["water_mask"] | env["building_mask"] | env["road_mask"]
    # Kiểm tra: dựng lại đúng cách của 1_MODULE.py (dòng 593, 600-602) phải ra đúng fuel_matrix trong file
    goc = lop * env["aspect_flammability"]
    goc[vat_can] = 0.0
    if not np.allclose(goc, env["fuel_matrix"], rtol=0, atol=1e-6):
        raise ValueError("Dựng lại nhiên liệu không khớp fuel_matrix trong file môi trường; dừng để kiểm tra.")
    ghi_chu = []
    if ts.get("thuc_vat_deu"):
        co_thuc_vat = (lop > 0) & ~vat_can
        tb = float(lop[co_thuc_vat].mean())
        lop[lop > 0] = tb                                # ô không có thực vật (lop = 0) vẫn bằng 0
        ghi_chu.append(f"nhiên liệu đều = {tb:.4f} (trung bình của {int(co_thuc_vat.sum())} ô có thực vật)")
    huong = np.ones_like(lop) if ts.get("tat_huong_suon") else env["aspect_flammability"]
    if ts.get("tat_huong_suon"):
        ghi_chu.append("hướng sườn = 1")
    duong = np.zeros_like(env["road_mask"]) if ts.get("tat_duong") else env["road_mask"]
    if ts.get("tat_duong"):
        ghi_chu.append(f"{int((env['road_mask'] & (lop > 0)).sum())} trên {int(env['road_mask'].sum())} ô đường "
                       "thành cháy được (ô đường trên lớp không có nhiên liệu vẫn không cháy)")
    fuel = (lop * huong).astype(np.float32)
    fuel[env["water_mask"] | env["building_mask"] | duong] = 0.0
    e = dict(env)
    e["fuel_matrix"], e["road_mask"] = fuel, duong
    return e, "; ".join(ghi_chu)

THU_MUC_SCRIPT = Path(__file__).resolve().parent


# ==============================================================================
# TÌM FILE VÀ NẠP 1_MODULE.py
# ==============================================================================
def tim_file(ten, thu_muc_uu_tien=None):
    """Tìm file ở: --data-dir, thư mục hiện tại, ./research, thư mục chứa script, script/research."""
    ung_vien = [Path(thu_muc_uu_tien)] if thu_muc_uu_tien else []
    for goc in (Path.cwd(), THU_MUC_SCRIPT):
        ung_vien += [goc, goc / "research"]
    for thu_muc in ung_vien:
        p = thu_muc / ten
        if p.exists():
            return p.resolve()
    raise FileNotFoundError(f"Không tìm thấy {ten} trong: " + ", ".join(str(t) for t in ung_vien))


def nap_module(duong_dan):
    spec = importlib.util.spec_from_file_location("mo_hinh_ca_1", duong_dan)
    mo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mo)
    return mo


def sha256_ngan(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for khoi in iter(lambda: f.read(1 << 20), b""):
            h.update(khoi)
    return h.hexdigest()[:12]


# ==============================================================================
# DỮ LIỆU DÙNG CHUNG (nạp một lần cho mỗi tiến trình)
# ==============================================================================
_G = {}


def khoi_tao_chung(cau_hinh):
    """Nạp module, môi trường, thời tiết, vùng cháy thật; dựng trạng thái ban đầu của CA."""
    mo = nap_module(cau_hinh["file_module"])
    env = mo.load_env(cau_hinh["file_env"])
    tl = mo.timeline_from_csv(cau_hinh["file_thoi_tiet"], cau_hinh["t0"])
    quan_sat = np.load(cau_hinh["file_vung_chay"])
    obs = {ng: quan_sat[f"obs_{ng}"].astype(bool) for ng in NGUONG}
    mien = quan_sat["footprint"].astype(bool)          # vùng có ảnh Sentinel-2 hợp lệ

    GRID = mo.GRID_SHAPE
    r0, c0 = mo.latlon_to_grid_rc(cau_hinh["lat_pc"], cau_hinh["lon_pc"], cau_hinh["lat_c"], cau_hinh["lon_c"])

    # Ô cháy được: đúng điều kiện tree_mask trong run_ca_step_vectorized()
    chay_duoc = (env["fuel_matrix"] > 0) & ~env["road_mask"] & ~env["building_mask"] & ~env["water_mask"]

    # Trạng thái ban đầu: giống run_full_simulation_and_mincut() của app (không back-cast, không preburn)
    struct_8 = np.ones((3, 3), dtype=bool)
    bien = np.zeros(GRID, dtype=bool)
    bien[0, :] = bien[-1, :] = bien[:, 0] = bien[:, -1] = True
    sink = env["building_mask"] | bien
    sink_guard = binary_dilation(sink, structure=struct_8, iterations=2) | sink
    outer_guard = binary_dilation(sink_guard, structure=struct_8, iterations=1)

    def trang_thai_dau(e):
        grid0 = np.full(GRID, mo.STATE_TREE, dtype=np.uint8)
        bt0 = np.zeros(GRID, dtype=np.int32)
        grid0[e["fuel_matrix"] == 0.0] = mo.STATE_EMPTY
        grid0[e["road_mask"]] = mo.STATE_EMPTY
        R = cau_hinh["ban_kinh"]
        for dr in range(-R, R + 1):
            for dc in range(-R, R + 1):
                nr, nc = r0 + dr, c0 + dc
                if dr * dr + dc * dc <= R * R and 0 <= nr < GRID[0] and 0 <= nc < GRID[1]:
                    if e["fuel_matrix"][nr, nc] > 0 and not e["road_mask"][nr, nc] and not outer_guard[nr, nc]:
                        grid0[nr, nc] = mo.STATE_BURNING
                        bt0[nr, nc] = 1
        if not np.any(grid0 == mo.STATE_BURNING):
            raise ValueError("Không đặt được ô cháy ban đầu nào quanh điểm phát cháy.")
        return grid0, bt0

    grid0, bt0 = trang_thai_dau(env)
    # Biến thể có công tắc đổi môi trường (thuc_vat_deu, tat_huong_suon, tat_duong) dùng môi trường riêng
    env_mh, grid0_mh, ghi_chu_env = {}, {}, {}
    for ten, ts in cau_hinh["mo_hinh_ca"].items():
        e, ghi_chu_env[ten] = dung_env_bien_the(env, ts)
        env_mh[ten] = e
        grid0_mh[ten] = (grid0, bt0) if e is env else trang_thai_dau(e)

    buoc_gio = mo.CA_STEP_TO_HOURS
    gio_ket_thuc = (pd.Timestamp(cau_hinh["t_ket_thuc"]) - pd.Timestamp(cau_hinh["t0"])).total_seconds() / 3600
    gio_het_thoi_tiet = float(tl["t_h"][-1])
    gio_toi_da = min(cau_hinh["gio_toi_da"], gio_het_thoi_tiet)

    _G.update(
        mo_hinh_ca=cau_hinh["mo_hinh_ca"],
        mo=mo, env=env, tl=tl, obs=obs, mien=mien, r0=r0, c0=c0, chay_duoc=chay_duoc,
        grid0=grid0, bt0=bt0, env_mh=env_mh, grid0_mh=grid0_mh, ghi_chu_env=ghi_chu_env,
        GRID=GRID, buoc_gio=buoc_gio,
        n_obs={ng: int(obs[ng].sum()) for ng in NGUONG},
        # Bước so "thô": bước đầu tiên có thời điểm kết thúc >= T_KET_THUC
        buoc_ket_thuc=int(np.ceil(gio_ket_thuc / buoc_gio - 1e-9)),
        gio_ket_thuc=gio_ket_thuc,
        buoc_toi_da=int(np.floor(gio_toi_da / buoc_gio)),
        p_base=cau_hinh["p_base"],
        pixel_ha=float(env["pixel_area_ha"]), dy=float(env["dy_m"]), dx=float(env["dx_m"]),
    )


# ==============================================================================
# MÔ PHỎNG MỘT LẦN
# ==============================================================================
def mo_phong(ten_mo_hinh, seed):
    """Chạy CA một lần với một seed. Trả về:
       buoc_den[r, c] = bước mà ô bắt đầu cháy (0 = cháy từ đầu, -1 = không cháy),
       dien_tich[s]   = số ô đã cháy (đang cháy + cháy xong) sau bước s."""
    mo, tl = _G["mo"], _G["tl"]
    ts = _G["mo_hinh_ca"][ten_mo_hinh]                 # hệ số k và công tắc của mô hình này
    k = {kk: ts[kk] for kk in KHOA_K}
    p_base = ts.get("p_base", _G["p_base"])
    c1 = ts.get("c1", 0.0)
    env = _G["env_mh"][ten_mo_hinh]
    rng = np.random.default_rng(seed)
    grid0, bt0 = _G["grid0_mh"][ten_mo_hinh]
    grid, bt = grid0.copy(), bt0.copy()
    thoi_tiet_dau = mo.weather_values_at(tl, 0.0)      # thời tiết lúc phát cháy T0
    buoc_den = np.full(_G["GRID"], -1, dtype=np.int16)
    buoc_den[grid == mo.STATE_BURNING] = 0
    n = int(np.count_nonzero(buoc_den >= 0))
    dien_tich = [n]
    n_can = max(_G["n_obs"].values())                 # phải đạt diện tích lớn nhất trong các ngưỡng
    tat_som = False
    t_bat_dau = time.perf_counter()
    for s in range(1, _G["buoc_toi_da"] + 1):
        gio_giua = (s - 0.5) * _G["buoc_gio"]          # thời tiết lấy ở giữa bước 30 phút
        if ts.get("thoi_tiet_co_dinh"):
            ws, wd, hum, pr, tp = thoi_tiet_dau
        else:
            ws, wd, hum, pr, tp = mo.weather_values_at(tl, gio_giua)
        if ts.get("tat_am"):
            hum = 30.0                                 # w_moisture = exp(-0,015 * max(0, 30 - 30)) = 1
        if ts.get("tat_mua"):
            pr = 0.0                                   # w_rain = exp(-2 * 0) = 1
        if ts.get("tat_nhiet"):
            tp = 20.0                                  # w_temp = exp(0,024 * (20 - 20)) = 1
        grid, bt = mo.run_ca_step_vectorized(
            grid, bt, env, ws, wd, hum, pr, tp, p_base * np.exp(c1 * ws), BURN_DURATION, rng,
            active_barrier_mask=None, allow_spotting=True, **k,
        )
        moi_chay = (grid == mo.STATE_BURNING) & (buoc_den < 0)
        buoc_den[moi_chay] = s
        n += int(np.count_nonzero(moi_chay))
        dien_tich.append(n)
        if not np.any(grid == mo.STATE_BURNING):       # lửa tắt hẳn
            tat_som = s < _G["buoc_ket_thuc"]
            break
        if s >= _G["buoc_ket_thuc"] and n >= n_can:
            break
    return {
        "mo_hinh": ten_mo_hinh, "seed": int(seed), "buoc_den": buoc_den,
        "dien_tich": np.asarray(dien_tich, dtype=np.int32), "tat_som": bool(tat_som),
        "so_buoc": int(s), "giay": time.perf_counter() - t_bat_dau,
    }


def _khoi_tao_worker(cau_hinh):
    khoi_tao_chung(cau_hinh)


def _mo_phong_worker(viec):
    return mo_phong(*viec)


# ==============================================================================
# CHỈ SỐ SO KHỚP
# ==============================================================================
def huong_tam(mask):
    """Góc phương vị (độ, Bắc = 0, Đông = 90) và khoảng cách (m) từ điểm phát cháy đến tâm vùng `mask`."""
    r, c = np.nonzero(mask)
    if r.size == 0:
        return np.nan, np.nan
    bac = -(r.mean() - _G["r0"]) * _G["dy"]
    dong = (c.mean() - _G["c0"]) * _G["dx"]
    return float(np.degrees(np.arctan2(dong, bac)) % 360.0), float(np.hypot(bac, dong))


def tinh_chi_so(sim, obs):
    """So vùng mô phỏng `sim` với vùng cháy thật `obs` (cùng lưới 540 x 540).
    Sørensen, Jaccard, diện tích, bỏ sót, dư: tính trên toàn lưới (ngoài vùng có ảnh coi là không cháy,
    vì mọi mảng cháy dNBR đều nằm trong vùng có ảnh). Kappa: tính trong vùng có ảnh (miền đánh giá)."""
    a = int(np.count_nonzero(sim & obs))        # trùng
    b = int(np.count_nonzero(sim & ~obs))       # mô hình cháy, thực tế không (dư)
    c = int(np.count_nonzero(~sim & obs))       # thực tế cháy, mô hình không (bỏ sót)
    mien = _G["mien"]
    a_m = int(np.count_nonzero(sim & obs & mien))
    b_m = int(np.count_nonzero(sim & ~obs & mien))
    c_m = int(np.count_nonzero(~sim & obs & mien))
    d_m = int(np.count_nonzero(~sim & ~obs & mien))
    n_m = a_m + b_m + c_m + d_m
    po = (a_m + d_m) / n_m
    pe = ((a_m + b_m) * (a_m + c_m) + (c_m + d_m) * (b_m + d_m)) / n_m ** 2
    goc_sim, kc_sim = huong_tam(sim)
    goc_obs, _ = huong_tam(obs)
    lech = ((goc_sim - goc_obs + 180.0) % 360.0) - 180.0 if np.isfinite(goc_sim) else np.nan
    A_sim, A_obs = a + b, a + c
    return {
        "dien_tich_ha": A_sim * _G["pixel_ha"],
        "ti_le_dien_tich": A_sim / A_obs,
        "sai_so_dien_tich": (A_sim - A_obs) / A_obs,
        "sorensen": 2 * a / (2 * a + b + c) if (a + b + c) else np.nan,
        "jaccard": a / (a + b + c) if (a + b + c) else np.nan,
        "kappa": (po - pe) / (1 - pe) if pe < 1 else np.nan,
        "bo_sot": c / (a + c),
        "du_thua": b / (a + b) if (a + b) else np.nan,
        "TP": a, "FP": b, "FN": c, "TN_mien": d_m,
        "dien_tich_ngoai_mien_ha": int(np.count_nonzero(sim & ~mien)) * _G["pixel_ha"],
        "huong_tam_do": goc_sim, "lech_huong_do": lech, "khoang_cach_tam_m": kc_sim,
    }


def danh_gia_mot_lan(kq):
    """Từ kết quả một lần chạy: tính chỉ số ở khung thô và khung đồng diện tích cho mọi ngưỡng."""
    bd, dt = kq["buoc_den"], kq["dien_tich"]
    da_chay = bd >= 0
    goc = {"mo_hinh": kq["mo_hinh"], "seed": kq["seed"], "tat_som": kq["tat_som"]}
    dong, mat_na = [], {}
    s_tho = _G["buoc_ket_thuc"]
    sim_tho = da_chay & (bd <= s_tho)
    mat_na["tho"] = sim_tho
    for ng in NGUONG:
        dong.append({**goc, "nguong": ng, "khung": "tho", "buoc": s_tho,
                     "t_gio": s_tho * _G["buoc_gio"], **tinh_chi_so(sim_tho, _G["obs"][ng])})
    for ng in NGUONG:
        vi_tri = np.nonzero(dt >= _G["n_obs"][ng])[0]
        if vi_tri.size == 0:                            # không bao giờ đạt diện tích thật
            dong.append({**goc, "nguong": ng, "khung": "dong_dien_tich", "buoc": np.nan, "t_gio": np.nan})
            continue
        s = int(vi_tri[0])
        sim = da_chay & (bd <= s)
        dong.append({**goc, "nguong": ng, "khung": "dong_dien_tich", "buoc": s,
                     "t_gio": s * _G["buoc_gio"], **tinh_chi_so(sim, _G["obs"][ng])})
        if ng == NGUONG_CHINH:
            mat_na["dong_dien_tich"] = sim
    return dong, mat_na


def vong_tron_dong_dien_tich(n_o):
    """M0a: n_o ô cháy được gần điểm phát cháy nhất (khoảng cách tính bằng mét)."""
    rr, cc = np.nonzero(_G["chay_duoc"])
    kc = np.hypot((rr - _G["r0"]) * _G["dy"], (cc - _G["c0"]) * _G["dx"])
    chon = np.argsort(kc, kind="stable")[:n_o]
    m = np.zeros(_G["GRID"], dtype=bool)
    m[rr[chon], cc[chon]] = True
    return m


# ==============================================================================
# THỐNG KÊ
# ==============================================================================
def tom_tat(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = x.size
    if n == 0:
        return {"n": 0, "tb": np.nan, "dlc": np.nan, "ktc95_duoi": np.nan, "ktc95_tren": np.nan,
                "trung_vi": np.nan, "nho_nhat": np.nan, "lon_nhat": np.nan}
    tb = float(x.mean())
    dlc = float(x.std(ddof=1)) if n > 1 else 0.0
    nua = float(stats.t.ppf(0.975, n - 1) * dlc / np.sqrt(n)) if n > 1 else np.nan
    return {"n": n, "tb": tb, "dlc": dlc, "ktc95_duoi": tb - nua, "ktc95_tren": tb + nua,
            "trung_vi": float(np.median(x)), "nho_nhat": float(x.min()), "lon_nhat": float(x.max())}


def xuat_csv(bang, duong_dan):
    """Ghi CSV (UTF-8 có BOM để Excel đọc đúng tiếng Việt); ngưỡng ghi dạng 0.10 / 0.20 / 0.27."""
    d = bang.copy()
    if "nguong" in d.columns:
        d["nguong"] = d["nguong"].map(lambda ng: f"0.{ng[1:]}" if isinstance(ng, str) and len(ng) == 3 else ng)
    d.to_csv(duong_dan, index=False, encoding="utf-8-sig")


def dinh_dang(tk, so_le=3):
    if tk["n"] == 0 or not np.isfinite(tk["tb"]):
        return "không đạt"
    if tk["n"] == 1:
        return f"{tk['tb']:.{so_le}f}"
    return f"{tk['tb']:.{so_le}f} ± {tk['dlc']:.{so_le}f}"


# ==============================================================================
# CHƯƠNG TRÌNH CHÍNH
# ==============================================================================
def main():
    ap = argparse.ArgumentParser(description="Chạy M0a, M0b, M1 nhiều lần và tính chỉ số so khớp.")
    ap.add_argument("--seeds", type=int, default=SO_SEED, help="số lần chạy cho mỗi mô hình CA (mặc định 100)")
    ap.add_argument("--seed-dau", type=int, default=1, help="seed đầu tiên (mặc định 1, dùng seed 1..N)")
    ap.add_argument("--workers", type=int, default=1, help="số tiến trình chạy song song (mặc định 1)")
    ap.add_argument("--mo-hinh", nargs="+", default=None,
                    help="các mô hình CA cần chạy (mặc định: M0b, M1 và mọi biến thể khai báo bằng --bien-the)")
    ap.add_argument("--bien-the", nargs="*", default=[],
                    help="thêm biến thể từ M1, dạng TEN:khoa=gia_tri,... ví dụ M1_khong_doc:k_slope=0")
    ap.add_argument("--data-dir", default=None, help="thư mục chứa dữ liệu (tự tìm nếu bỏ trống)")
    ap.add_argument("--env", default="env_hoang_lien.npz", help="file môi trường CA")
    ap.add_argument("--t0", default=T0)
    ap.add_argument("--t-ket-thuc", default=T_KET_THUC)
    ap.add_argument("--ban-kinh", type=int, default=BAN_KINH_BAN_DAU)
    ap.add_argument("--p-base", type=float, default=P_BASE)
    ap.add_argument("--lat-pc", type=float, default=LAT_PC, help="vĩ độ điểm phát cháy (mặc định: tâm 3 điểm VIIRS đầu)")
    ap.add_argument("--lon-pc", type=float, default=LON_PC, help="kinh độ điểm phát cháy")
    ap.add_argument("--gio-toi-da", type=float, default=GIO_TOI_DA)
    # 4 tùy chọn cho vụ cháy khác (mặc định = Hoàng Liên, kết quả không đổi)
    ap.add_argument("--lat-c", type=float, default=LAT_C, help="vĩ độ tâm ROI (khung 0,15°)")
    ap.add_argument("--lon-c", type=float, default=LON_C, help="kinh độ tâm ROI")
    ap.add_argument("--thoi-tiet", default="thoi_tiet_hoang_lien.csv", help="file thời tiết theo giờ")
    ap.add_argument("--vung-chay", default="vung_chay_luoi.npz", help="file vùng cháy thật trên lưới")
    ap.add_argument("--out", default="ket_qua_M0_M1", help="thư mục kết quả")
    ap.add_argument("--khong-luu-thoi-gian-den", action="store_true",
                    help="không lưu bản đồ thời điểm cháy của từng lần chạy (file lớn)")
    ap.add_argument("--khong-ve-hinh", action="store_true")
    args = ap.parse_args()

    mo_hinh_ca = {ten: dict(v) for ten, v in MO_HINH_CA.items()}
    for spec in args.bien_the:                       # ví dụ "M1_khong_doc:k_slope=0" hoặc "M1_bo_am:tat_am=1"
        ten, dau, phan = spec.partition(":")
        tham_so = dict(MO_HINH_CA["M1"])
        # Báo lỗi thay vì im lặng: chuỗi không có "TEN:" hoặc không có hệ số nào sẽ thành bản sao của M1
        if not dau or not ten or not phan.strip(", "):
            raise SystemExit(f"--bien-the '{spec}' sai dạng. Phải là TEN:khoa=gia_tri,... ví dụ "
                             '"f050_s0700:k_wind=0.0425,k_wind_up=0.125,k_slope=0.07". '
                             "Nếu chép lệnh mẫu thì nhớ thay <chuỗi> bằng chuỗi thật.")
        if ten in mo_hinh_ca:
            raise SystemExit(f"Tên '{ten}' trong --bien-the bị trùng; mỗi biến thể cần một tên riêng.")
        for cap_kv in filter(None, phan.split(",")):
            if "=" not in cap_kv:
                raise SystemExit(f"'{cap_kv}' trong --bien-the {spec} thiếu dấu '=' (dạng đúng: khoa=gia_tri)")
            khoa, gia_tri = cap_kv.split("=")
            if khoa in KHOA_K or khoa in KHOA_TOC_DO:
                tham_so[khoa] = float(gia_tri)
            elif khoa in CONG_TAC:
                if gia_tri not in ("0", "1"):
                    raise SystemExit(f"Công tắc {khoa} chỉ nhận 0 hoặc 1 (đang là {gia_tri}) trong --bien-the {spec}")
                tham_so[khoa] = gia_tri == "1"
            else:
                raise SystemExit(f"Tham số lạ '{khoa}' trong --bien-the {spec}; "
                                 f"chỉ nhận {list(KHOA_K) + list(KHOA_TOC_DO) + list(CONG_TAC)}")
        mo_hinh_ca[ten] = tham_so
    if args.mo_hinh is None:
        args.mo_hinh = list(mo_hinh_ca)
    for ten in args.mo_hinh:
        if ten not in mo_hinh_ca:
            raise SystemExit(f"Không có mô hình {ten}; các mô hình: {list(mo_hinh_ca)}")

    cau_hinh = {
        "file_module": str(tim_file("1_MODULE.py", args.data_dir)),
        "file_env": str(tim_file(args.env, args.data_dir)),
        "file_thoi_tiet": str(tim_file(args.thoi_tiet, args.data_dir)),
        "file_vung_chay": str(tim_file(args.vung_chay, args.data_dir)),
        "t0": args.t0, "t_ket_thuc": args.t_ket_thuc, "ban_kinh": args.ban_kinh,
        "p_base": args.p_base, "gio_toi_da": args.gio_toi_da, "lat_pc": args.lat_pc, "lon_pc": args.lon_pc,
        "lat_c": args.lat_c, "lon_c": args.lon_c,
        "mo_hinh_ca": {ten: mo_hinh_ca[ten] for ten in args.mo_hinh},
    }
    khoi_tao_chung(cau_hinh)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("=== Thiết lập ===")
    print(f"Môi trường: {cau_hinh['file_env']}")
    print(f"Ô phát cháy: hàng {_G['r0']}, cột {_G['c0']}; số ô cháy ban đầu: {int((_G['grid0'] == 2).sum())}")
    print(f"T0 = {args.t0}; so thô tại bước {_G['buoc_ket_thuc']} "
          f"({_G['buoc_ket_thuc'] * _G['buoc_gio']:.1f} giờ, T_KET_THUC = {args.t_ket_thuc})")
    print("Diện tích cháy thật: " + ", ".join(
        f"ngưỡng 0,{ng[1:]}: {_G['n_obs'][ng]} ô = {_G['n_obs'][ng] * _G['pixel_ha']:.1f} ha" for ng in NGUONG))
    for ten in args.mo_hinh:
        ts = mo_hinh_ca[ten]
        toc_do = [f"{kk} = {ts[kk]:g}" for kk in KHOA_TOC_DO if kk in ts]
        if toc_do:
            print(f"{ten}: {', '.join(toc_do)}")
        bat = [ct for ct in CONG_TAC if ts.get(ct)]
        if bat:
            print(f"{ten}: tắt {', '.join(CONG_TAC[ct].split(':')[0] for ct in bat)}"
                  + (f" ({_G['ghi_chu_env'][ten]})" if _G["ghi_chu_env"][ten] else ""))
    if any(mo_hinh_ca[ten].get("thoi_tiet_co_dinh") for ten in args.mo_hinh):
        ws, wd, hum, pr, tp = _G["mo"].weather_values_at(_G["tl"], 0.0)
        print(f"Thời tiết lúc phát cháy (dùng cho thoi_tiet_co_dinh): gió {ws:.2f} m/s từ {wd:.0f}°, "
              f"độ ẩm {hum:.0f}%, mưa {pr:.1f} mm, nhiệt độ {tp:.2f} °C")

    # ---------- 1. M0a: vòng tròn đồng diện tích (tất định, 1 lần mỗi ngưỡng) ----------
    dong_tat_ca = []
    m0a_mask = {}
    for ng in NGUONG:
        m = vong_tron_dong_dien_tich(_G["n_obs"][ng])
        m0a_mask[ng] = m
        dong_tat_ca.append({"mo_hinh": "M0a", "seed": 0, "tat_som": False, "nguong": ng,
                            "khung": "dong_dien_tich", "buoc": np.nan, "t_gio": np.nan,
                            **tinh_chi_so(m, _G["obs"][ng])})

    # ---------- 2. M0b, M1: chạy nhiều seed ----------
    seeds = list(range(args.seed_dau, args.seed_dau + args.seeds))
    viec = [(mh, sd) for mh in args.mo_hinh for sd in seeds]
    tich_luy = {(mh, kh): np.zeros(_G["GRID"], np.int32) for mh in args.mo_hinh for kh in ("tho", "dong_dien_tich")}
    dem_hop_le = {(mh, kh): 0 for mh in args.mo_hinh for kh in ("tho", "dong_dien_tich")}
    chuoi_dien_tich = {}
    luu_buoc_den = {mh: {} for mh in args.mo_hinh}
    thoi_gian = []

    def nhan(kq):
        dong, mat_na = danh_gia_mot_lan(kq)
        dong_tat_ca.extend(dong)
        for kh, m in mat_na.items():
            tich_luy[(kq["mo_hinh"], kh)] += m
            dem_hop_le[(kq["mo_hinh"], kh)] += 1
        chuoi_dien_tich[(kq["mo_hinh"], kq["seed"])] = kq["dien_tich"]
        if not args.khong_luu_thoi_gian_den:
            luu_buoc_den[kq["mo_hinh"]][kq["seed"]] = kq["buoc_den"]
        thoi_gian.append(kq["giay"])

    print(f"\n=== Chạy {len(viec)} lần ({', '.join(args.mo_hinh)} x {len(seeds)} seed), "
          f"{args.workers} tiến trình ===")
    t_bat_dau = time.time()
    if args.workers <= 1:
        for i, (mh, sd) in enumerate(viec, 1):
            nhan(mo_phong(mh, sd))
            if i % 10 == 0 or i == len(viec):
                print(f"  {i}/{len(viec)} lần, {time.time() - t_bat_dau:.0f} giây")
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_khoi_tao_worker,
                                 initargs=(cau_hinh,)) as ex:
            tuong_lai = [ex.submit(_mo_phong_worker, v) for v in viec]
            for i, f in enumerate(as_completed(tuong_lai), 1):
                nhan(f.result())
                if i % 10 == 0 or i == len(viec):
                    print(f"  {i}/{len(viec)} lần, {time.time() - t_bat_dau:.0f} giây")
    tong_giay = time.time() - t_bat_dau

    # ---------- 3. Bảng chỉ số từng lần chạy ----------
    df = pd.DataFrame(dong_tat_ca)
    df["thoi_diem"] = [
        (pd.Timestamp(args.t0) + pd.Timedelta(hours=float(t))).strftime("%Y-%m-%d %H:%M") if np.isfinite(t) else ""
        for t in df["t_gio"].astype(float)
    ]
    df = df.sort_values(["mo_hinh", "nguong", "khung", "seed"]).reset_index(drop=True)

    # ---------- 4. Điểm kỹ năng (chỉ số chuẩn hóa so với mô hình tham chiếu) ----------
    # Khung đồng diện tích: so với M0a (cùng diện tích) và với trung bình M0b.
    # Khung thô: chỉ so với trung bình M0b (M0a không có thời gian nên không có khung thô).
    tham_chieu_m0a = df[df.mo_hinh == "M0a"].set_index("nguong")
    for cs in CHI_SO_CHINH:
        df[f"ss_{cs}_vs_M0a"] = np.nan
        df[f"ss_{cs}_vs_M0b"] = np.nan
    if "M0b" in args.mo_hinh:
        tb_m0b = df[df.mo_hinh == "M0b"].groupby(["nguong", "khung"])[CHI_SO_CHINH].mean()
    for i, row in df.iterrows():
        if row.mo_hinh == "M0a":
            continue
        for cs in CHI_SO_CHINH:
            S = row[cs]
            if row.khung == "dong_dien_tich":
                ref = tham_chieu_m0a.loc[row.nguong, cs]
                df.at[i, f"ss_{cs}_vs_M0a"] = (S - ref) / (1 - ref)
            if "M0b" in args.mo_hinh and row.mo_hinh != "M0b":
                ref = tb_m0b.loc[(row.nguong, row.khung), cs]
                df.at[i, f"ss_{cs}_vs_M0b"] = (S - ref) / (1 - ref)
    xuat_csv(df, out / "chi_so_tung_lan.csv")

    # ---------- 5. Tổng hợp theo mô hình ----------
    cot_tk = ["sorensen", "jaccard", "kappa", "ti_le_dien_tich", "sai_so_dien_tich", "bo_sot", "du_thua",
              "t_gio", "dien_tich_ha", "dien_tich_ngoai_mien_ha", "huong_tam_do", "lech_huong_do",
              "khoang_cach_tam_m"] + [f"ss_{cs}_vs_{r}" for cs in CHI_SO_CHINH for r in ("M0a", "M0b")]
    tong = []
    for (mh, ng, kh), g in df.groupby(["mo_hinh", "nguong", "khung"]):
        for cs in cot_tk:
            tk = tom_tat(g[cs])
            if tk["n"]:
                tong.append({"mo_hinh": mh, "nguong": ng, "khung": kh, "chi_so": cs, **tk,
                             "so_lan_chay": len(g)})
    tong = pd.DataFrame(tong)
    xuat_csv(tong, out / "tong_hop.csv")

    # ---------- 6. So từng cặp M1 với M0b (cùng seed = cùng chuỗi số ngẫu nhiên) ----------
    cap = []
    for mh_so in [m for m in args.mo_hinh if m != "M0b" and "M0b" in args.mo_hinh]:
        for ng in NGUONG:
            for kh in ("tho", "dong_dien_tich"):
                a = df[(df.mo_hinh == mh_so) & (df.nguong == ng) & (df.khung == kh)].set_index("seed")
                b = df[(df.mo_hinh == "M0b") & (df.nguong == ng) & (df.khung == kh)].set_index("seed")
                chung = a.index.intersection(b.index)
                for cs in CHI_SO_CHINH:
                    d = (a.loc[chung, cs] - b.loc[chung, cs]).astype(float).dropna()
                    tk = tom_tat(d)
                    p = np.nan
                    if len(d) >= 6 and np.any(d != 0):
                        p = float(stats.wilcoxon(d).pvalue)
                    cap.append({"mo_hinh": mh_so, "so_voi": "M0b", "nguong": ng, "khung": kh, "chi_so": cs,
                                "so_cap": tk["n"], "chenh_tb": tk["tb"], "ktc95_duoi": tk["ktc95_duoi"],
                                "ktc95_tren": tk["ktc95_tren"],
                                "ti_le_lan_chay_hon_M0b": float((d > 0).mean()) if len(d) else np.nan,
                                "p_wilcoxon": p})
    cap = pd.DataFrame(cap)
    xuat_csv(cap, out / "so_sanh_cap_voi_M0b.csv")

    # ---------- 7. Hội tụ theo số lần chạy (Sørensen, ngưỡng chính) ----------
    hoi_tu = []
    for mh in args.mo_hinh:
        for kh in ("tho", "dong_dien_tich"):
            x = df[(df.mo_hinh == mh) & (df.nguong == NGUONG_CHINH) & (df.khung == kh)].sort_values("seed")
            x = x["sorensen"].astype(float).dropna().to_numpy()
            for n in range(2, len(x) + 1):
                tk = tom_tat(x[:n])
                hoi_tu.append({"mo_hinh": mh, "khung": kh, "n": n, "tb_cong_don": tk["tb"],
                               "nua_ktc95": (tk["ktc95_tren"] - tk["ktc95_duoi"]) / 2})
    hoi_tu = pd.DataFrame(hoi_tu)
    hoi_tu.to_csv(out / "hoi_tu_theo_so_lan_chay.csv", index=False, encoding="utf-8-sig")
    n_du = {}
    for (mh, kh), g in hoi_tu.groupby(["mo_hinh", "khung"]):
        g = g.sort_values("n")
        dat = g["nua_ktc95"].to_numpy() <= 0.01
        # n nhỏ nhất mà từ đó trở đi nửa KTC95 luôn <= 0,01
        idx = np.nonzero(~dat)[0]
        n_du[(mh, kh)] = int(g["n"].iloc[idx[-1] + 1]) if idx.size and idx[-1] + 1 < len(g) else (
            int(g["n"].iloc[0]) if not idx.size else None)

    # ---------- 8. Bảng chính cho báo cáo (ngưỡng chính) ----------
    def lay(mh, kh, cs, ng=NGUONG_CHINH):
        g = df[(df.mo_hinh == mh) & (df.nguong == ng) & (df.khung == kh)]
        return tom_tat(g[cs]) if len(g) else {"n": 0, "tb": np.nan}

    bang = []
    for mh in ["M0a"] + list(args.mo_hinh):
        dong = {"Mô hình": mh}
        for kh, nhan_kh in (("tho", "thô"), ("dong_dien_tich", "đồng DT")):
            if mh == "M0a" and kh == "tho":
                for cs in ("Diện tích (ha)", "Sørensen", "Jaccard", "Kappa"):
                    dong[f"{cs} ({nhan_kh})"] = "không áp dụng"
                continue
            dong[f"Diện tích (ha) ({nhan_kh})"] = dinh_dang(lay(mh, kh, "dien_tich_ha"), 1)
            dong[f"Sørensen ({nhan_kh})"] = dinh_dang(lay(mh, kh, "sorensen"))
            dong[f"Jaccard ({nhan_kh})"] = dinh_dang(lay(mh, kh, "jaccard"))
            dong[f"Kappa ({nhan_kh})"] = dinh_dang(lay(mh, kh, "kappa"))
        dong["Giờ đạt DT thật"] = "không áp dụng" if mh == "M0a" else dinh_dang(lay(mh, "dong_dien_tich", "t_gio"), 1)
        dong["Lệch hướng tâm (độ, đồng DT)"] = ("không áp dụng" if mh == "M0a"
                                                 else dinh_dang(lay(mh, "dong_dien_tich", "lech_huong_do"), 1))
        dong["SS Sørensen vs M0a (đồng DT)"] = "" if mh == "M0a" else dinh_dang(lay(mh, "dong_dien_tich", "ss_sorensen_vs_M0a"))
        dong["SS Sørensen vs M0b (đồng DT)"] = "" if mh in ("M0a", "M0b") else dinh_dang(lay(mh, "dong_dien_tich", "ss_sorensen_vs_M0b"))
        dong["Số lần chạy"] = 1 if mh == "M0a" else len(seeds)
        bang.append(dong)
    bang = pd.DataFrame(bang)
    bang.to_csv(out / "bang_chinh.csv", index=False, encoding="utf-8-sig")

    # Chỉ số của "bản đồ đồng thuận" (ô cháy trong >= 50% số lần chạy)
    tap_hop, P = [], {}
    for (mh, kh), dem in tich_luy.items():
        if dem_hop_le[(mh, kh)] == 0:
            continue
        P[(mh, kh)] = dem / dem_hop_le[(mh, kh)]
        dong_thuan = P[(mh, kh)] >= 0.5
        tap_hop.append({"mo_hinh": mh, "khung": kh, "nguong": NGUONG_CHINH, "so_lan_hop_le": dem_hop_le[(mh, kh)],
                        **tinh_chi_so(dong_thuan, _G["obs"][NGUONG_CHINH])})
    xuat_csv(pd.DataFrame(tap_hop), out / "chi_so_ban_do_dong_thuan.csv")

    # ---------- 9. Lưu bản đồ ----------
    np.savez_compressed(
        out / "ban_do_xac_suat_chay.npz",
        quan_sat=_G["obs"][NGUONG_CHINH], mien_danh_gia=_G["mien"],
        **{f"M0a_{ng}": m0a_mask[ng] for ng in NGUONG},
        **{f"P_{mh}_{kh}": p.astype(np.float32) for (mh, kh), p in P.items()},
    )
    if not args.khong_luu_thoi_gian_den:
        np.savez_compressed(
            out / "thoi_diem_chay_tung_lan.npz",
            buoc_gio=_G["buoc_gio"], t0=args.t0,
            **{f"{mh}_seed_{sd}": bd for mh, d in luu_buoc_den.items() for sd, bd in d.items()},
        )
    dt_rows = []
    for (mh, sd), dt in chuoi_dien_tich.items():
        for s, n in enumerate(dt):
            dt_rows.append({"mo_hinh": mh, "seed": sd, "buoc": s, "t_gio": s * _G["buoc_gio"],
                            "dien_tich_ha": n * _G["pixel_ha"]})
    pd.DataFrame(dt_rows).to_csv(out / "dien_tich_theo_thoi_gian.csv", index=False, encoding="utf-8-sig")

    # ---------- 10. Ghi cấu hình để tái lập ----------
    meta = {
        **cau_hinh, "seeds": seeds,
        "burn_duration": BURN_DURATION, "nguong": NGUONG, "nguong_chinh": NGUONG_CHINH,
        "o_phat_chay": [int(_G["r0"]), int(_G["c0"])],
        "buoc_so_tho": _G["buoc_ket_thuc"], "gio_so_tho": _G["buoc_ket_thuc"] * _G["buoc_gio"],
        "buoc_toi_da": _G["buoc_toi_da"],
        "sha256": {k: sha256_ngan(v) for k, v in cau_hinh.items() if k.startswith("file_")},
        "python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
        "may": platform.platform(), "tong_thoi_gian_giay": round(tong_giay, 1),
        "giay_moi_lan_tb": round(float(np.mean(thoi_gian)), 2) if thoi_gian else None,
        "so_lan_tat_som": int(df[(df.mo_hinh != "M0a") & (df.khung == "tho") & (df.nguong == NGUONG_CHINH)]["tat_som"].sum()),
        "n_du_cho_nua_ktc95_sorensen_0_01": {f"{mh}_{kh}": v for (mh, kh), v in n_du.items()},
    }
    with open(out / "cau_hinh_lan_chay.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # ---------- 11. In tóm tắt ----------
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(f"\nXong {len(viec)} lần chạy trong {tong_giay:.0f} giây.")
    print(f"\n=== Bảng chính (ngưỡng dNBR 0,{NGUONG_CHINH[1:]}; trung bình ± độ lệch chuẩn) ===")
    print(bang.T.to_string(header=False))
    if len(cap):
        print("\n=== So với M0b theo từng cặp seed (ngưỡng chính) ===")
        print(cap[cap.nguong == NGUONG_CHINH].round(4).to_string(index=False))
    print("\nSố lần chạy cần để nửa KTC95 của Sørensen <= 0,01:", meta["n_du_cho_nua_ktc95_sorensen_0_01"])
    print(f"Kết quả đã lưu trong {out.resolve()}")

    if not args.khong_ve_hinh:
        ve_hinh(out, df, P, m0a_mask, chuoi_dien_tich, hoi_tu, args)


# ==============================================================================
# HÌNH CHO BÁO CÁO
# ==============================================================================
MAU = {"M0a": "#257de0", "M0b": "#f47230", "M1": "#00b894"}   # thứ tự cố định, đã kiểm tra mù màu
MAU_THEM = ["#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647", "#257de0"]   # hết 8 màu thì lặp lại


def mau(mh):
    if mh not in MAU:
        MAU[mh] = MAU_THEM[(len(MAU) - 3) % len(MAU_THEM)]
    return MAU[mh]
MUC_CHINH, MUC_PHU, LUOI = "#191919", "#666666", "#e7e7e7"


def ve_hinh(out, df, P, m0a_mask, chuoi_dien_tich, hoi_tu, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource, ListedColormap

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": MUC_PHU,
                         "xtick.color": MUC_PHU, "ytick.color": MUC_PHU, "axes.titlecolor": MUC_CHINH,
                         "text.color": MUC_CHINH})
    obs = _G["obs"][NGUONG_CHINH]
    xanh = ListedColormap(["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
    xanh.set_under((1, 1, 1, 0))

    # ---- Hình 1: bản đồ ----
    vung = obs.copy()
    for p in P.values():
        vung |= p > 0
    r, c = np.nonzero(vung)
    r1, r2 = max(r.min() - 15, 0), min(r.max() + 16, _G["GRID"][0])
    c1, c2 = max(c.min() - 15, 0), min(c.max() + 16, _G["GRID"][1])
    ls = LightSource(azdeg=315, altdeg=45)
    nen = ls.hillshade(_G["env"]["elevation"], vert_exag=1.5, dx=_G["dx"], dy=_G["dy"])[r1:r2, c1:c2]
    o_ = obs[r1:r2, c1:c2]
    o_bien = o_ & binary_dilation(~o_, structure=np.ones((3, 3), bool))    # viền vùng cháy thật

    o_bang = [(f"Vùng cháy thật (dNBR 0,{NGUONG_CHINH[1:]})", obs.astype(float), "obs")]
    o_bang.append(("M0a: vòng tròn đồng diện tích", m0a_mask[NGUONG_CHINH].astype(float), "mask"))
    for mh in args.mo_hinh:
        if (mh, "dong_dien_tich") in P:
            o_bang.append((f"{mh}: xác suất cháy, đồng diện tích", P[(mh, "dong_dien_tich")], "p"))
    luc_tho = (pd.Timestamp(args.t0) + pd.Timedelta(hours=_G["buoc_ket_thuc"] * _G["buoc_gio"])).strftime("%H:%M %d/%m")
    for mh in args.mo_hinh:
        if (mh, "tho") in P:
            o_bang.append((f"{mh}: xác suất cháy lúc {luc_tho} (thô)", P[(mh, "tho")], "p"))
    ncol = 3
    nrow = int(np.ceil(len(o_bang) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.9 * nrow), constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    anh_p = None
    for ax, (tieu_de, arr, loai) in zip(axes, o_bang):
        ax.imshow(nen, cmap="gray", vmin=0, vmax=1.3, alpha=0.55, interpolation="nearest")
        a = arr[r1:r2, c1:c2]
        if loai == "obs":
            ax.imshow(np.where(a > 0, 1.0, np.nan), cmap=ListedColormap(["#666666"]), alpha=0.75,
                      interpolation="nearest")
        elif loai == "mask":
            ax.imshow(np.where(a > 0, 1.0, np.nan), cmap=ListedColormap([MAU["M0a"]]), alpha=0.7,
                      interpolation="nearest")
        else:
            anh_p = ax.imshow(np.where(a > 0, a, np.nan), cmap=xanh, vmin=0.0, vmax=1.0, interpolation="nearest")
        yy, xx = np.nonzero(o_bien)
        ax.scatter(xx, yy, s=0.6, c=MUC_CHINH, marker="s", linewidths=0)
        ax.plot(_G["c0"] - c1, _G["r0"] - r1, marker="*", ms=11, color="#ec4647", mec="white", mew=0.8)
        ax.set_title(tieu_de, fontsize=9.5)
        ax.set_xticks([]); ax.set_yticks([])
    for ax in axes[len(o_bang):]:
        ax.axis("off")
    if anh_p is not None:
        cb = fig.colorbar(anh_p, ax=axes.tolist(), shrink=0.6, label="Tỷ lệ số lần chạy mà ô bị cháy")
        cb.outline.set_edgecolor("#c2c2c2")
    fig.suptitle(f"Viền đen: vùng cháy thật (dNBR 0,{NGUONG_CHINH[1:]}). Sao đỏ: điểm phát cháy. Bắc ở phía trên. "
                 f"Mỗi ô lưới khoảng 30 m. {len(set(df[df.mo_hinh != 'M0a'].seed))} lần chạy mỗi mô hình CA.",
                 fontsize=9, color=MUC_PHU)
    fig.savefig(out / "hinh_1_ban_do.png", dpi=200)
    plt.close(fig)

    # ---- Hình 2: diện tích theo thời gian ----
    fig, ax = plt.subplots(figsize=(8.5, 4.2), constrained_layout=True)
    t0 = pd.Timestamp(args.t0)
    gio_max = 0
    for mh in args.mo_hinh:
        chuoi = [v for (m, s), v in chuoi_dien_tich.items() if m == mh]
        L = max(len(v) for v in chuoi)
        M = np.array([np.pad(v, (0, L - len(v)), mode="edge") for v in chuoi]) * _G["pixel_ha"]
        t = np.arange(L) * _G["buoc_gio"]
        gio_max = max(gio_max, t[-1])
        ax.fill_between(t, np.percentile(M, 5, axis=0), np.percentile(M, 95, axis=0), color=mau(mh), alpha=0.18,
                        linewidth=0)
        ax.plot(t, np.median(M, axis=0), color=mau(mh), lw=2, label=f"{mh} (trung vị, dải 5–95%)")
        if len(args.mo_hinh) <= 4:                   # nhiều mô hình thì nhãn cuối đường chồng nhau; xem chú giải
            ax.annotate(mh, (t[-1], np.median(M, axis=0)[-1]), xytext=(4, 0), textcoords="offset points",
                        color=MUC_CHINH, va="center", fontsize=9)
    # tô đêm 18:00-06:00
    ngay = pd.Timestamp(t0.date())
    while (ngay - t0).total_seconds() / 3600 < gio_max:
        a = (ngay + pd.Timedelta(hours=18) - t0).total_seconds() / 3600
        b = (ngay + pd.Timedelta(hours=30) - t0).total_seconds() / 3600
        ax.axvspan(max(a, 0), min(b, gio_max), color="#efefef", zorder=0, linewidth=0)
        ngay += pd.Timedelta(days=1)
    for ng, kieu, x_nhan, lech in zip(NGUONG, (":", "--", "-."), (0.5, 12.0, 0.5), (3, 3, -10)):
        A = _G["n_obs"][ng] * _G["pixel_ha"]
        ax.axhline(A, color=MUC_PHU, lw=1, ls=kieu)
        ax.annotate(f"thật, dNBR 0,{ng[1:]}: {A:.0f} ha", (x_nhan, A), xytext=(0, lech), textcoords="offset points",
                    color=MUC_PHU, fontsize=8)
    ax.axvline(_G["gio_ket_thuc"], color=MUC_CHINH, lw=1)
    ax.annotate("điểm VIIRS cuối cùng\n01:34 22/2", (_G["gio_ket_thuc"], ax.get_ylim()[1] * 0.97), xytext=(-4, 0),
                textcoords="offset points", fontsize=8, color=MUC_CHINH, va="top", ha="right")
    ax.set_xlabel("Giờ kể từ 12:53 ngày 19/2/2024 (nền xám: ban đêm 18:00–06:00)")
    ax.set_ylabel("Diện tích đã cháy (ha)")
    ax.grid(axis="y", color=LUOI, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    ax.set_xlim(0, gio_max)
    fig.savefig(out / "hinh_2_dien_tich_theo_thoi_gian.png", dpi=200)
    plt.close(fig)

    # ---- Hình 3: hội tụ theo số lần chạy ----
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
    for ax, (kh, ten) in zip(axes, (("tho", "Khung thô (lúc vụ cháy kết thúc)"),
                                    ("dong_dien_tich", "Khung đồng diện tích"))):
        for mh in args.mo_hinh:
            g = hoi_tu[(hoi_tu.mo_hinh == mh) & (hoi_tu.khung == kh)]
            if not len(g):
                continue
            ax.fill_between(g.n, g.tb_cong_don - g.nua_ktc95, g.tb_cong_don + g.nua_ktc95, color=mau(mh),
                            alpha=0.18, linewidth=0)
            ax.plot(g.n, g.tb_cong_don, color=mau(mh), lw=2, label=mh)
        ax.set_title(ten, fontsize=9.5)
        ax.set_xlabel("Số lần chạy")
        ax.grid(axis="y", color=LUOI, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Sørensen trung bình cộng dồn\n(dải: khoảng tin cậy 95%)")
    axes[0].legend(frameon=False)
    fig.savefig(out / "hinh_3_hoi_tu.png", dpi=200)
    plt.close(fig)

    # ---- Hình 4: phân bố chỉ số ----
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), constrained_layout=True, sharey="col")
    for i, (kh, ten_kh) in enumerate((("tho", "thô"), ("dong_dien_tich", "đồng diện tích"))):
        for j, (cs, ten_cs) in enumerate((("sorensen", "Sørensen"), ("jaccard", "Jaccard"), ("kappa", "Kappa"))):
            ax = axes[i, j]
            du_lieu, nhan = [], []
            for mh in args.mo_hinh:
                x = df[(df.mo_hinh == mh) & (df.nguong == NGUONG_CHINH) & (df.khung == kh)][cs].dropna()
                du_lieu.append(x.to_numpy()); nhan.append(mh)
            bp = ax.boxplot(du_lieu, widths=0.5, patch_artist=True, showfliers=False,
                            medianprops={"color": MUC_CHINH, "lw": 1.5})
            ax.set_xticks(range(1, len(nhan) + 1))
            if len(nhan) <= 3:
                ax.set_xticklabels(nhan)
            else:                                    # nhiều mô hình: xoay nhãn cho khỏi chồng nhau
                ax.set_xticklabels(nhan, rotation=40, ha="right", fontsize=7.5)
            for patch, mh in zip(bp["boxes"], nhan):
                patch.set_facecolor(mau(mh)); patch.set_alpha(0.35); patch.set_edgecolor(mau(mh))
            rng = np.random.default_rng(0)
            for k_, (x, mh) in enumerate(zip(du_lieu, nhan), 1):
                ax.scatter(k_ + rng.uniform(-0.12, 0.12, len(x)), x, s=9, color=mau(mh), alpha=0.7, linewidths=0)
            ref = df[(df.mo_hinh == "M0a") & (df.nguong == NGUONG_CHINH)][cs]
            if len(ref) and kh == "dong_dien_tich":
                ax.axhline(float(ref.iloc[0]), color=MAU["M0a"], lw=1.5, ls="--")
                ax.annotate(f"M0a = {float(ref.iloc[0]):.3f}", (0.02, float(ref.iloc[0])), xycoords=("axes fraction", "data"),
                            xytext=(0, 3), textcoords="offset points", fontsize=8, color=MUC_CHINH)
            ax.set_title(f"{ten_cs}, khung {ten_kh}", fontsize=9.5)
            ax.grid(axis="y", color=LUOI, lw=0.6)
            ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Mỗi chấm là một lần chạy (dNBR 0,{NGUONG_CHINH[1:]}). Đường gạch xanh: mô hình tham chiếu M0a "
                 "(chỉ có ở khung đồng diện tích vì M0a không có thời gian).",
                 fontsize=9, color=MUC_PHU)
    fig.savefig(out / "hinh_4_phan_bo_chi_so.png", dpi=200)
    plt.close(fig)
    print("Đã vẽ 4 hình: hinh_1_ban_do.png, hinh_2_dien_tich_theo_thoi_gian.png, hinh_3_hoi_tu.png, "
          "hinh_4_phan_bo_chi_so.png")


if __name__ == "__main__":
    main()
