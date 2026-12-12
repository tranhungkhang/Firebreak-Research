"""
7_duong_bang_ch4.py - Mục 6 (CH4): tuyến đường băng của app có bao được vết cháy thật không,
và đổi mô hình (M1 có gió / M3 không gió) có làm đổi tuyến không.

4 phương án = 2 vụ cháy (Hoàng Liên 2024, Hương Thủy 2021) x 2 chế độ (M1, M3).

Cách làm:
  - Gọi ĐÚNG hàm run_full_simulation_and_mincut() của app (firebreak_hardened_r1_english.py).
    Script đọc mã nguồn app vào bộ nhớ, cắt bỏ phần giao diện Streamlit (từ dòng st.title trở đi),
    bỏ st.set_page_config và 2 dòng @st.cache_data. File app KHÔNG bị sửa.
  - Thêm 2 khóa vào kết quả trả về của hàm (partition_mask = vùng bên trong tuyến, planning_horizon_hours)
    để đo được; không đổi phép tính nào.
  - M1 = app nguyên bản (k_wind 0.085, k_wind_up 0.25, k_slope 0.035, p_base 0.24).
    M3 = đổi đúng 6 chỗ hệ số trong 2 hàm lan cháy của app (compute_continuous_fire_arrival_field,
    run_ca_step_vectorized): k_wind 0, k_wind_up 0, k_slope 0.039; p_base = 0.22 * exp(0.045 * V).
    App giữ thời tiết cố định nên exp(c1*V) là hằng số, gộp được vào p_base.
    Các quy tắc lập kế hoạch có dùng gió của app (đẩy vùng dự báo theo gió, vùng nguy hiểm) giữ nguyên ở cả 2 chế độ.
  - Đầu vào: như bảng 6.4 của tài liệu (bất định 0, không phải báo khói, bán kính 3, trễ 0, 36 giờ,
    840 người, tổ 20 người, cho phép bắn tàn lửa như mặc định app), nhưng truyền thẳng ô phát cháy thật và
    thời tiết nội suy đúng lúc phát cháy (thanh trượt của app có bước 5, script không bị giới hạn đó).
  - Lớp OSM: nếu data/osm_cache (trong research hoặc thư mục app) có sẵn file của khung này (do 1_MODULE.py lưu),
    script đưa đúng dữ liệu đó cho hàm OSM của app xử lý, để cùng dữ liệu với các mục trước. Nếu không có
    thì app tự tải từ Overpass như bình thường.
  - So tuyến với vết cháy dNBR thật (ngưỡng 0,10):
       mức A     : toàn bộ vết cháy nằm trong vùng tuyến bao, chỗ gần tuyến nhất cách >= X m (mặc định 90 m)
       mức B     : toàn bộ nằm trong vùng tuyến bao nhưng có chỗ cách tuyến < X m
       không đạt : có phần vết cháy nằm trên tuyến hoặc ngoài tuyến (ghi số ha và %)
    Khoảng cách đo từ tâm ô vết cháy đến tâm ô tuyến gần nhất.

Chạy (trong thư mục research, cạnh 1_MODULE.py; file app ở thư mục cha hoặc chỉ bằng --san-pham):
    python -X utf8 7_duong_bang_ch4.py
Kết quả ở thư mục ket_qua_ch4/: bang_ch4.csv, so_sanh_M1_M3.csv, hinh_ch4.png, mat_na_ch4.npz

Soạn với hỗ trợ của Claude (Anthropic).
"""
import argparse
import importlib.util
import json
import re
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd

THU_MUC = Path(__file__).resolve().parent

VU_CHAY = {
    "Hoàng Liên": dict(
        lat_c=22.240, lon_c=103.875,            # tâm ROI (giống 3_chay_nhieu_lan.py)
        lat_pc=22.24626, lon_pc=103.87037,      # điểm phát cháy = tâm 3 điểm VIIRS đầu
        t0="2024-02-19 12:53",
        thoi_tiet="thoi_tiet_hoang_lien.csv",
        vung_chay="vung_chay_luoi.npz",
        dem="data/dem", worldcover="data/worldcover",
    ),
    "Hương Thủy": dict(
        lat_c=16.390, lon_c=107.660,
        lat_pc=16.39297, lon_pc=107.65736,      # tâm các điểm VIIRS giờ đầu (0_diem_chay.py)
        t0="2021-06-28 12:13",
        thoi_tiet="huong_thuy/thoi_tiet_huong_thuy.csv",
        vung_chay="huong_thuy/vung_chay_luoi_huong_thuy.npz",
        dem="huong_thuy/data/dem", worldcover="huong_thuy/data/worldcover",
    ),
}

CHE_DO = {
    "M1": dict(k_wind=0.085, k_wind_up=0.25, k_slope=0.035, p_base=0.24, c1=0.0),
    "M3": dict(k_wind=0.0, k_wind_up=0.0, k_slope=0.039, p_base=0.22, c1=0.045),
}

DAU_VAO_APP = dict(
    uncertainty_px=0, is_smoke_report=False, initial_radius=3, preburn_hours=0.0,
    sim_hours=36, total_manpower=840, squad_size=20, allow_spotting=True,
)

NGUONG_SEO = "obs_010"   # vết cháy dNBR ngưỡng 0,10 (ngưỡng chính của đề tài)


# ==============================================================================
# TÌM FILE
# ==============================================================================
CHO_TIM = (THU_MUC, Path.cwd(), Path.cwd() / "research", THU_MUC.parent)   # research trước, rồi thư mục app


def tim(ten, bat_buoc=True):
    for goc in CHO_TIM:
        p = goc / ten
        if p.exists():
            return p
    if bat_buoc:
        raise SystemExit(f"Không tìm thấy {ten} (đã tìm cạnh script, thư mục hiện tại, ./research và thư mục cha).")
    return None


def tim_san_pham(chi_dinh):
    if chi_dinh:
        return Path(chi_dinh)
    ten = "firebreak_hardened_r1_english.py"
    for goc in (THU_MUC.parent, THU_MUC, Path.cwd(), Path.cwd().parent):
        if (goc / ten).exists():
            return goc / ten
    raise SystemExit(f"Không tìm thấy {ten}. Chỉ đường dẫn bằng --san-pham.")


def nap_module(duong_dan):
    spec = importlib.util.spec_from_file_location("mo_hinh_ca_1", duong_dan)
    mo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mo)
    return mo


# ==============================================================================
# NẠP APP VÀO BỘ NHỚ (KHÔNG SỬA FILE)
# ==============================================================================
def thay(src, cu, moi, so_lan):
    n = src.count(cu)
    if n != so_lan:
        raise SystemExit(f"Mã nguồn app khác bản đã kiểm tra: '{cu}' xuất hiện {n} lần, cần {so_lan}.")
    return src.replace(cu, moi)


def nap_san_pham(duong_dan, he_so):
    src = Path(duong_dan).read_text(encoding="utf-8")
    src = src[:src.index("\nst.title(")]                       # bỏ toàn bộ giao diện
    src, n1 = re.subn(r"^st\.set_page_config\(.*?^\)\n", "", src, flags=re.M | re.S)
    src, n2 = re.subn(r"^@st\.cache_data\(.*\)\n", "", src, flags=re.M)
    if (n1, n2) != (1, 2):
        raise SystemExit("Mã nguồn app khác bản đã kiểm tra (set_page_config / cache_data).")
    src = thay(src, '        "firebreak_mask": best_firebreak,\n',
               '        "firebreak_mask": best_firebreak,\n'
               '        "partition_mask": best_partition,\n'
               '        "planning_horizon_hours": planning_horizon_hours,\n', 1)
    # 6 chỗ hệ số (dòng 1204, 1209, 1211, 1357, 1362, 1364 của app). Với M1 thay bằng đúng giá trị cũ.
    src = thay(src, "np.exp(0.035 * np.clip(local_slope_deg",
               f"np.exp({he_so['k_slope']!r} * np.clip(local_slope_deg", 1)
    src = thay(src, "np.exp(0.035 * local_slope_deg)", f"np.exp({he_so['k_slope']!r} * local_slope_deg)", 1)
    src = thay(src, "np.exp(0.085 * wind_speed * cos_wind)", f"np.exp({he_so['k_wind']!r} * wind_speed * cos_wind)", 2)
    src = thay(src, "np.exp(0.25 * wind_speed * cos_wind)", f"np.exp({he_so['k_wind_up']!r} * wind_speed * cos_wind)", 2)
    ns = {"__name__": "app_firebreak", "__file__": str(Path(duong_dan).resolve())}
    exec(compile(src, str(duong_dan), "exec"), ns)
    return ns


class _TraLoiOSM:
    """Giả một câu trả lời HTTP 200 chứa dữ liệu Overpass đã lưu."""
    status_code = 200

    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        return None

    def json(self):
        return self._data


def gan_osm_cache(ns, cac_thu_muc_cache):
    """Nếu có file OSM đã lưu của khung này thì đưa cho hàm OSM của app xử lý, không tải lại."""
    goc = ns["fetch_api_osm_landscape"]

    def boc(lat_center, lon_center):
        south, north = lat_center - ns["LAT_SPAN_DEG"] / 2.0, lat_center + ns["LAT_SPAN_DEG"] / 2.0
        west, east = lon_center - ns["LON_SPAN_DEG"] / 2.0, lon_center + ns["LON_SPAN_DEG"] / 2.0
        ten = f"osm_{south:.4f}_{west:.4f}_{north:.4f}_{east:.4f}.json"
        f = next((Path(d) / ten for d in cac_thu_muc_cache if (Path(d) / ten).exists()), None)
        if f is None:
            return goc(lat_center, lon_center)
        luu = json.loads(f.read_text(encoding="utf-8"))
        that = ns["requests"]
        ns["requests"] = types.SimpleNamespace(post=lambda *a, **k: _TraLoiOSM(luu["response"]))
        try:
            kq = list(goc(lat_center, lon_center))
        finally:
            ns["requests"] = that
        kq[6] = f"bộ nhớ đệm OSM của research ({f.name}, tải {luu.get('fetched', '?')})"
        return tuple(kq)

    ns["fetch_api_osm_landscape"] = boc


# ==============================================================================
# ĐO TUYẾN SO VỚI VẾT CHÁY THẬT
# ==============================================================================
def do_tuyen(kq, env, seo, vung_dem_m):
    from scipy.ndimage import distance_transform_edt
    tuyen = np.asarray(kq["firebreak_mask"], bool)
    trong = np.asarray(kq["partition_mask"], bool)
    ha = float(env["pixel_area_ha"])
    ngoai = seo & ~trong                          # trên tuyến hoặc ngoài tuyến
    if tuyen.any():
        kc = distance_transform_edt(~tuyen, sampling=(float(env["dy_m"]), float(env["dx_m"])))
        seo_trong = seo & trong
        kc_min = float(kc[seo_trong].min()) if seo_trong.any() else float("nan")
    else:
        kc_min = float("nan")
    if not tuyen.any():
        muc = "không có tuyến"
    elif ngoai.any():
        muc = "không đạt"
    else:
        muc = "A" if kc_min >= vung_dem_m else "B"
    return dict(
        dien_tich_seo_ha=round(float(seo.sum()) * ha, 1),
        seo_ngoai_tuyen_ha=round(float(ngoai.sum()) * ha, 1),
        seo_ngoai_tuyen_pct=round(100.0 * float(ngoai.sum()) / max(1, int(seo.sum())), 1),
        kc_seo_den_tuyen_min_m=round(kc_min, 0),
        muc=muc,
        dien_tich_trong_tuyen_ha=round(float(trong.sum()) * ha, 1),
    )


# ==============================================================================
# HÌNH
# ==============================================================================
def ve_hinh(ket_qua, duong_dan):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource, ListedColormap
    import matplotlib.patches as mpatches
    from matplotlib.lines import Line2D

    vu_list = list(VU_CHAY)
    cd_list = list(CHE_DO)
    fig, axes = plt.subplots(len(vu_list), len(cd_list), figsize=(11, 10.5), squeeze=False)
    ls = LightSource(azdeg=315, altdeg=45)
    for i, vu in enumerate(vu_list):
        mats = [ket_qua[(vu, cd)] for cd in cd_list]
        env = mats[0]["env"]
        seo = mats[0]["seo"]
        r0, c0 = mats[0]["o_phat_chay"]
        gop = seo.copy()
        for m in mats:
            gop |= m["tuyen"]
        rr, cc = np.nonzero(gop)
        le = 15
        r1, r2 = max(0, rr.min() - le), min(gop.shape[0] - 1, rr.max() + le)
        c1, c2 = max(0, cc.min() - le), min(gop.shape[1] - 1, cc.max() + le)
        dy, dx = float(env["dy_m"]) / 1000.0, float(env["dx_m"]) / 1000.0
        ext = [(c1 - 0.5 - c0) * dx, (c2 + 0.5 - c0) * dx, -(r2 + 0.5 - r0) * dy, -(r1 - 0.5 - r0) * dy]
        nen = ls.hillshade(np.asarray(env["elevation"], float), vert_exag=2, dx=float(env["dx_m"]), dy=float(env["dy_m"]))
        for j, cd in enumerate(cd_list):
            m = ket_qua[(vu, cd)]
            ax = axes[i, j]
            ax.imshow(nen[r1:r2 + 1, c1:c2 + 1], cmap="gray", vmin=0, vmax=1, extent=ext, alpha=0.55)
            ax.imshow(np.ma.masked_where(~m["trong"][r1:r2 + 1, c1:c2 + 1], np.ones((r2 - r1 + 1, c2 - c1 + 1))),
                      cmap=ListedColormap(["#4a90c2"]), alpha=0.25, extent=ext, interpolation="nearest")
            ax.imshow(np.ma.masked_where(~seo[r1:r2 + 1, c1:c2 + 1], np.ones((r2 - r1 + 1, c2 - c1 + 1))),
                      cmap=ListedColormap(["#d9583b"]), alpha=0.85, extent=ext, interpolation="nearest")
            ax.imshow(np.ma.masked_where(~m["tuyen"][r1:r2 + 1, c1:c2 + 1], np.ones((r2 - r1 + 1, c2 - c1 + 1))),
                      cmap=ListedColormap(["#111111"]), extent=ext, interpolation="nearest")
            ax.plot(0, 0, marker="*", ms=14, mfc="white", mec="black", mew=1.2, ls="none")
            d = m["dong"]
            tieu_de = f"{vu} – {cd}: {'mức ' + d['muc'] if d['muc'] in ('A', 'B') else d['muc']}"
            phu = (f"ngoài tuyến {d['seo_ngoai_tuyen_ha']} ha ({d['seo_ngoai_tuyen_pct']}%); "
                   f"tuyến 2D {d['chieu_dai_2d_km']} km; {d['gio_cong']} giờ công")
            ax.set_title(tieu_de + "\n" + phu, fontsize=9.5)
            ax.set_xlabel("km theo hướng đông (gốc = điểm phát cháy)", fontsize=8)
            ax.set_ylabel("km theo hướng bắc", fontsize=8)
            ax.tick_params(labelsize=7)
    chu_giai = [
        mpatches.Patch(color="#d9583b", alpha=0.85, label="vết cháy thật (dNBR ≥ 0,10)"),
        mpatches.Patch(color="#4a90c2", alpha=0.25, label="vùng bên trong tuyến"),
        mpatches.Patch(color="#111111", label="tuyến đường băng của app"),
        Line2D([], [], marker="*", ms=12, mfc="white", mec="black", ls="none", label="điểm phát cháy"),
    ]
    fig.legend(handles=chu_giai, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle("Tuyến đường băng app lập (36 giờ, 840 người) so với vết cháy thật", fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(duong_dan, dpi=150)
    plt.close(fig)


# ==============================================================================
# CHẠY
# ==============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--san-pham", default=None, help="đường dẫn firebreak_hardened_r1_english.py")
    ap.add_argument("--vung-dem-m", type=float, default=90.0, help="X: khoảng cách tối thiểu cho mức A (m)")
    ap.add_argument("--out", default="ket_qua_ch4")
    args = ap.parse_args()

    file_app = tim_san_pham(args.san_pham)
    mo = nap_module(tim("1_MODULE.py"))
    print("App:", file_app)
    san_pham = {cd: nap_san_pham(file_app, hs) for cd, hs in CHE_DO.items()}

    thu_muc_cache = [goc / "data" / "osm_cache" for goc in CHO_TIM]
    env_chung = {}
    for ns in san_pham.values():
        gan_osm_cache(ns, thu_muc_cache)
        goc = ns["fetch_and_build_api_environment"]

        def env_mot_lan(lat_center, lon_center, _goc=goc, _ns=ns):
            # cùng một env (DEM, lớp phủ, OSM) cho M1 và M3 của cùng vụ cháy
            khoa = (round(float(lat_center), 6), round(float(lon_center), 6))
            if khoa not in env_chung:
                env_chung[khoa] = _goc(lat_center, lon_center)
            return env_chung[khoa]

        ns["fetch_and_build_api_environment"] = env_mot_lan

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dong_list, ket_qua, mat_na = [], {}, {}
    for vu, v in VU_CHAY.items():
        r0, c0 = mo.latlon_to_grid_rc(v["lat_pc"], v["lon_pc"], v["lat_c"], v["lon_c"])
        tl = mo.timeline_from_csv(tim(v["thoi_tiet"]), v["t0"])
        V, huong, rh, mua, nhiet = mo.weather_values_at(tl, 0.0)
        seo = np.load(tim(v["vung_chay"]))[NGUONG_SEO].astype(bool)
        for cd, hs in CHE_DO.items():
            ns = san_pham[cd]
            ns["LOCAL_DEM_DIR"] = tim(v["dem"])
            ns["LOCAL_WORLDCOVER_DIR"] = tim(v["worldcover"])
            p_dung = hs["p_base"] * float(np.exp(hs["c1"] * V))
            print(f"\n{vu} – {cd}: ô phát cháy ({r0}, {c0}); gió {V:.2f} m/s từ {huong:.0f}°, "
                  f"ẩm {rh:.0f}%, {nhiet:.1f} °C, mưa {mua}; p_base dùng {p_dung:.4f}")
            t = time.time()
            kq = ns["run_full_simulation_and_mincut"](
                lat_center=v["lat_c"], lon_center=v["lon_c"], ign_row=r0, ign_col=c0,
                wind_speed=V, wind_deg=huong, humidity=rh, prcp=mua, temp=nhiet, p_base=p_dung,
                **DAU_VAO_APP,
            )
            env = ns["fetch_and_build_api_environment"](v["lat_c"], v["lon_c"])
            fm = kq["final_metrics"]
            dong = dict(
                vu_chay=vu, che_do=cd, k_wind=hs["k_wind"], k_wind_up=hs["k_wind_up"], k_slope=hs["k_slope"],
                p_base_dung=round(p_dung, 4), gio_m_s=round(V, 2), huong_gio_tu=round(huong, 0),
                do_am=round(rh, 1), nhiet_do=round(nhiet, 1), mua=mua,
                o_phat_chay=f"{r0},{c0}", goc_lua_app=f"{kq['est_origin'][0]},{kq['est_origin'][1]}",
                app_chap_nhan=bool(kq["accepted"]),
                trang_thai_rang_buoc=fm.get("Trạng thái Ràng buộc"),
                kiem_dinh_to_po=fm.get("Kiểm định Tô-pô"),
                vung_dem_px=fm.get("Buffer (px)"),
                chieu_dai_2d_km=fm.get("Chiều dài 2D Phẳng (km)"),
                chieu_dai_3d_km=fm.get("Chiều dài 3D Mặt dốc (km)"),
                pixel_thi_cong_moi=fm.get("Pixel thi công mới"),
                gio_cong=fm.get("Khối lượng (Giờ công)"),
                tg_tiep_can_p90_h=fm.get("TG tiếp cận P90 (giờ)"),
                tg_dao_h=fm.get("TG Đào theo Độ dốc (giờ)"),
                tg_lua_cham_h=fm.get("TG Lửa chạm (giờ)"),
                gio_ke_hoach_h=round(float(kq["planning_horizon_hours"]), 2),
                app_chay_khong_chan_36h_ha=round(float(kq["uncontrolled_burned_area_ha"]), 1),
                o_lua_vuot_tuyen_app=int(kq["breach_pixels"]),
            )
            dong.update(do_tuyen(kq, env, seo, args.vung_dem_m))
            dong["thoi_gian_chay_s"] = round(time.time() - t, 1)
            dong_list.append(dong)
            print(f"  app: {dong['trang_thai_rang_buoc']}; tuyến 2D {dong['chieu_dai_2d_km']} km, "
                  f"{dong['gio_cong']} giờ công; trong tuyến {dong['dien_tich_trong_tuyen_ha']} ha")
            print(f"  vết cháy thật {dong['dien_tich_seo_ha']} ha: ngoài tuyến {dong['seo_ngoai_tuyen_ha']} ha "
                  f"({dong['seo_ngoai_tuyen_pct']}%), gần tuyến nhất {dong['kc_seo_den_tuyen_min_m']} m -> {dong['muc']}")
            ket_qua[(vu, cd)] = dict(dong=dong, env=env, seo=seo, o_phat_chay=(r0, c0),
                                    tuyen=np.asarray(kq["firebreak_mask"], bool),
                                    trong=np.asarray(kq["partition_mask"], bool))
            khoa = f"{'HL' if vu == 'Hoàng Liên' else 'HT'}_{cd}"
            mat_na[f"{khoa}_tuyen"] = ket_qua[(vu, cd)]["tuyen"]
            mat_na[f"{khoa}_trong"] = ket_qua[(vu, cd)]["trong"]
            mat_na[f"{khoa}_seo"] = seo
            del kq

    bang = pd.DataFrame(dong_list)
    bang.to_csv(out / "bang_ch4.csv", index=False, encoding="utf-8-sig")

    # Đổi mô hình có làm đổi tuyến không
    ss = []
    for vu in VU_CHAY:
        a, b = ket_qua[(vu, "M1")], ket_qua[(vu, "M3")]
        giao = int((a["trong"] & b["trong"]).sum())
        hop = int((a["trong"] | b["trong"]).sum())
        ss.append(dict(
            vu_chay=vu,
            trong_tuyen_M1_ha=a["dong"]["dien_tich_trong_tuyen_ha"],
            trong_tuyen_M3_ha=b["dong"]["dien_tich_trong_tuyen_ha"],
            jaccard_vung_trong_tuyen=round(giao / hop, 3) if hop else float("nan"),
            tuyen_2d_M1_km=a["dong"]["chieu_dai_2d_km"], tuyen_2d_M3_km=b["dong"]["chieu_dai_2d_km"],
            gio_cong_M1=a["dong"]["gio_cong"], gio_cong_M3=b["dong"]["gio_cong"],
            muc_M1=a["dong"]["muc"], muc_M3=b["dong"]["muc"],
        ))
    so_sanh = pd.DataFrame(ss)
    so_sanh.to_csv(out / "so_sanh_M1_M3.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(out / "mat_na_ch4.npz", **mat_na)
    ve_hinh(ket_qua, out / "hinh_ch4.png")

    pd.set_option("display.width", 200)
    print("\n=== Bảng chính (ket_qua_ch4/bang_ch4.csv) ===")
    print(bang[["vu_chay", "che_do", "trang_thai_rang_buoc", "chieu_dai_2d_km", "gio_cong",
                "dien_tich_trong_tuyen_ha", "seo_ngoai_tuyen_ha", "seo_ngoai_tuyen_pct",
                "kc_seo_den_tuyen_min_m", "muc"]].to_string(index=False))
    print("\n=== M1 so với M3 (ket_qua_ch4/so_sanh_M1_M3.csv) ===")
    print(so_sanh.to_string(index=False))
    for vu in VU_CHAY:
        e = ket_qua[(vu, "M1")]["env"]
        print(f"{vu}: DEM = {e['dem_source']} | lớp phủ = {e['landcover_source']} | OSM = {e['mirror_used']}")


if __name__ == "__main__":
    main()
