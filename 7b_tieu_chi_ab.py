"""
7b_tieu_chi_ab.py - Mục 6 (CH4), 2 tiêu chí thay cho "vết cháy cuối nằm trong tuyến".
Chỉ đọc kết quả của 7_duong_bang_ch4.py (ket_qua_ch4/bang_ch4.csv, mat_na_ch4.npz) và các điểm VIIRS; không chạy lại app.

(a) Lửa thật có vượt chỗ đặt tuyến trước khi tuyến làm xong không?
    - Thời điểm xong tuyến theo app = TG tiếp cận P90 + TG đào (cột tg_tiep_can_p90_h + tg_dao_h).
    - Lấy các điểm VIIRS (bỏ MODIS) phát hiện từ lúc phát cháy đến lúc xong tuyến, xem có nằm trong tuyến không.
    - Một điểm VIIRS là tâm của một ô ảnh rộng khoảng 0,4-0,7 km (cột scan, track); lửa có thể ở bất kỳ đâu trong ô.
      Vì vậy điểm cách tuyến không quá nửa ô ảnh (cả 2 phía) ghi là "sát tuyến" = không kết luận được.
      "ngoài" = tâm điểm nằm ngoài tuyến xa hơn nửa ô ảnh (chắc chắn lửa đã ở ngoài tuyến).
    - Kết luận (a): "không đạt" nếu có điểm "ngoài"; "không chắc" nếu không có điểm "ngoài" nhưng có điểm "sát tuyến";
      "đạt" nếu mọi điểm đều "trong".
    - Thêm: lượt VIIRS đầu tiên có điểm "ngoài" và lượt ngay trước nó. Lửa thật (khi không có tuyến) vượt vị trí
      tuyến ở đâu đó giữa 2 lượt này. Đặt cạnh "TG Lửa chạm" của app để so.
(b) Tuyến có đặt đúng đường lửa đi không?
    - Ô tuyến "nằm trên đường lửa thật" nếu vết cháy thật (dNBR 0,10) phủ ô đó hoặc 1 ô kề nó (8 hướng).
    - Tỉ lệ tính theo số ô tuyến; km = tỉ lệ x chiều dài 2D của app (gần đúng).
    - Ô tuyến gồm cả đoạn đường có sẵn mà app dùng làm tuyến.

Chạy (trong thư mục research, sau khi đã chạy 7_duong_bang_ch4.py):
    python -X utf8 7b_tieu_chi_ab.py
Kết quả thêm vào ket_qua_ch4/: tieu_chi_ab.csv, diem_viirs_ab.csv, hinh_ab.png

Soạn với hỗ trợ của Claude (Anthropic).
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, distance_transform_edt

THU_MUC = Path(__file__).resolve().parent
CHO_TIM = (THU_MUC, Path.cwd(), Path.cwd() / "research", THU_MUC.parent)

VU_CHAY = {
    "HL": dict(ten="Hoàng Liên", lat_c=22.240, lon_c=103.875, lat_pc=22.24626, lon_pc=103.87037,
               t0="2024-02-19 12:53", diem="diem_chay_sach.csv"),
    "HT": dict(ten="Hương Thủy", lat_c=16.390, lon_c=107.660, lat_pc=16.39297, lon_pc=107.65736,
               t0="2021-06-28 12:13", diem="huong_thuy/diem_chay_huong_thuy.csv"),
}
CHE_DO = ["M1", "M3"]
STRUCT_8 = np.ones((3, 3), dtype=bool)


def tim(ten):
    for goc in CHO_TIM:
        if (goc / ten).exists():
            return goc / ten
    raise SystemExit(f"Không tìm thấy {ten} (đã tìm cạnh script, thư mục hiện tại, ./research và thư mục cha).")


def nap_module(duong_dan):
    spec = importlib.util.spec_from_file_location("mo_hinh_ca_1", duong_dan)
    mo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mo)
    return mo


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="ket_qua_ch4", help="thư mục kết quả của 7_duong_bang_ch4.py")
    args = ap.parse_args()
    out = Path(args.out)

    mo = nap_module(tim("1_MODULE.py"))
    bang = pd.read_csv(out / "bang_ch4.csv", encoding="utf-8-sig")
    mn = np.load(out / "mat_na_ch4.npz")

    tong, tung_diem, hinh = [], [], {}
    for k, v in VU_CHAY.items():
        dy, dx, _ = mo.compute_projected_pixel_scales(v["lat_c"])
        d = pd.read_csv(tim(v["diem"]), parse_dates=["time_vn"])
        d = d[d["sensor"] == "VIIRS"].copy()
        d["gio_sau_phat_chay"] = (d["time_vn"] - pd.Timestamp(v["t0"])).dt.total_seconds() / 3600.0
        rc = [mo.latlon_to_grid_rc(la, lo, v["lat_c"], v["lon_c"]) for la, lo in zip(d["latitude"], d["longitude"])]
        d["hang"] = [r for r, _ in rc]
        d["cot"] = [c for _, c in rc]
        d["nua_o_anh_m"] = 1000.0 * d[["scan", "track"]].max(axis=1) / 2.0
        r0, c0 = mo.latlon_to_grid_rc(v["lat_pc"], v["lon_pc"], v["lat_c"], v["lon_c"])

        for cd in CHE_DO:
            tuyen = mn[f"{k}_{cd}_tuyen"].astype(bool)
            trong = mn[f"{k}_{cd}_trong"].astype(bool)
            seo = mn[f"{k}_{cd}_seo"].astype(bool)
            dong_app = bang[(bang["vu_chay"] == v["ten"]) & (bang["che_do"] == cd)].iloc[0]
            t_xong = float(dong_app["tg_tiep_can_p90_h"]) + float(dong_app["tg_dao_h"])
            t_cham = pd.to_numeric(dong_app["tg_lua_cham_h"], errors="coerce")

            # (a) khoảng cách có dấu từ tâm điểm VIIRS đến tuyến: + trong tuyến, 0 trên tuyến, - ngoài tuyến
            kc = distance_transform_edt(~tuyen, sampling=(dy, dx))
            e = d.copy()
            e["vu_chay"], e["che_do"] = v["ten"], cd
            e["kc_den_tuyen_m"] = [
                (kc[r, c] if trong[r, c] else (0.0 if tuyen[r, c] else -kc[r, c]))
                if (0 <= r < tuyen.shape[0] and 0 <= c < tuyen.shape[1]) else np.nan
                for r, c in zip(e["hang"], e["cot"])
            ]
            e["vi_tri"] = np.where(e["kc_den_tuyen_m"] > e["nua_o_anh_m"], "trong",
                                   np.where(e["kc_den_tuyen_m"] < -e["nua_o_anh_m"], "ngoài", "sát tuyến"))
            e["truoc_khi_xong_tuyen"] = e["gio_sau_phat_chay"] <= t_xong + 1e-9
            tung_diem.append(e)

            som = e[e["truoc_khi_xong_tuyen"]]
            n_ngoai = int((som["vi_tri"] == "ngoài").sum())
            n_sat = int((som["vi_tri"] == "sát tuyến").sum())
            ket_qua_a = "không đạt" if n_ngoai else ("không chắc" if n_sat else "đạt")

            # lượt đầu tiên có điểm "ngoài" và lượt ngay trước nó
            luot = e.groupby("time_vn").agg(h=("gio_sau_phat_chay", "first"),
                                            ngoai=("vi_tri", lambda s: int((s == "ngoài").sum()))).sort_values("h")
            co_ngoai = luot[luot["ngoai"] > 0]
            h_dau_ngoai = float(co_ngoai["h"].iloc[0]) if len(co_ngoai) else np.nan
            truoc = luot[luot["h"] < h_dau_ngoai]
            h_truoc = float(truoc["h"].iloc[-1]) if len(truoc) else np.nan

            # (b) ô tuyến nằm trên đường lửa thật
            tren_duong = tuyen & binary_dilation(seo, structure=STRUCT_8, iterations=1)
            pct = 100.0 * float(tren_duong.sum()) / max(1, int(tuyen.sum()))
            km = float(dong_app["chieu_dai_2d_km"])

            tong.append(dict(
                vu_chay=v["ten"], che_do=cd,
                tg_xong_tuyen_h=round(t_xong, 2), tg_lua_cham_app_h=t_cham,
                a_so_diem_truoc_khi_xong=len(som), a_trong=int((som["vi_tri"] == "trong").sum()),
                a_sat_tuyen=n_sat, a_ngoai=n_ngoai,
                a_ket_qua=ket_qua_a,
                luot_truoc_do_h=round(h_truoc, 2),
                luot_dau_co_diem_ngoai_h=round(h_dau_ngoai, 2),
                b_pct_tuyen_tren_duong_lua=round(pct, 1),
                b_km_tren_duong_lua=round(km * pct / 100.0, 2),
                b_km_lua_khong_toi=round(km * (100.0 - pct) / 100.0, 2),
            ))
            hinh[(k, cd)] = dict(tuyen=tuyen, seo=seo, tren_duong=tren_duong, diem=e, o_phat_chay=(r0, c0),
                                 dy=dy, dx=dx, dong=tong[-1])

    bang_ab = pd.DataFrame(tong)
    bang_ab.to_csv(out / "tieu_chi_ab.csv", index=False, encoding="utf-8-sig")
    cot = ["vu_chay", "che_do", "time_vn", "satellite", "gio_sau_phat_chay", "latitude", "longitude", "hang", "cot",
           "nua_o_anh_m", "kc_den_tuyen_m", "vi_tri", "truoc_khi_xong_tuyen"]
    diem_all = pd.concat(tung_diem)[cot]
    diem_all["gio_sau_phat_chay"] = diem_all["gio_sau_phat_chay"].round(2)
    diem_all["kc_den_tuyen_m"] = diem_all["kc_den_tuyen_m"].round(0)
    diem_all.to_csv(out / "diem_viirs_ab.csv", index=False, encoding="utf-8-sig")
    ve_hinh(hinh, out / "hinh_ab.png")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("=== (a) và (b) (ket_qua_ch4/tieu_chi_ab.csv) ===")
    print(bang_ab.T.to_string(header=False))
    print("\nTừng điểm VIIRS: ket_qua_ch4/diem_viirs_ab.csv; hình: ket_qua_ch4/hinh_ab.png")


def ve_hinh(hinh, duong_dan):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    import matplotlib.patches as mpatches
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(len(VU_CHAY), len(CHE_DO), figsize=(11, 10.5), squeeze=False)
    for i, k in enumerate(VU_CHAY):
        gop = hinh[(k, CHE_DO[0])]["seo"].copy()
        for cd in CHE_DO:
            gop |= hinh[(k, cd)]["tuyen"]
        rr, cc = np.nonzero(gop)
        le = 15
        r1, r2 = max(0, rr.min() - le), min(gop.shape[0] - 1, rr.max() + le)
        c1, c2 = max(0, cc.min() - le), min(gop.shape[1] - 1, cc.max() + le)
        for j, cd in enumerate(CHE_DO):
            h = hinh[(k, cd)]
            r0, c0 = h["o_phat_chay"]
            dy, dx = h["dy"] / 1000.0, h["dx"] / 1000.0
            ext = [(c1 - 0.5 - c0) * dx, (c2 + 0.5 - c0) * dx, -(r2 + 0.5 - r0) * dy, -(r1 - 0.5 - r0) * dy]
            ax = axes[i, j]
            o = np.ones((r2 - r1 + 1, c2 - c1 + 1))
            cat = (slice(r1, r2 + 1), slice(c1, c2 + 1))
            ax.imshow(np.ma.masked_where(~h["seo"][cat], o), cmap=ListedColormap(["#f2b8a2"]), extent=ext,
                      interpolation="nearest")
            ax.imshow(np.ma.masked_where(~(h["tuyen"] & ~h["tren_duong"])[cat], o), cmap=ListedColormap(["#2f7fc1"]),
                      extent=ext, interpolation="nearest")
            ax.imshow(np.ma.masked_where(~h["tren_duong"][cat], o), cmap=ListedColormap(["#111111"]), extent=ext,
                      interpolation="nearest")
            e = h["diem"]
            x = (e["cot"] - c0) * dx
            y = -(e["hang"] - r0) * dy
            som = e["truoc_khi_xong_tuyen"].to_numpy()
            ax.scatter(x[~som], y[~som], s=14, c="#7a1f0e", marker="o", lw=0, zorder=3)
            ax.scatter(x[som], y[som], s=60, c="#ffd23f", edgecolors="black", linewidths=1.0, zorder=4)
            ax.set_xlim(ext[0], ext[1])
            ax.set_ylim(ext[2], ext[3])
            d = h["dong"]
            ax.set_title(f"{VU_CHAY[k]['ten']} – {cd}: (a) {d['a_ket_qua']}; "
                         f"(b) {d['b_pct_tuyen_tren_duong_lua']}% tuyến trên đường lửa\n"
                         f"xong tuyến {d['tg_xong_tuyen_h']} h; lượt VIIRS đầu có điểm ngoài tuyến: "
                         f"{d['luot_dau_co_diem_ngoai_h']} h", fontsize=9.5)
            ax.set_xlabel("km theo hướng đông (gốc = điểm phát cháy)", fontsize=8)
            ax.set_ylabel("km theo hướng bắc", fontsize=8)
            ax.tick_params(labelsize=7)
    chu_giai = [
        mpatches.Patch(color="#f2b8a2", label="vết cháy thật (dNBR ≥ 0,10)"),
        mpatches.Patch(color="#111111", label="đoạn tuyến trên đường lửa thật"),
        mpatches.Patch(color="#2f7fc1", label="đoạn tuyến lửa thật không tới"),
        Line2D([], [], marker="o", ms=8, mfc="#ffd23f", mec="black", ls="none", label="VIIRS trước khi xong tuyến"),
        Line2D([], [], marker="o", ms=4, mfc="#7a1f0e", mec="none", ls="none", label="VIIRS sau đó"),
    ]
    fig.legend(handles=chu_giai, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle("Tiêu chí (a) thời điểm và (b) vị trí của tuyến app lập, so với lửa thật", fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(duong_dan, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
