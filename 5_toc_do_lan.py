"""
5_toc_do_lan.py - Chỉ số tốc độ lan (mục 4): so thời điểm lửa mô hình đến với thời điểm vệ tinh VIIRS thấy điểm cháy.

Với mỗi điểm VIIRS thấy lúc t_vt:
  1. lấy các ô lưới trong bán kính 375 m quanh điểm (cỡ một điểm ảnh VIIRS);
  2. t_mh = thời điểm sớm nhất lửa mô hình đến một trong các ô đó (từ thoi_diem_chay_tung_lan.npz);
  3. Δt = t_mh - t_vt (giờ). Âm: mô hình đến trước lúc vệ tinh thấy. Dương: đến muộn.
     Lửa mô hình không bao giờ tới thì Δt = +vô cùng (tính là muộn).
Chỉ số của một lần chạy = trung vị Δt trên các điểm. Mục tiêu: trung vị gần 0.

Cách chạy (cạnh 3_chay_nhieu_lan.py, sau khi chạy nó KHÔNG có --khong-luu-thoi-gian-den):
    python 5_toc_do_lan.py toc_do_quet
    python 5_toc_do_lan.py toc_do_quet --giai-doan "Đêm 20→21/02"     # giai đoạn khác (mục 5)

Soạn với hỗ trợ của Claude (Anthropic).
"""
import argparse
import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LAT_C, LON_C = 22.240, 103.875      # tâm ROI, giống 3_chay_nhieu_lan.py
BAN_KINH_M = 375.0                  # bán kính quanh mỗi điểm VIIRS


def nap_module(duong_dan):
    spec = importlib.util.spec_from_file_location("mo_hinh_ca_1", duong_dan)
    mo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mo)
    return mo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("thu_muc", help="thư mục kết quả của 3_chay_nhieu_lan.py")
    ap.add_argument("--giai-doan", default="Đêm 19→20/02", help="cột window trong diem_chay_sach.csv")
    ap.add_argument("--ban-kinh", type=float, default=BAN_KINH_M, help="bán kính quanh điểm VIIRS (m)")
    args = ap.parse_args()
    tm = Path(args.thu_muc)

    ch = json.load(open(tm / "cau_hinh_lan_chay.json", encoding="utf-8"))
    mo = nap_module(ch["file_module"])
    env = mo.load_env(ch["file_env"])
    t0 = pd.Timestamp(ch["t0"])
    du_lieu = Path(ch["file_env"]).parent

    # Điểm VIIRS của giai đoạn đã chọn (bỏ MODIS vì ô 1 km quá thô)
    d = pd.read_csv(du_lieu / "diem_chay_sach.csv")
    d = d[(d["sensor"] == "VIIRS") & (d["window"] == args.giai_doan)].reset_index(drop=True)
    if d.empty:
        raise SystemExit(f"Không có điểm VIIRS nào ở giai đoạn '{args.giai_doan}'.")
    d["t_vt_gio"] = (pd.to_datetime(d["time_vn"]) - t0).dt.total_seconds() / 3600

    # Ô trong bán kính quanh từng điểm
    dy, dx = float(env["dy_m"]), float(env["dx_m"])
    R, C = mo.GRID_SHAPE
    rr, cc = np.mgrid[0:R, 0:C]
    o_diem = []
    for lat, lon in zip(d["latitude"], d["longitude"]):
        r, c = mo.latlon_to_grid_rc(lat, lon, LAT_C, LON_C)
        o_diem.append(np.hypot((rr - r) * dy, (cc - c) * dx) <= args.ban_kinh)
    print(f"{len(d)} điểm VIIRS ({args.giai_doan}), thấy lúc {d['t_vt_gio'].min():.1f}–{d['t_vt_gio'].max():.1f} giờ "
          f"sau T0; mỗi điểm lấy {int(np.mean([m.sum() for m in o_diem]))} ô trong bán kính {args.ban_kinh:.0f} m")

    tdc = np.load(tm / "thoi_diem_chay_tung_lan.npz")
    buoc_gio = float(tdc["buoc_gio"])
    dong = []
    for ten, ts in ch["mo_hinh_ca"].items():
        for seed in ch["seeds"]:
            buoc_den = tdc[f"{ten}_seed_{seed}"]
            dt = []
            for m, t_vt in zip(o_diem, d["t_vt_gio"]):
                b = buoc_den[m]
                b = b[b >= 0]
                dt.append(b.min() * buoc_gio - t_vt if b.size else np.inf)
            dt = np.asarray(dt)
            dong.append({
                "mo_hinh": ten, "seed": seed,
                "p_base": ts.get("p_base", ch["p_base"]), "c1": ts.get("c1", 0.0),
                "trung_vi_dt_gio": float(np.median(dt)),
                "ti_le_den_truoc_luc_thay": float(np.mean(dt <= 0)),
                "so_diem_khong_toi": int(np.isinf(dt).sum()),
            })
    df = pd.DataFrame(dong)
    df.to_csv(tm / "toc_do_tung_lan.csv", index=False, encoding="utf-8-sig")

    # Tóm theo mô hình. Chỉ số chính = trung vị (qua các seed) của trung vị Δt từng lần chạy: không bị kéo bởi
    # vài lần chạy lệch xa, và vẫn tính được khi có lần chạy mà lửa không tới quá nửa số điểm (Δt = vô cùng).
    tong = []
    for ten, g in df.groupby("mo_hinh", sort=False):
        tv = g["trung_vi_dt_gio"].to_numpy(float)
        tong.append({
            "mo_hinh": ten, "p_base": g["p_base"].iloc[0], "c1": g["c1"].iloc[0],
            "trung_vi_dt": float(np.median(tv)),
            "phan_vi_25": float(np.percentile(tv, 25)), "phan_vi_75": float(np.percentile(tv, 75)),
            "so_lan_lua_khong_toi_qua_nua_so_diem": int(np.isinf(tv).sum()),
            "ti_le_diem_den_truoc_luc_thay_tb": g["ti_le_den_truoc_luc_thay"].mean(),
            "so_lan": len(g),
        })
    tong = pd.DataFrame(tong).set_index("mo_hinh")
    tong.to_csv(tm / "toc_do_tong_hop.csv", encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print("\nΔt (giờ) theo mô hình: trung vị qua các seed của trung vị từng lần chạy (âm = đến sớm, dương = đến muộn,"
          " inf = lửa không tới):")
    print(tong.round(3).to_string())

    # Nhóm các biến thể chỉ khác nhau ở p_base: tìm p_base cho Δt = 0 (nội suy tuyến tính giữa hai mức kề nhau)
    nhom = {}
    for ten, ts in ch["mo_hinh_ca"].items():
        if "p_base" in ts:
            khoa = tuple((k, v) for k, v in sorted(ts.items()) if k != "p_base")
            nhom.setdefault(khoa, []).append(ten)
    for khoa, ten_ds in nhom.items():
        if len(ten_ds) < 2:
            continue
        g = tong.loc[ten_ds].sort_values("p_base")
        x, y = g["p_base"].to_numpy(float), g["trung_vi_dt"].to_numpy(float)
        print(f"\nNhóm {dict(khoa)}:")
        co_cat = False
        for i in range(len(x) - 1):
            if y[i] > 0 >= y[i + 1] or y[i] < 0 <= y[i + 1]:
                co_cat = True
                if np.isfinite(y[i]) and np.isfinite(y[i + 1]):
                    p0 = x[i] + (0 - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i])
                    print(f"  Δt = 0 tại p_base ≈ {p0:.3f} (giữa {x[i]:g} và {x[i + 1]:g})")
                else:
                    print(f"  Δt đổi dấu giữa p_base {x[i]:g} và {x[i + 1]:g}, nhưng một bên lửa không tới: quét dày hơn ở đoạn này")
        if not co_cat:
            print("  Δt không đổi dấu trong khoảng p_base đã quét")

        fig, ax = plt.subplots(figsize=(6.5, 4), constrained_layout=True)
        ax.axhline(0, color="#8a8a8a", lw=1)
        huu_han = np.isfinite(y)
        ax.plot(x[huu_han], y[huu_han], color="#257de0", lw=2, marker="o", ms=8, label="trung vị qua các seed")
        loi = np.vstack([y - g["phan_vi_25"].to_numpy(float), g["phan_vi_75"].to_numpy(float) - y])
        ok = huu_han & np.all(np.isfinite(loi), axis=0)
        ax.errorbar(x[ok], y[ok], yerr=loi[:, ok], fmt="none", ecolor="#257de0", capsize=4, lw=1,
                    label="phân vị 25–75% qua các seed")
        for xi in x[~huu_han]:
            ax.annotate("lửa không tới", (xi, 0), xytext=(0, 12), textcoords="offset points", ha="center",
                        fontsize=8, color="#555555")
        ax.set_xlabel("p_base (xác suất nền)")
        ax.set_ylabel("Δt (giờ)\nâm: mô hình đến sớm; dương: đến muộn")
        ax.set_title(f"Tốc độ lan: {len(d)} điểm VIIRS {args.giai_doan}, bán kính {args.ban_kinh:.0f} m", fontsize=9.5)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, frameon=False)
        ten_hinh = tm / "hinh_toc_do.png"
        fig.savefig(ten_hinh, dpi=200)
        print(f"  Đã lưu {ten_hinh}")

if __name__ == "__main__":
    main()
