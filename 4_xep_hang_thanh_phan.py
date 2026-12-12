"""
4_xep_hang_thanh_phan.py - Mục 2: xếp hạng thành phần của M1 theo ΔS = S(biến thể) - S(M1), so theo cặp seed.

Đọc 3 thư mục kết quả của 3_chay_nhieu_lan.py (chạy trong thư mục research, cạnh 3 thư mục này):
  ablation_1    M1, M1_bo_gio, M1_bo_doc
  ablation_dem  M1 dùng DEM từ API (so với M1 của ablation_1)
  ablation_2    M1 và 6 biến thể có công tắc
Mưa không chạy: 61 giờ đầu không có mưa, nên tắt mưa cho kết quả y hệt M1 (ΔS = 0 ở mọi seed).

Cách chạy:  python 4_xep_hang_thanh_phan.py
Kết quả:    bang_xep_hang.csv (mọi ngưỡng, khung đồng diện tích) và in bảng ra màn hình.

Soạn với hỗ trợ của Claude (Anthropic).
"""
import numpy as np
import pandas as pd
from scipy import stats

NGUONG = [0.10, 0.20, 0.27]
KHUNG = "dong_dien_tich"
P_BONFERRONI = 0.05 / 10          # 10 thành phần = 10 phép kiểm định
NHO_THUC_TE = 0.01                # |ΔS| dưới mức này: khác biệt không đáng kể về thực tế

# (tên thành phần, thư mục của biến thể, tên biến thể, thư mục của M1 để so)
THANH_PHAN = [
    ("Gió", "ablation_1", "M1_bo_gio", "ablation_1"),
    ("Dốc", "ablation_1", "M1_bo_doc", "ablation_1"),
    ("DEM cục bộ", "ablation_dem", "M1", "ablation_1"),
    ("Loại thực vật", "ablation_2", "M1_bo_thuc_vat", "ablation_2"),
    ("Hướng sườn", "ablation_2", "M1_bo_huong_suon", "ablation_2"),
    ("Độ ẩm", "ablation_2", "M1_bo_am", "ablation_2"),
    ("Nhiệt độ", "ablation_2", "M1_bo_nhiet", "ablation_2"),
    ("Thời tiết theo giờ", "ablation_2", "M1_thoi_tiet_co_dinh", "ablation_2"),
    ("Đường (vật cản)", "ablation_2", "M1_bo_duong", "ablation_2"),
]


def doc(thu_muc):
    d = pd.read_csv(f"{thu_muc}/chi_so_tung_lan.csv")
    return d[d["khung"] == KHUNG]


def bang_cot(d, nguong, mo_hinh, cot):
    x = d[(d["nguong"].round(2) == nguong) & (d["mo_hinh"] == mo_hinh)]
    return x.set_index("seed")[cot]


du_lieu = {tm: doc(tm) for tm in ("ablation_1", "ablation_dem", "ablation_2")}

# Kiểm tra: M1 của ablation_1 và ablation_2 phải giống hệt nhau (cùng code, cùng seed)
for ng in NGUONG:
    a = bang_cot(du_lieu["ablation_1"], ng, "M1", "sorensen")
    b = bang_cot(du_lieu["ablation_2"], ng, "M1", "sorensen")
    if not np.allclose(a.sort_index().to_numpy(), b.sort_index().to_numpy()):
        raise SystemExit("M1 ở ablation_1 và ablation_2 khác nhau: kiểm tra lại cách chạy.")

dong = []
for ng in NGUONG:
    for ten, tm_bt, bt, tm_m1 in THANH_PHAN:
        S_bt = bang_cot(du_lieu[tm_bt], ng, bt, "sorensen")
        S_m1 = bang_cot(du_lieu[tm_m1], ng, "M1", "sorensen")
        dS = (S_bt - S_m1).dropna()                       # pandas tự ghép theo số seed
        t_bt = bang_cot(du_lieu[tm_bt], ng, bt, "t_gio")
        t_m1 = bang_cot(du_lieu[tm_m1], ng, "M1", "t_gio")
        dt = (t_bt - t_m1).dropna()
        lech_bt = bang_cot(du_lieu[tm_bt], ng, bt, "lech_huong_do").abs()
        lech_m1 = bang_cot(du_lieu[tm_m1], ng, "M1", "lech_huong_do").abs()
        p = float(stats.wilcoxon(dS).pvalue) if np.any(dS != 0) else np.nan
        if np.isfinite(p) and p < P_BONFERRONI and abs(dS.mean()) >= NHO_THUC_TE:
            kl = "có ích" if dS.mean() < 0 else "có hại"
        elif np.isfinite(p) and p < P_BONFERRONI:
            kl = "khác biệt rõ nhưng nhỏ (|ΔS| < 0,01)"
        else:
            kl = "chưa thấy khác biệt rõ"
        dong.append({"nguong": ng, "thanh_phan": ten, "bien_the": bt,
                     "dS_tb": dS.mean(), "dS_dlc": dS.std(), "so_seed_tot_hon_M1": int((dS > 0).sum()),
                     "so_seed_bang_M1": int((dS == 0).sum()), "so_cap": len(dS), "p_wilcoxon": p,
                     "d_gio_dat_DT": dt.mean(), "lech_huong_tuyet_doi_bien_the": lech_bt.mean(),
                     "lech_huong_tuyet_doi_M1": lech_m1.mean(), "ket_luan": kl})
    dong.append({"nguong": ng, "thanh_phan": "Mưa", "bien_the": "(không chạy)", "dS_tb": 0.0, "dS_dlc": 0.0,
                 "so_seed_tot_hon_M1": 0, "so_seed_bang_M1": 100, "so_cap": 100, "p_wilcoxon": np.nan,
                 "d_gio_dat_DT": 0.0, "ket_luan": "không có tác dụng: 61 giờ đầu không có mưa"})

bang = pd.DataFrame(dong)
# Hạng: ΔS âm nhất (có ích nhất) là hạng 1
bang["hang"] = bang.groupby("nguong")["dS_tb"].rank(method="min").astype(int)
bang = bang.sort_values(["nguong", "hang"]).reset_index(drop=True)
bang.to_csv("bang_xep_hang.csv", index=False, encoding="utf-8-sig")

pd.set_option("display.width", 220)
for ng in NGUONG:
    x = bang[bang.nguong == ng]
    print(f"\n=== Ngưỡng dNBR {ng:.2f}, khung đồng diện tích ===")
    print(x[["hang", "thanh_phan", "dS_tb", "dS_dlc", "so_seed_tot_hon_M1", "p_wilcoxon", "d_gio_dat_DT",
             "ket_luan"]].to_string(index=False, float_format=lambda v: f"{v:.4g}"))

# Độ vững: thứ tự ở ngưỡng 0,20 và 0,27 có giống ngưỡng 0,10 không
goc = bang[bang.nguong == 0.10].set_index("thanh_phan")["hang"]
for ng in (0.20, 0.27):
    h = bang[bang.nguong == ng].set_index("thanh_phan")["hang"].reindex(goc.index)
    rho = stats.spearmanr(goc, h).statistic
    doi = [t for t in goc.index if goc[t] != h[t]]
    print(f"\nNgưỡng {ng:.2f} so với 0,10: Spearman rho = {rho:.3f}; thành phần đổi hạng: {doi or 'không có'}")
