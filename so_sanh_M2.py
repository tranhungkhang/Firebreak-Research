import sys
import pandas as pd
from scipy import stats

THU_MUC = "hieu_chinh_xac_nhan"        # thư mục kết quả vòng xác nhận (seed 101-200)
if len(sys.argv) > 1:                  # hoặc ghi tên thư mục khi chạy: python so_sanh_M2.py toc_do_xac_nhan
    THU_MUC = sys.argv[1]

d = pd.read_csv(f"{THU_MUC}/chi_so_tung_lan.csv")
for nguong in (0.10, 0.20, 0.27):
    x = d[(d["nguong"] == nguong) & (d["khung"] == "dong_dien_tich")]
    S = x.pivot(index="seed", columns="mo_hinh", values="sorensen")
    S_M0a = float(x.loc[x["mo_hinh"] == "M0a", "sorensen"].iloc[0])     # M0a chỉ có 1 giá trị
    print(f"\n=== Ngưỡng {nguong:.2f}: M0a = {S_M0a:.3f} ===")
    for ten in [c for c in S.columns if c not in ("M0a", "M1")]:
        dS = (S[ten] - S["M1"]).dropna()                                  # so theo cặp seed với M1
        p = stats.wilcoxon(dS).pvalue
        ss = (S[ten].mean() - S_M0a) / (1 - S_M0a)                         # điểm kỹ năng so với M0a
        print(f"{ten:12s} S = {S[ten].mean():.3f} ± {S[ten].std():.3f} (đạt DT {S[ten].count()}/100) | "
              f"ΔS vs M1 = {dS.mean():+.3f}, tốt hơn M1 ở {(dS > 0).sum()}/{len(dS)} seed, p = {p:.1e} | "
              f"SS vs M0a = {ss:+.3f}")
