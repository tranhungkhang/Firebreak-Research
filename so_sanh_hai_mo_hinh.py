"""So hai mô hình với nhau theo cặp seed (cùng seed 101-200).
Cách chạy: python so_sanh_hai_mo_hinh.py toc_do_xac_nhan M3 M3b
(không ghi gì thì dùng mặc định ở 3 dòng dưới)."""
import sys
import pandas as pd
from scipy import stats

THU_MUC, A, B = "toc_do_xac_nhan", "M3", "M3b"
if len(sys.argv) == 4:
    THU_MUC, A, B = sys.argv[1:4]

d = pd.read_csv(f"{THU_MUC}/chi_so_tung_lan.csv")


def theo_seed(nguong, khung, cot):
    x = d[(d["nguong"] == nguong) & (d["khung"] == khung) & d["mo_hinh"].isin([A, B])]
    return x.pivot(index="seed", columns="mo_hinh", values=cot)


def in_dong(ten, bang, tot_hon):
    """tot_hon = "lớn" nếu số lớn hơn là tốt hơn, "nhỏ" nếu số nhỏ hơn là tốt hơn."""
    hieu = (bang[B] - bang[A]).dropna()                      # B − A, so theo cặp seed
    p = stats.wilcoxon(hieu).pvalue if (hieu != 0).any() else float("nan")
    b_tot = (hieu > 0).sum() if tot_hon == "lớn" else (hieu < 0).sum()
    print(f"  {ten:36s} {A} = {bang[A].mean():.3f} | {B} = {bang[B].mean():.3f} | "
          f"{B} − {A} = {hieu.mean():+.3f} | {B} tốt hơn ở {b_tot}/{len(hieu)} seed | p = {p:.1e}")


for nguong in (0.10, 0.20, 0.27):
    print(f"\n=== Ngưỡng {nguong:.2f} ===")
    tho = theo_seed(nguong, "tho", "sorensen")
    # Lần chạy mà lửa tắt trước khi đạt diện tích thật thì khung đồng DT không có số.
    # Lấy S lúc lửa tắt (bằng S thô) để không bỏ sót lần chạy nào.
    dong = theo_seed(nguong, "dong_dien_tich", "sorensen")
    so_tat = dong.isna().sum()
    in_dong("S đồng DT (lớn hơn là tốt)", dong.fillna(tho), "lớn")
    in_dong("S thô (lớn hơn là tốt)", tho, "lớn")
    sai_so = theo_seed(nguong, "tho", "sai_so_dien_tich").abs()
    in_dong("|sai số diện tích thô| (nhỏ là tốt)", sai_so, "nhỏ")
    print(f"  Số lần lửa tắt trước khi đạt diện tích thật: {A} {so_tat[A]}/100, {B} {so_tat[B]}/100")
