import json
import pandas as pd
import matplotlib.pyplot as plt

THU_MUC = "hieu_chinh_quet"            # thư mục kết quả vòng sàng lọc
NGUONG = 0.10                          # đổi thành 0.20 hoặc 0.27 khi kiểm tra độ vững
K_GIO_BAI_BAO, K_DOC_BAI_BAO = 0.131, 0.078   # Freire & DaCamara 2019 (lấy từ Alexandridis et al. 2008)

# Hệ số của từng mô hình lấy từ file cấu hình, nên tên mô hình đặt thế nào cũng được
cau_hinh = json.load(open(f"{THU_MUC}/cau_hinh_lan_chay.json", encoding="utf-8"))
k = pd.DataFrame(cau_hinh["mo_hinh_ca"]).T.astype(float)
k["g"] = (k["k_wind"] / K_GIO_BAI_BAO).round(2)      # g = k gió / k gió bài báo
k["h"] = (k["k_slope"] / K_DOC_BAI_BAO).round(2)     # h = k dốc / k dốc bài báo
so_seed = len(cau_hinh["seeds"])

d = pd.read_csv(f"{THU_MUC}/chi_so_tung_lan.csv")
d = d[(d["nguong"] == NGUONG) & (d["khung"] == "dong_dien_tich")]
# mean, std: trung bình và độ lệch chuẩn của Sørensen; n: số seed mà lửa đạt được diện tích thật
S = d.groupby("mo_hinh")["sorensen"].agg(["mean", "std", "count"]).rename(columns={"count": "n"})
moc = S.loc[[m for m in ("M0a", "M1") if m in S.index]]   # M0a (hình tròn) và M1 (app) không nằm trên lưới
S = S.drop(moc.index).join(k[["g", "h"]])

bang = S.pivot(index="g", columns="h", values="mean")
bang_n = S.pivot(index="g", columns="h", values="n")
print(f"Số seed (trên {so_seed}) mà lửa đạt diện tích thật:")
print(bang_n.to_string())
print("\nSørensen trung bình (hàng = g, cột = h):")
print(bang.round(3).to_string())
du = S[S["n"] == so_seed]                            # chỉ xếp hạng tổ hợp mà mọi seed đều đạt diện tích thật
print(f"\n5 tổ hợp tốt nhất trong số tổ hợp có đủ {so_seed}/{so_seed} seed đạt diện tích thật:")
print(du.sort_values("mean", ascending=False).head(5).round(4).to_string())
print("\nĐể so sánh (không nằm trên lưới):")
print(moc.round(4).to_string())

fig, ax = plt.subplots(figsize=(7.5, 5), constrained_layout=True)
anh = ax.imshow(bang.values, cmap="Blues", origin="lower", aspect="auto")
nguong_chu = bang.values[~pd.isna(bang.values)].min() + 0.6 * (
    bang.values[~pd.isna(bang.values)].max() - bang.values[~pd.isna(bang.values)].min())
for i in range(bang.shape[0]):
    for j in range(bang.shape[1]):
        v, n = bang.values[i, j], bang_n.values[i, j]
        n = 0 if pd.isna(n) else int(n)
        if n == 0:
            chu = f"lửa tắt\n(0/{so_seed} seed)"
        elif n == so_seed:
            chu = f"{v:.3f}"
        else:
            chu = f"{v:.3f}\n({n}/{so_seed} seed)"
        ax.text(j, i, chu, ha="center", va="center", fontsize=8,
                color="white" if n and v > nguong_chu else "#191919",
                fontstyle="normal" if n == so_seed else "italic")
ax.set_xticks(range(bang.shape[1]), [f"{x:g}\n({x * K_DOC_BAI_BAO:.4g})" for x in bang.columns])
ax.set_yticks(range(bang.shape[0]), [f"{y:g} ({y * K_GIO_BAI_BAO:.4g})" for y in bang.index])
ax.set_xlabel(f"h: hệ số nhân cho k dốc bài báo (1 = {K_DOC_BAI_BAO}); trong ngoặc là k_slope")
ax.set_ylabel(f"g: hệ số nhân cho k gió bài báo (1 = {K_GIO_BAI_BAO});\ntrong ngoặc là k_wind = k_wind_up")
ax.set_title(f"Sørensen trung bình, khung đồng diện tích, dNBR {NGUONG:.2f}. "
             f"Ô ghi (n/{so_seed} seed): lửa tắt trước khi đạt diện tích thật ở một số seed", fontsize=8.5)
fig.colorbar(anh, ax=ax, label="Sørensen")
ten_hinh = f"{THU_MUC}/ban_do_nhiet_{NGUONG:.2f}.png"
fig.savefig(ten_hinh, dpi=200)
print(f"\nĐã lưu {ten_hinh}")
