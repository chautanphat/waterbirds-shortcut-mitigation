# Đồng nhất thức dùng trong Audit A và B

Gọi (q_y) là xác suất của lớp (y), (r_i=p_i/q_y) là xác suất có điều kiện, (n_y) là số ảnh của lớp. Với một ô (g) trong lớp, đặt (r_g=sum_{iin g}r_i), (n_g=|g|) và (pi_g=n_g/n_y). Mỗi ảnh thuộc đúng một ô.

- **Trần ESS.** (E^{-1}=sum_y q_y^2 n_y^{-1}e_y^{-1}), với (e_y=(n_ysum_i r_i^2)^{-1}). Từ Cauchy–Schwarz, (e_yleq1), và đạt bằng khi lớp đều. Suy ra (E_{max}=(sum_y q_y^2/n_y)^{-1}).
- **Giữa và trong nhóm.** Viết (r_i-1/n_y=(r_i-r_g/n_g)+(r_g/n_g-1/n_y)). Hạng chéo triệt tiêu vì (sum_{iin g}(r_i-r_g/n_g)=0). Do đó (e_y^{-1}-1=B_y+W_y), với (B_y=sum_g(r_g-pi_g)^2/pi_g), (W_y=n_ysum_gsum_{iin g}(r_i-r_g/n_g)^2). Code dùng trực tiếp tổng bình phương để tránh phép chia (0/0) khi xác suất cực nhỏ ở đầu lạnh của lưới nhiệt độ. ESS của ô có khối lượng 0 để trống.
- **Hai cách tổng hợp.** Với (p_{0,i}=q_y/n_y), (C_{mathrm{ref}}^{-1}-1=sum_y q_y(B_y+W_y)). Mặt khác, ((E/E_{max})^{-1}-1=sum_y a_y(B_y+W_y)), với (a_y=(q_y^2/n_y)/sum_j(q_j^2/n_j)). Đây là hai trọng số lớp khác nhau.
- **Hoán vị.** Tráo các trọng số trong lớp giữ nguyên đa tập xác suất của lớp, nên giữ nguyên ESS, (C_{mathrm{ref}}) và tổng (sum_i[1-(1-p_i)^M]) với cùng (M) lượt rút có hoàn lại. Khối lượng mỗi ô và độ phủ từng nguồn có thể thay đổi. Trung bình chính xác của xác suất dành cho nhóm xung đột dưới phép hoán vị là (sum_y q_y n_{y,mathrm{conflict}}/n_y).

Ví dụ một lớp có hai ô, mỗi ô bốn ảnh. Với bốn trọng số 0,20 và bốn trọng số 0,05, gom bốn trọng số lớn vào ô đầu cho (B=0{,}36, W=0) và khối lượng ô đầu 0,80. Chia đều trọng số lớn cho hai ô cho (B=0, W=0{,}36) và khối lượng ô đầu 0,50. Cả hai cùng ESS và cùng số ảnh khác nhau kỳ vọng.
