# Handoff giải thích và thiết kế hình cho POTER R4

Tài liệu dành cho người dựng hình cho bài *What Effective Sample Size Misses in Class-Balanced OT Reweighting*. Người xem mục tiêu hiểu phân loại ảnh và xác suất cơ bản. Hình cần giúp họ đi từ **tại sao dùng tập tham chiếu**, qua **ESS đo được gì**, đến **vì sao phải đổi ảnh nhận trọng số rồi huấn luyện lại**.

**Thông điệp chính.** Ở cùng tập trọng số và cùng ESS, đổi ảnh nhận trọng số có thể làm đổi kết quả học. Trên RoadVehicles truck-rare và NICO++ B2, cách gán Global Matched gốc đạt WGA cao hơn cả hai đối chứng hoán vị trong cả ba cặp seed mỗi bộ. Chênh lệch vẫn xuất hiện khi giữ nguyên tập trọng số và xác suất lấy mẫu của từng nhóm. A là đối chứng lịch sử. [Bản chính R4](../paper_ot_diagnostics/main.pdf) · [Bản mở rộng R4](../paper_ot_diagnostics/extended.pdf)

## 1. Câu chuyện nghiên cứu trước khi có ESS

1. **Bắt đầu từ shortcut.** Nếu mô hình thường thấy ô tô trên cao tốc, nó có thể dùng bối cảnh để đoán nhãn. Một ảnh ô tô ở công trường vẫn có nhãn *car* nhưng thuộc một nhóm lớp–bối cảnh khác. Vai trò *bias-aligned*, *neutral* hoặc *bias-conflicting* được định trước trong thiết kế. Một nhóm xung đột có thể cho thấy mô hình phụ thuộc vào bối cảnh đến mức nào.
2. **Đọc POTER và chú ý đến tập Ref.** POTER dùng ví dụ validation có nhãn nhóm để dựng phân phối tham chiếu, rồi dùng OT để chấm điểm từng ảnh train trong cùng lớp. Bài gốc quan sát cả ưu tiên nhóm xung đột lẫn biến thiên trọng số giữa các ảnh trong cùng nhóm. Câu hỏi của dự án là tín hiệu ấy được sử dụng ra sao khi có nhiều lớp, nhiều bối cảnh và số ảnh giữa các lớp mất cân bằng.
3. **Dựng RoadVehicles để kiểm soát bài toán.** Một *composite* là ảnh thành phẩm ghép **đối tượng xe được tách khỏi ảnh tiền cảnh** với **ảnh nền của một cảnh khác**. Mặt nạ xe xác định vùng giữ lại khi ghép. RoadVehicles lập ma trận 4 loại xe × 8 bối cảnh, cho phép kiểm soát số ảnh mỗi ô và lưu ID của ảnh nguồn tiền cảnh, đối tượng và ảnh nguồn nền. Hai composite có thể dùng lại cùng một nguồn. Khi minh họa, có thể vẽ cùng một xe trên hai nền và gắn cùng mã nguồn tiền cảnh.
4. **Thấy trọng số quá tập trung trong thử nghiệm chuyển cấu hình.** Trên RoadVehicles Hard, sampler của một cấu hình POTER cố định chỉ có khoảng **810 ảnh phân biệt kỳ vọng trên 4.000 lượt rút**. Lấy đều có hoàn lại cho khoảng **2.528 ảnh kỳ vọng**. Quan sát này dẫn đến câu hỏi định lượng về độ nhọn của vector xác suất. Các đối chiếu lịch sử thay cả sampler và Fast-DRO cung cấp động lực tìm hiểu, còn các đối chứng chính sau đó cố định loss.
5. **Đưa ESS vào để đo độ tập trung.** Sau khi cân bằng lớp, ngay cả mức lấy mẫu đều nhất có thể cũng cho ESS dưới số ảnh toàn tập nếu các lớp có kích thước khác nhau. Vì vậy phải kiểm tra mẫu số trước khi so mức độ tập trung.
6. **Quay lại câu hỏi về từng ảnh.** Khi đã khớp ESS, ta chủ động đổi ảnh nhận trọng số. So sánh A/B/C kiểm tra kết quả của mô hình sau huấn luyện. RoadVehicles cho phép can thiệp có kiểm soát, còn NICO++ B2 kiểm tra hiện tượng trên ảnh thật.

Ví dụ *car/construction site* lấy từ bảng vai trò RoadVehicles. Trong hình giới thiệu, tách khỏi nhóm WGA thấp nhất quan sát được. Trên truck-rare, `bicycle/downtown` là nhóm đứng cuối ở cả sáu lượt B/C. Trên B2, nhóm tương ứng là `landways/water`. [POTER gốc, §5.4.3](https://arxiv.org/html/2610.01028v1) · [Vai trò 32 nhóm RoadVehicles](../road_vehicles_4x8_poter/specs/reference_group_roles.csv) · [Chẩn đoán lịch sử](../paper_dual_chi2_poter/sections/03_diagnosis.tex:62) · [Kết quả A/B/C theo lượt](../revision_ot_diagnostics/evidence/abc_retraining/abc_run_metrics.csv)

### Dữ liệu và vai trò từng split

| | RoadVehicles truck-rare | NICO++ B2 |
|---|---|---|
| Loại ảnh | Composite, xe từ Open Images và nền từ kho dẫn xuất Places365 | Ảnh thật, split dẫn xuất FACTS/NICO++ |
| Nhóm | 4 lớp × 8 bối cảnh = 32 nhóm | 6 lớp × 6 bối cảnh = 36 nhóm |
| Train | 2.000 ảnh, số ảnh theo lớp là 500 / 375 / 125 / 1.000 | 5.400 ảnh, số ảnh theo lớp là 2.400 / 1.200 / 200 / 400 / 400 / 800 |
| Ref dùng để tính OT | 420 ảnh xung đột | 300 ảnh xung đột từ pool 360 ảnh |
| Validation chọn checkpoint | 960 ảnh, 30 ảnh/nhóm | 360 ảnh, 10 ảnh/nhóm |
| Test | 2.880 ảnh, 90 ảnh/nhóm | 1.800 ảnh, 50 ảnh/nhóm |

**Train** cung cấp ảnh để cập nhật mô hình. **Ref** cung cấp ví dụ để tính trọng số OT. **Validation** chọn checkpoint. **Test** đo kết quả cuối trên số ảnh cân bằng theo nhóm. RoadVehicles chính sử dụng phần Ref và phần chọn checkpoint tách nguồn theo các ID đã lưu. B2 là một phân bổ dẫn xuất, dùng nhãn nhóm để giữ toàn bộ các ô xung đột khi lấy tập con và chia sẻ các tập đánh giá với NICO++ parent. [Thiết lập dữ liệu và huấn luyện](../paper_ot_diagnostics/sections/03_setup.tex) · [Chi tiết nguồn và split](../paper_ot_diagnostics/sections/08_appendix.tex:71)

## 2. Từ ảnh tham chiếu đến mô hình

Sơ đồ đọc từ trái sang phải.

> **Train images + reference images** → **Image features** → **Class-conditioned OT scores** → **Temperature and class balancing** → **Sampling probabilities** → **Training batches + Fast-DRO** → **Balanced-test group accuracy**

| Khái niệm | Cách giải thích và nhãn gợi ý |
|---|---|
| **Optimal transport (OT)** | Tìm cách phân bổ khối lượng giữa hai tập đặc trưng để chi phí ghép thấp. Trong từng lớp, chi phí một cặp là $C_{ij}=\lVert z_i-z'_j\rVert_2^2$. $z_i$ là đặc trưng ảnh train, $z'_j$ là đặc trưng ảnh Ref. Sinkhorn giải OT có điều chuẩn entropy. Đối thế phía train cho một điểm trên mỗi ảnh. Hình có thể dùng chấm và các đường nối giữa hai đám điểm cùng lớp. |
| **Temperature** | $T_y$ biến chênh lệch giữa các điểm OT đã chuẩn hóa $f_i$ thành chênh lệch trọng số qua $\exp(-f_i/T_y)$. $T$ thấp tạo phân bố nhọn hơn, $T$ cao làm trọng số gần nhau hơn. Điểm OT thấp được ưu tiên. |
| **Class balancing** | $q_y=\sum_{i:y_i=y}p_i=1/K$, với $K$ là số lớp. Trên RoadVehicles, mỗi lớp nhận 25% xác suất toàn bộ. Xác suất của các nhóm bối cảnh trong cùng lớp vẫn có thể khác nhau. |
| **Lấy mẫu có hoàn lại** | $p_i$ là xác suất lấy ảnh $i$ trong một lượt. Một ảnh có thể được rút nhiều lần trong cùng epoch. R4 dùng $N$ lượt trong một epoch với $N$ là số ảnh train. |
| **Fast-DRO** | Điều chỉnh ảnh hưởng của loss từng ảnh **sau khi batch được rút**. Thí nghiệm A/B/C giữ cùng quy tắc và bán kính 0,50. Batch đổi có thể làm các hệ số loss thực tế đổi theo. |
| **WGA và Worst-4** | Với một mô hình đã train, tính accuracy từng nhóm trên test. WGA là giá trị thấp nhất, Worst-4 là trung bình bốn giá trị thấp nhất. Sau đó mới lấy trung bình qua seed. Trên B2, đúng thêm một ảnh trong một nhóm làm accuracy nhóm đó tăng 2 điểm phần trăm. |

**Công thức sampler trong R4.** Gọi $u_i(T_y)$ là $\exp(-f_i/T_y)$ sau khi chia cho trung bình trong lớp để trung bình bằng 1. Chặn ở $c=20$ rồi chuẩn hóa lại trong lớp:

$$
p_i=q_y\frac{\min\{u_i(T_y),c\}}{\sum_{j:y_j=y}\min\{u_j(T_y),c\}}.
$$

Sơ đồ A/B/C phải đặt bước xáo **sau** chuẩn hóa và clipping. Cả ba dùng chính vector xác suất cuối của Global Matched làm điểm xuất phát. [Công thức sampler và cấu hình R4](../paper_ot_diagnostics/sections/03_setup.tex:10) · [Cách tính điểm OT trong mã](../baselines/poter/ot_reweight.py:16)

## 3. Toán dùng để dựng hình

### ESS và trần do cân bằng lớp

**ESS** (*effective sample size*) trong bài là $E=1/\sum_i p_i^2$ với $\sum_i p_i=1$. Nếu mọi ảnh có cùng xác suất, ESS bằng số ảnh. Phép bình phương làm các xác suất lớn chi phối tổng, nên ESS thấp khi xác suất tập trung mạnh. ESS có thể đọc là số ảnh của một phân phối đều giả định có cùng tổng bình phương xác suất.

Đặt $n_y$ là số ảnh lớp $y$, $r_i=p_i/q_y$ là xác suất trong lớp và $e_y=1/(n_y\sum_{i\in y}r_i^2)$ là ESS trong lớp chia cho số ảnh của lớp. Thay $p_i=q_y r_i$ vào công thức trên:

$$
\frac1E=\sum_y q_y^2\sum_{i\in y}r_i^2
=\sum_y\frac{q_y^2}{n_y e_y}.
$$

Do $\sum_{i\in y}r_i=1$, Cauchy–Schwarz cho $\sum_{i\in y}r_i^2\ge 1/n_y$. Trần đạt khi rút đều bên trong mỗi lớp:

$$
E_{\max}=\left(\sum_y q_y^2/n_y\right)^{-1}.
$$

Khi $q_y=1/K$, $E_{\max}/N$ bằng trung bình điều hòa chia cho trung bình số học của kích thước lớp. Ví dụ **900 và 100 ảnh**, mỗi lớp nhận nửa lượt rút. Ảnh lớp hiếm có xác suất lớn gấp 9 lần một ảnh lớp lớn ngay ở mức rút đều trong lớp. Trần của 1.000 ảnh chỉ là $1/(0.25/900+0.25/100)=360$.

| Chính sách | Nhiệt độ tìm bằng bộ giải | Mục tiêu với $\tau=0{,}43$ |
|---|---|---|
| **Global Nominal** | Một $T$ chung | $E=0{,}43N$ |
| **Global Matched** | Một $T$ chung | $E=0{,}43E_{\max}$ |
| **Per-Class** | Một $T_y$ mỗi lớp | $e_y=0{,}43$ ở từng lớp |

Trên truck-rare, trần là **58,54% của $N$**. Nominal đặt $E=860$ hay **73,46% trần**, trong khi Matched đặt $E\approx503,41$ hay **43% trần**. Trên B2, các tỷ lệ tương ứng là **53,33% của $N$** cho trần và **80,63% trần** cho Nominal. Trần giải tích là cực đại trên mọi vector giữ $q_y$. Họ sampler với điểm OT cố định, clipping và khoảng tìm $T$ hữu hạn có thể có miền đạt được hẹp hơn. Mức 43% là mục tiêu phát triển đã dùng trong thí nghiệm. [Phần toán R4](../paper_ot_diagnostics/sections/04_math_analysis.tex) · [Bảng calibration](../paper_ot_diagnostics/sections/05_unified_table.tex)

### Số ảnh phân biệt kỳ vọng và độ phủ nguồn ảnh

Trong $N$ lượt rút độc lập có hoàn lại, xác suất đã gặp ảnh $i$ ít nhất một lần là $1-(1-p_i)^N$. Cộng xác suất đó trên mọi ảnh:

$$
\mathbb E[U]=\sum_i [1-(1-p_i)^N].
$$

Ví dụ, lấy đều $N$ ảnh với $N$ lượt rút cho $N[1-(1-1/N)^N]\approx0{,}632N$ ảnh phân biệt kỳ vọng, trong khi ESS bằng $N$. Để đo độ phủ **foreground source**, cộng $p_i$ của các composite dùng chung một nguồn tiền cảnh trước khi áp dụng công thức. Dùng cùng cách cho nguồn nền. Hoán vị có thể giữ số ảnh phân biệt kỳ vọng mà vẫn thay đổi số nguồn phân biệt kỳ vọng. [Cách tính độ phủ](../revision_ot_diagnostics/run_audit_a_permutation.py:29) · [Kết quả độ phủ theo nhóm và theo nguồn](../revision_ot_diagnostics/evidence/audit_a_permutation/group_metrics.csv)

### Phân rã giữa nhóm và trong nhóm

Trong cùng lớp $y$, $\pi_g=n_g/n_y$ là tỷ lệ ảnh **có sẵn** của nhóm $g$. $r_g=\sum_{i\in g}r_i$ là tỷ lệ lượt lấy mẫu nhóm nhận **trong lớp**. Xác suất của nhóm trên toàn bộ lượt rút là $P_g=q_y r_g$.

$$
\begin{aligned}
e_y^{-1}-1 &= B_y+W_y,\\
B_y &= \sum_{g\subset y}(r_g-\pi_g)^2/\pi_g,\\
W_y &= n_y\sum_{g\subset y}\sum_{i\in g}(r_i-r_g/n_g)^2 .
\end{aligned}
$$

$B_y$ đo lệch giữa tỷ lệ lấy mẫu và tỷ lệ ảnh có sẵn của các nhóm. $W_y$ đo chênh lệch xác suất giữa các ảnh trong cùng nhóm. Để thấy vì sao cộng được, viết $r_i-1/n_y=(r_i-r_g/n_g)+(r_g/n_g-1/n_y)$. Bình phương và cộng theo nhóm. Tích chéo bằng 0 vì phần lệch quanh trung bình nhóm cộng bằng 0.

**Ví dụ tính tay trong paper.** Một lớp, hai nhóm, mỗi nhóm bốn ảnh. Dùng bốn xác suất 0,20 và bốn xác suất 0,05. Dồn bốn giá trị lớn vào cùng nhóm cho xác suất nhóm **0,80 / 0,20**, với $(B_y,W_y)=(0,36;\,0)$. Chia đều hai giá trị lớn về mỗi nhóm cho **0,50 / 0,50**, với $(B_y,W_y)=(0;\,0,36)$. Cả hai có ESS $1/[4(0{,}20)^2+4(0{,}05)^2]\approx5{,}88$. Dùng cùng màu và cùng kích thước cho các token trọng số giữa hai hình để người xem đếm được.

**Hai cách cộng qua các lớp.** Phân phối cơ sở $p_{0,i}=q_y/n_y$ lấy đều trong mỗi lớp. Với Pearson $\chi^2$, $C_{\mathrm{ref}}^{-1}=1+D_{\chi^2}(p\|p_0)=\sum_y q_y/e_y$. Với $\alpha_y=(q_y^2/n_y)/\sum_j(q_j^2/n_j)$, $(E/E_{\max})^{-1}=\sum_y\alpha_y/e_y$. Vì vậy hai cột phân rã trong phụ lục dùng trọng số lớp khác nhau. Chữ *ref* trong $C_{\mathrm{ref}}$ chỉ phân phối xác suất cơ sở $p_0$. Đặt tên đầy đủ bên cạnh biểu tượng tập ảnh *OT reference set* để tránh nhầm ở slide. [Công thức phân rã](../paper_ot_diagnostics/sections/06_source_audit.tex:5) · [Tổng hợp và cận Cauchy–Schwarz trong phụ lục](../paper_ot_diagnostics/sections/10_cpu_audits.tex:1)

## 4. Cái có sẵn, phần bài phát triển và chỗ còn mở

| Ý hoặc công thức | Nguồn và mức đóng góp | Cách ghi trên hình |
|---|---|---|
| OT entropy, Sinkhorn, đối thế và điểm theo ảnh | OT/Sinkhorn là kỹ thuật có trước. POTER dùng đối thế phía train và tập Ref có nhãn để gán trọng số, đồng thời đã quan sát trọng số biến thiên trong nhóm. | *POTER reference-based weighting* |
| ESS, trần ESS ở khối lượng lớp cố định, hệ số trung bình điều hòa | ESS và đại số bình phương có sẵn. R4 diễn giải trần và mức nhọn thực sự của mục tiêu theo số ảnh mỗi lớp trong bài toán POTER đa lớp. | *Class-balance ceiling derived from standard ESS* |
| Pearson $\chi^2$, $C_{\mathrm{ref}}$, phân rã giữa và trong nhóm | Pearson $\chi^2$ và phân rã tổng bình phương là toán có sẵn. R4 chọn phân phối cơ sở $p_0$ và áp dụng phân rã vào xác suất rút ảnh của OT. Hai cách tổng hợp giúp đọc nơi độ tập trung thay đổi. | *Decompose sampler concentration* |
| Coverage $1-(1-p_i)^N$, gộp theo nguồn, cận khả thi | Công thức xác suất và bất đẳng thức Cauchy–Schwarz có sẵn. R4 dùng chúng để so độ phủ ảnh, độ phủ nguồn và mức ưu tiên nhóm có thể đạt. | *Expected image/source coverage* |
| RoadVehicles $4\times8$ và NICO++ B2 $6\times6$ | RoadVehicles là testbed của dự án có ma trận lớp–bối cảnh và dữ liệu truy vết nguồn. B2 là phân bổ dẫn xuất trên ảnh thật. R4 đã xác minh JPEG đông cứng và khôi phục split theo metadata. Dựng lại mọi JPEG từ các ảnh nguồn lịch sử vẫn chưa được xác minh. | *Controlled composites* và *Real-photo allocation* |
| Audit hoán vị và retraining A/B/C | Hoán vị là phép đối chứng quen thuộc. Đóng góp thực nghiệm của R4 là thiết kế hai kiểu hoán vị trên chính xác suất cuối của POTER, kiểm tra các đại lượng bất biến, rồi đo WGA và Worst-4 sau huấn luyện trên hai thiết lập. | *Same weights, different image assignments* |
| Hiệu ứng tổng quát và giải thích cơ chế | Cần thêm dữ liệu để định lượng chắc hơn A–B, kiểm soát khác biệt môi trường của A lịch sử, tách ảnh hưởng của nguồn ảnh và Fast-DRO, hoặc kiểm chứng trên sampler/backbone khác. Việc đổi kích thước validation là một thí nghiệm riêng. | Chú thích phạm vi *two allocations, three seed pairs each, historical A*. |

[POTER gốc, §4 và §5.4.3](https://arxiv.org/html/2610.01028v1) · [Thư mục tài liệu tham khảo R4](../paper_ot_diagnostics/references.bib) · [Giới hạn của R4](../paper_ot_diagnostics/sections/07_limitations_conclusion.tex)

## 5. Storyboard cho bên làm visual

Nếu dựng **một hình giải thích**, ưu tiên các khung 1, 4 và 5. Nếu dựng deck hoặc poster, dùng đủ năm khung. Mỗi dòng dưới đây có một câu người xem cần hiểu sau khi nhìn.

| Khung | Bố cục và chi tiết cần thể hiện | Câu kết đặt ngay dưới hình |
|---|---|---|
| **1. Shortcut, composite và ma trận nhóm** | Vẽ xe tách nền + ảnh bối cảnh → composite. Kế bên là ma trận 4 hàng xe × 8 cột cảnh, hoặc hình 2×2 thu nhỏ có ghi *schematic*. Dùng một ô cùng lớp trên hai cảnh. Thêm nhánh NICO++ B2 với chú thích *real photos*. | **One class can contain several contexts.** |
| **2. POTER dùng Ref như thế nào** | Hai luồng Train và Ref vào feature space, hai tập chỉ nối trong cùng lớp. Đặt $T$ trước các thanh xác suất. Ref trỏ vào chấm điểm và validation trỏ vào checkpoint. | **The reference guides which training images receive larger sampling weights.** |
| **3. Tại sao 43% cần mẫu số** | Vẽ lớp 900 ảnh và lớp 100 ảnh cùng nhận 50% lượt rút. Sau đó đánh dấu trần 1.170,73 trên thước **ESS tuyệt đối** của truck-rare, cùng hai mốc 860 và 503,41. Gắn nhãn mẫu số cho 43%. | **The attainable ESS depends on class counts under class-balanced draws.** |
| **4. A/B/C đổi gì** | Mỗi cột là một nhánh, mỗi ô chứa ảnh có ID cố định. Trọng số là token riêng đặt trên ảnh. A giữ nguyên, B di chuyển token trong cùng ô, C cho token di chuyển giữa các ô của cùng lớp. Dải ngang bên dưới ghi mọi nhánh cùng weight multiset, class masses, ESS và expected total image coverage. Gắn thêm nhãn **B preserves each group's weight multiset**. | **A–B changes which images receive weight inside a group while preserving that group's sampling distribution of weight values.** |
| **5. Thay đổi kết quả học** | Hai facet đặt cạnh nhau cho truck-rare và B2. Mỗi facet có A, B, C, hiện điểm từng seed, vạch mean và đường nối cùng seed. Nếu vẽ chênh lệch, có đường 0 và cùng thang trục trong hai facet. A đánh dấu *historical*. | **Original assignment yields higher WGA in all observed A–C and A–B pairs.** |

**Dữ liệu minh họa cho khung 4.** Dùng một lớp có tám ảnh, hai nhóm bốn ảnh. Ở A, ghi theo thứ tự ID các giá trị $(0{,}20;0{,}20;0{,}20;0{,}05)\mid(0{,}20;0{,}05;0{,}05;0{,}05)$. Ở B, chuyển thành $(0{,}05;0{,}20;0{,}20;0{,}20)\mid(0{,}05;0{,}05;0{,}05;0{,}20)$. Ở C, minh họa một hoán vị thành $(0{,}20;0{,}05;0{,}20;0{,}05)\mid(0{,}20;0{,}05;0{,}20;0{,}05)$. Tổng xác suất hai nhóm là **0,65 / 0,35** ở A và B, **0,50 / 0,50** ở C. ESS luôn xấp xỉ **5,88**. Ghi *Illustrative probabilities* cho ví dụ này.

### Số thật cho khung 5

| Bộ | WGA A / B / C, trung bình (%) | A–C WGA từng seed (pp) | A–B WGA từng seed (pp) | A–C / A–B WGA trung bình (pp) | A–C / A–B Worst-4 trung bình (pp) |
|---|---|---|---|---|---|
| Truck-rare | 67,78 / 53,33 / 41,85 | +17,78 / +31,11 / +28,89 | +4,44 / +16,67 / +22,22 | +25,93 / +14,44 | +17,22 / +11,02 |
| NICO++ B2 | 61,33 / 54,00 / 49,33 | +16 / +10 / +10 | +4 / +8 / +10 | +12,00 / +7,33 | +9,67 / +5,17 |

Từng bộ giữ $E/E_{\max}=43\%$ giữa A/B/C. Số ảnh phân biệt kỳ vọng mỗi epoch là **918** trên truck-rare và **2.289** trên B2. Xác suất lấy mẫu nhóm xung đột trên truck-rare là **10,18 / 10,18 / 3,43%** và trên B2 là **24,46 / 24,46 / 17,62%**, theo thứ tự A/B/C. Giá trị C là trung bình ba seed.

Nếu vẽ dải bất định, dùng **descriptive 95% paired t intervals, $n=3$ per allocation**. A–C là **8,18 đến 43,67 pp** trên truck-rare và **3,39 đến 20,61 pp** trên B2. A–B là **−8,15 đến 37,04 pp** và **−0,26 đến 14,92 pp**. Hiện cả ba điểm để người xem thấy chiều của các cặp đã chạy và khoảng bất định chứa 0 ở A–B. B–C đổi nhiều thuộc tính nhóm cùng lúc. Caption nên giữ nguyên diễn giải ở mức đối chiếu hai phép hoán vị.

[Dữ liệu từng nhánh và seed](../revision_ot_diagnostics/evidence/abc_retraining/abc_run_metrics.csv) · [Các cặp seed](../revision_ot_diagnostics/evidence/abc_retraining/abc_paired_results.csv) · [Thống kê đối chiếu và khoảng t](../revision_ot_diagnostics/evidence/abc_retraining/abc_paired_summary.csv) · [Hình A/B/C hiện có](../paper_ot_diagnostics/figures/direction1_abc_retraining.pdf)

### Nếu cần một hình phụ về audit CPU

Dùng hai phần riêng. Phần trên là cột chồng giữa và trong nhóm theo $C_{\mathrm{ref}}$. Phần dưới là điểm Matched và trung bình/phân vị của 1.000 hoán vị trong lớp. Matched dành **10,18%** và **24,46%** xác suất rút cho nhóm xung đột, so với hai trung bình hoán vị **4,00%** và **17,18%**. Phần trong nhóm chiếm **72,1%** và **91,2%** *của độ tập trung tăng thêm từ Nominal sang Matched* khi tổng hợp theo $C_{\mathrm{ref}}$. Gắn nhãn *CPU, no retraining* cho phân phối hoán vị này. Bảng WGA ở khung 5 đến từ các mô hình đã huấn luyện riêng. [Hình audit hiện có](../paper_ot_diagnostics/figures/direction1_allocation.pdf) · [Số nguồn của audit](../revision_ot_diagnostics/evidence/audit_a_permutation/report_table.csv)

Nếu cần kể tiếp về chọn nhiệt độ, dùng hình phụ riêng. Hai lưới đã chạy chọn $T=1$ trên truck-rare và $T=3{,}36$ trên B2, đều ở đầu mút lưới. Cấu hình thắng theo validation đạt test WGA **+3,33 pp** so với Matched trên truck-rare và **−4,00 pp** trên B2. Hình này thể hiện lựa chọn trên **hai lưới hữu hạn đã chạy**. Đánh dấu rõ những nhiệt độ có validation nhưng thiếu test. [Kết quả lựa chọn nhiệt độ](../revision_ot_diagnostics/evidence/direction1_optimization/temperature_selection.csv) · [Hình đường đi của sampler](../paper_ot_diagnostics/figures/direction1_temperature_full.pdf)

## 6. Tài sản bàn giao và yêu cầu đầu ra

- **Hình và bảng hiện có.** Bản chính có Hình 1 về audit phân bổ và Hình 2 về retraining. Bản mở rộng có bảng từng nhóm, gồm 32 ô truck-rare và 36 ô B2. Có thể dùng các hình hiện có làm bản đối chiếu số liệu. [Ma trận và ảnh mẫu RoadVehicles](../paper_ot_diagnostics/figures/fig_dataset_grid_4x4.pdf) · [Bản mở rộng R4](../paper_ot_diagnostics/extended.pdf) · [Bảng nhóm truck-rare](../revision_ot_diagnostics/evidence/abc_retraining/abc_group_details_truck_rare.csv) · [Bảng nhóm B2](../revision_ot_diagnostics/evidence/abc_retraining/abc_group_details_nico_b2.csv)
- **Hình bàn giao.** Xin một hình tổng quan có thể đọc ở kích thước bài báo, một hình A/B/C có thể sửa số trực tiếp từ nguồn và caption tiếng Anh cho từng hình. Xuất PDF vector, PNG để duyệt và file nguồn chỉnh sửa, ví dụ Figma, PowerPoint hoặc mã vẽ. Dùng ảnh mẫu đã được chủ dự án duyệt hoặc hình minh họa có ghi rõ. Gắn nguồn cho mọi ảnh thực tế.
- **Quy ước.** Dùng một màu và ký hiệu cho mỗi nhánh xuyên suốt. Ví dụ A xanh đậm, B xanh lục lam, C cam. Dùng thêm ký hiệu seed để người xem đọc được khi in thang xám. Với ma trận nhóm, có thể dùng viền hoặc họa tiết riêng cho aligned/neutral/conflicting để tránh trùng nghĩa với màu nhánh. Dùng **%** cho accuracy và xác suất, **pp** cho chênh lệch. Ghi *expected* cạnh độ phủ. Nếu dùng biểu đồ cột, neo về 0. Nếu dùng biểu đồ điểm với trục thu hẹp, ghi rõ giới hạn và giữ cùng thang giữa hai facet.
- **Caption kiểm tra cuối.** Đọc hình phải nhận ra **A là Global Matched lịch sử**, B xáo trong nhóm, C xáo trong lớp, mỗi bộ có ba cặp seed, test cân bằng theo nhóm. Hình cần phân biệt 43% của $N$ với 43% của $E_{\max}$ và số lượt rút với số ảnh phân biệt kỳ vọng.
- **Khi gửi cho bên dựng hình.** Gửi tài liệu này kèm PDF chính R4, hai hình PDF hiện có và ba CSV ở cuối mục 5 để người nhận mở được các nguồn ngoài repo. Gửi bản mở rộng nếu họ dựng thêm ma trận nhóm hoặc hình phụ. [Handoff thí nghiệm để tra giao thức và tái lập](POTER_DIRECTION1_ABC_EXPERIMENT_HANDOFF.md)
