# Chọn hướng bài báo từ bằng chứng hiện có

**Quyết định ngày 07/12/2026.** Nếu chỉ đầu tư cho một bản nộp trong ngắn hạn, chọn **Diagnostics**. RoadVehicles có tiềm năng thành đóng góp độc lập lâu dài hơn nếu nhóm chứng minh chất lượng ảnh, hoàn thành một thực nghiệm có đối chứng và cung cấp được bộ dữ liệu hoặc quy trình dựng lại. Dual-χ² đã tiến xa nhất về triển khai thuật toán. Các so sánh cùng loss lại khiến tuyên bố về ưu thế riêng của per-class khó bảo vệ.

## So sánh như một reviewer

Điểm dưới đây là đánh giá giả lập trên thang 10 đối với bản đang có, không phải xác suất được nhận hay tiêu chuẩn chính thức của CORE. Điểm 5/10 trong handoff thuộc về bản RoadVehicles trước sửa.

| Bản thảo | Điểm hiện tại | Kết quả có sức nặng nhất | Phản biện quyết định |
|---|---:|---|---|
| Diagnostics | 6/10, nghiêng weak accept nếu venue coi trọng phân tích thực nghiệm | Khi giữ CE, Hard tăng 15,56 điểm WGA, cả 32 nhóm tăng độ phủ, nhưng 15 nhóm giảm accuracy. NICO++95 cũng có nhóm đi lùi khi WGA tăng. | Phân tích hậu nghiệm, một họ backbone, hai chính sách cùng thay đổi nhiều trọng số. Chưa biết tăng độ phủ trong một nhóm ở cùng sampling mass có làm thay đổi kết quả hay không. |
| RoadVehicles | 5,5–6/10, borderline | 32 nhóm, cùng ảnh test, provenance ở mức nguồn. Đã chỉ ra cả tình huống có 190 ảnh nhưng ít được thấy và tình huống chỉ có 2 ảnh để lấy. | Chất lượng ảnh và quyền tiếp cận là tiêu chí cốt lõi của benchmark. So sánh một với hai nền trội mới chỉ có ma trận. Chênh lệch Moderate/Hard đồng thời đổi số ảnh và sức dự đoán của nền. |
| Dual-χ² POTER | 5–5,5/10 nếu định vị là đóng góp thuật toán | NICO++95 đạt 60,00% WGA so với 46,67% của class-balanced Fast-DRO. Moderate đạt 84,07% so với 83,33% ERM. | Khi giữ Fast-DRO, matched-global đạt 59,33% trên NICO++95, còn fixed α đạt 81,48% trên Hard so với Dual 80,37%. Sweep 1×/2×/4× cho chênh lệch Dual trừ matched-global lần lượt +2,22/−0,37/−1,85 điểm. |

Nếu ưu tiên kết quả đã kiểm chứng, kết luận đáng đưa lên abstract là sự khác biệt giữa **số ảnh khả dụng, số nguồn được thấy và accuracy từng nhóm**. Nếu ưu tiên một tài nguyên để cộng đồng dùng lâu dài, phần quyết định sẽ là khả năng tái tạo benchmark và thay đổi topology có kiểm soát. Hai bản mới dùng chung dự đoán, ví dụ downtown/car và sweep. Ở thời điểm này nên xem là hai lựa chọn bản nộp. Muốn phát triển cả hai thành công trình độc lập, bài benchmark cần kết quả topology và đánh giá dữ liệu riêng, còn bài diagnostics cần một can thiệp cơ chế hoặc tái lập ở dữ liệu ngoài với trọng số theo ảnh.

## Kiểm chứng và bổ sung

Handoff gọi bản RoadVehicles cũ là `main(1).pdf`. File tên gần nhất trong Downloads, `main (1).pdf`, thực tế là bài về prototype ensembles trên Waterbirds, 14 trang. Mình dùng bản nguồn RoadVehicles trong workspace đúng chủ đề, cùng dữ liệu và log tại đây. Bản benchmark đã sửa có 9 trang, bản Diagnostics có 8 trang, tính cả tài liệu tham khảo.

| Câu hỏi từ handoff | Việc đã làm | Phạm vi kết luận |
|---|---|---|
| Kết quả chính có khớp log? | Tính lại Avg/WGA từ 105 file dự đoán, ghép theo ID và nhãn, đối chiếu số chính thức sai số dưới 0,001 điểm phần trăm. Lưu kết quả theo seed và theo nhóm. | Xác nhận kết quả của những checkpoint đã lưu. Đây là nhiều phương pháp trên cùng test, không phải 105 lần tái lập độc lập. |
| Dưới phơi nhiễm có phổ biến? | Khôi phục 44.800 xác suất từ ảnh thật cho 4 chính sách trên Hard và Moderate. Dùng 256 dòng nhóm để tính khối lượng, ESS, số ảnh/foreground instance/ảnh nguồn foreground/nền khác nhau kỳ vọng. | Hard mặc định có 9/32 nhóm nhận dưới nửa khối lượng của uniform, per-class còn 1. Moderate tương ứng 14 và 0. Xác suất khôi phục offline sai khác nhỏ với log cũ. Không có chuỗi ảnh SGD lịch sử. |
| WGA có che khuất trade-off? | Đối chiếu CE với CE, dùng cùng các ảnh test và báo cả 32/36 nhóm. Trên Hard WGA 62,22% → 77,78%, trung bình bốn nhóm thấp nhất 69,17% → 80,56%. | Hard có 17 nhóm tăng và 15 giảm. Xe hơi/downtown +20,37 điểm trong khi xe đạp/downtown −18,15 điểm. NICO++95 có 25 tăng, 4 bằng và 7 giảm. |
| Có phụ thuộc cách đếm test không? | 2.000 lần lấy trọng số Poisson ghép cặp trên từng trục ID cho Hard. Khoảng percentile 95% của chênh lệch WGA là [5,51; 23,06] theo ảnh, [5,64; 22,85] theo nguồn foreground và [5,38; 22,64] theo nguồn background. | Các khoảng điều kiện theo mô hình đã train. Mỗi lần chỉ gom cụm một trục, chưa đo biến động khi thay tập train. |
| Có tách ref và selection được không? | Tìm được partition trên 970 thành phần liên thông của validation theo bốn ID đã ghi nhận. Mỗi phía 30 ảnh/nhóm, 960 ảnh/phía, 420 ảnh conflicting ở phía reference. | Có file phân bổ thật. Kết quả đã công bố trong project dùng 840 ảnh ref đồng thời nằm trong selection. Khi retrain phải kiểm soát cả kích thước ref. |
| Có thiết kế đối chứng một/hai nền trội được không? | Hai ma trận khả thi trong pool, cùng N=2.000, 500 ảnh/lớp, 250 ảnh/nền, sàn 12, Bayes từ nhãn nền 56,8%. Cặp nền chính mỗi lớp từ 214/70 thành 142/142. | Là phép thử khả thi về số lượng. MI còn 0,590/0,429 bit, histogram khác, và chưa có ảnh được lấy/huấn luyện cho cặp này. Chưa đạt thiết kế Hard N=4.000, Bayes 80% của handoff. |
| Có đánh giá bên ngoài? | Trên NICO++95, CE→CE tăng từ 32,67% lên 51,33% WGA. Chênh lệch tính từ dự đoán chưa làm tròn là +18,67 điểm. Đã đối chiếu ESS cấp lớp và phân bố accuracy theo 36 nhóm. Waterbirds minh họa độ nhạy theo target. | Chưa có phép đếm số nguồn duy nhất của NICO++95. NICO là bằng chứng về phản ứng khác nhau giữa các nhóm trên ảnh thật. |
| Hạn chế do thiếu dữ liệu hay do sampler? | Ở 4×, car/construction chỉ có 2 ảnh. Hai sampler đạt 1,722 và 1,741 ảnh khác nhau kỳ vọng. Chênh lệch WGA theo seed là 0, 0, −5,56. | Giới hạn độ đa dạng là quan sát chắc chắn. Hiệu quả khi mua/thêm ảnh mới cần phép thử thêm nguồn so với lặp. |
| Chất lượng và khả năng phát hành? | Đã đối chiếu không giao nguồn foreground, instance, background và hash ảnh đầu ra giữa các split. Chọn ngẫu nhiên có phân tầng 320 ảnh, cấp blind ID và tạo phiếu trống. | Chưa có nhãn của người chấm. 25 cờ heuristic trong audit cũ không phải 25 lỗi ngữ nghĩa đã xác nhận. Chưa xác minh quyền phát hành ảnh và chưa thử tải/dựng lại từ ngoài project. |

## Thí nghiệm đáng chi phí nhất

1. **Cho Diagnostics**, khóa một phép can thiệp trên Hard. Chọn nhóm ít phơi nhiễm bằng train/ref và validation, ấn định xác suất tổng từng lớp và từng ô, rồi chỉ thay phân phối trong ô để tạo hai mức số nguồn duy nhất kỳ vọng. Giữ loss, số bước, backbone, augmentation, kích thước reference và checkpoint rule giống nhau. Dùng split ref/selection mới cho cả hai nhánh và nhiều train manifest độc lập, ghép seed giữa nhánh. Báo cả kết quả khi độ phủ đổi mà accuracy giữ nguyên hoặc giảm. Một kiểm tra bổ sung độc lập trên NICO dùng vector xác suất từng ảnh sẽ có giá trị lớn hơn dò thêm một giá trị τ.
2. **Cho RoadVehicles**, ưu tiên hai người chấm mù độc lập trên 320 ảnh, probe full/foreground-only/original-background-only với cùng giao thức và kiểm tra khả năng phân phối hoặc tái dựng từ nguồn. Tiếp theo mới huấn luyện cặp ma trận cùng ngân sách, đổi cặp nền trội và lặp manifest. Chốt trước dùng kết quả nào làm tiêu chí, báo cả phần MI chưa match. Nếu chỉ chạy được một cặp, kết luận về hai phân bổ cụ thể.
3. **Cho Dual**, giữ các kết quả NICO và sweep làm case study. Phép so sánh phù hợp nếu tiếp tục bài phương pháp là fixed, matched-global và per-class cùng loss, cùng reference và implementation. Moderate hiện thiếu một seed FP16 cho fixed α và có một seed cho Auto-ESS-only. Tránh gộp với FP32 để đủ ba seed. Ở 4×, cần đổi lớp thiểu số và thêm train manifest trước khi diễn giải thứ hạng.

## Đọc và chạy lại

Hai bản tiếng Anh đặt ở `paper_roadvehicles/main.tex` và `paper_sampling_diagnostics/main.tex`. Hình toàn bộ 32 ô ở bài benchmark. Hình đối chiếu từng nhóm trên hai dataset và bảng nguồn khác nhau theo epoch ở bài diagnostics. Các lệnh dưới chạy từ gốc repo trong môi trường Python có các dependencies của project.

```powershell
.venv/Scripts/python.exe revision_roadvehicles/check_results.py
.venv/Scripts/python.exe revision_roadvehicles/rebuild_exposure.py
.venv/Scripts/python.exe revision_roadvehicles/make_figures.py
.venv/Scripts/python.exe revision_roadvehicles/join_group_results.py
.venv/Scripts/python.exe revision_roadvehicles/validation_design.py
tectonic paper_roadvehicles/main.tex
tectonic paper_sampling_diagnostics/main.tex
```

- `evidence.json` ghi hash đầu vào, phiên bản Python, Git HEAD, hai ma trận đầy đủ và các khoảng độ nhạy. Thư mục làm việc gồm cả kết quả local ngoài Git. Cần CSV dự đoán, JPEG gốc, metadata, ResNet-50 ImageNet V1 và code/data của project để dựng lại từ đầu.
- `metrics_by_seed.csv` và `accuracy_by_group_seed.csv` chứa số liệu chưa làm tròn. `sampling_probabilities.csv.gz`, `source_exposure.csv`, `unique_sources_per_epoch.csv`, `paired_hard.csv` và `exposure_and_ce_outcomes.csv` lưu các mức tổng hợp. Trong bảng ghép, ô trống chỉ kết quả chưa có cho đúng policy/seed hoặc draw sequence chưa được ghi.
- `proposed_validation_split.csv` là split đề xuất đã kiểm tra theo ID. `human_audit_images.zip` chứa 320 JPEG mã hóa tên bằng blind ID và phiếu trống dùng nội bộ. Mỗi người chấm nhận một bản riêng, tự gán nhãn xe và nền khi chưa biết nhãn dự kiến. Cột visibility có thể dùng ba mức rõ, một phần, không xác định. Ghi dấu hiệu halo và xe phụ riêng. Điều phối viên giữ `human_audit_coordinator_key.csv`, so kết quả với manifest, báo tỷ lệ đồng thuận, κ cho nhãn loại và tỷ lệ lỗi kèm bất định. Rà riêng các ảnh bị heuristic đánh dấu. Trước khi chấm chính thức, thống nhất định nghĩa các mã và dùng ví dụ ngoài mẫu để tập huấn.
