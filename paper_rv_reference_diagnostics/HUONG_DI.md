# Chốt hướng bài RoadVehicles

**Câu hỏi của bài.** Khi nhiều bối cảnh xung đột cùng góp vào tập tham chiếu của một lớp, làm sao biết trọng số OT đang tập trung đến mức nào, đưa lượt học đến đâu và có chuyển được lựa chọn nhiệt độ sang phân bổ khác hay không?

**Quyết định.** Viết một bài chẩn đoán thực nghiệm về POTER trên RoadVehicles. Benchmark là công cụ đo. Hiệu chỉnh ESS và Fast-DRO là các can thiệp đã có đối chứng. NICO++ kiểm tra phần có thể quan sát trên ảnh thật. Mục tiêu công bố là một khảo sát có phép đo mới và giới hạn rõ. Kết quả nhận bài còn phụ thuộc hội nghị và phản biện.

## Vì sao chọn hướng này

| Hướng cân nhắc | Bằng chứng hiện có | Quyết định biên tập |
|---|---|---|
| Thuật toán tối ưu POTER | Cấu hình hiệu chỉnh tăng mạnh so với mặc định. Trên Hard với ref tách riêng, Global đạt 79,63% WGA và Per-Class đạt 80,37%. Dò nhiệt độ trực tiếp thắng Matched trên truck-rare. | Trình bày thuật toán cùng các baseline mạnh. Tuyên bố về ưu thế riêng của Per-Class vượt quá bằng chứng. |
| Benchmark độc lập | Có 32 ô, tập test cố định, ID nguồn và hình cắt dùng lại. Kiểm tra ảnh mù và quyền phân phối bộ ảnh còn mở. | Dùng RoadVehicles làm trung tâm thiết kế và mô tả cụ thể điều người đọc có thể tái lập. |
| Chẩn đoán OT lấy mẫu theo ref | Có đối chứng giữ chung điểm OT và loss, các lần dò nhiệt độ có log validation, cùng dự đoán ghép được theo hình cắt. | Chọn hướng này. Mỗi kết luận đi cùng một phép so sánh và một giới hạn. |

## Ba kết luận khóa trong bản thảo

1. **Mẫu số của ESS.** Trên NICO++ B2, 43% tổng số ảnh tương ứng 80,63% trần ESS khi cân bằng lớp. Matched đạt đúng 43% trần. Giữ cả kết quả âm trên NICO++ parent.
2. **Độ phủ và phản ứng theo bối cảnh.** Một nhóm có 190 ảnh vẫn có thể chỉ được thấy khoảng 14 ảnh khác nhau mỗi epoch theo kỳ vọng. Trên 391 hình cắt đủ hai vai trò nền, ERM đạt 93,69%/81,59% và POTER mặc định đạt 80,26%/87,34% ở nền thuận/xung đột. Hai phân tích dùng hai giao thức khác nhau. Chúng trả lời hai câu hỏi bổ sung. So sánh ảnh ghép giữ nguyên hình cắt, còn vị trí và tỷ lệ có thể đổi.
3. **Nhiệt độ và lựa chọn mô hình.** Ở cùng Fast-DRO, dò ba nhiệt độ thắng Matched 3,33 điểm WGA trên truck-rare và thua 4,00 điểm trên B2. Hai lưới đều chọn biên. Mười ảnh validation mỗi nhóm khiến nhiều checkpoint hòa trên B2. Dữ liệu chưa xác định nguyên nhân đảo hạng.

## Việc tiếp theo trước khi gửi bài

**Kiểm tra độ tin cậy của nhãn trên 391 hình cắt.** Hình minh họa chọn theo ID, độc lập với dự đoán, chứa một cặp mang nhãn truck trong đó người là vật thể nổi bật và khó nhận ra xe tải. Kiểm hash, ID hay độ tương phản không giải quyết được vấn đề này. Đây là việc có thể làm thay đổi kết luận chính của bài.

1. Dùng hai bản riêng của `visibility_review_local.zip` cho hai người chấm độc lập. Gói chứa đủ 883 ảnh thuận/xung đột thuộc 391 hình cắt và phiếu trống. Thứ tự đã xáo; mã ảnh không tiết lộ nhãn cũ, vai trò nền, cặp hay dự đoán. Khóa điều phối ở `visibility_coordinator_key.csv` được giữ riêng. Chỉ sử dụng nội bộ.
2. Khóa hai phiếu rồi mới đối chiếu manifest. Báo tỷ lệ đồng thuận, số không nhận diện được và số lệch nhãn theo lớp và vai trò nền. Giữ bảng chính trên toàn bộ 391 hình cắt. Bảng nhạy cảm dùng tiêu chí đặt trước: chỉ giữ những ảnh mà cả hai người chọn đúng lớp ghi nhận và đánh dấu nhìn rõ, sau đó chỉ ghép hình cắt còn ít nhất một ảnh ở mỗi vai trò. Báo số hình cắt còn lại theo từng lớp và toàn bộ gap theo seed.
3. Nếu tập đủ điều kiện vẫn cho gap ERM dương và POTER mặc định âm ở cả ba seed, với cả hai cách cho trọng số (mỗi hình cắt hoặc mỗi lớp như nhau), báo hiện tượng trên cả hai tập và khoảng bất định. Nếu điều kiện không còn đạt hoặc tập còn lại quá nhỏ để diễn giải, đưa gap theo nhãn lưu trữ xuống phân tích thăm dò, dùng kiểm định ESS và đối chứng nhiệt độ làm kết quả chính. Không chọn lại ảnh minh họa hay thay tiêu chí sau khi xem dự đoán.

**Điểm dừng của vòng sửa này:** có hai phiếu đã khóa, bảng độ nhạy và bản thảo phản ánh đúng kết quả. Các run cũ đủ để tính lại mọi chỉ số; bước này chỉ cần chấm ảnh và tính toán.

## Phép thử ref cho vòng nghiên cứu kế tiếp

**Thay độ phủ bối cảnh của ref ở cùng ngân sách nhãn.** Đây là mắt xích gần nhất với động cơ ban đầu của POTER mà bản hiện tại chưa can thiệp trực tiếp. Để sau quyết định về chất lượng nhãn. Việc này không phải điều kiện để báo kết quả hiện có với ref cố định.

- **Đã chuẩn bị.** Trên 420 ảnh thuộc ref RoadVehicles đã tách nguồn, file `reference_pilot_ids.csv` chứa 15 vòng so sánh, mỗi vòng có ba danh sách 140 ảnh. Mỗi danh sách dùng 30 ảnh car, 30 motorcycle, 30 truck và 50 bicycle. Ref rộng lấy 10 ảnh ở mỗi ô trong 14 ô xung đột. Ref hẹp bỏ một ô mỗi lớp và phân bổ lại ảnh vào 10 ô còn lại. Mỗi ô của cùng lớp bị bỏ số lần bằng nhau. Ref rộng thứ hai thay toàn bộ ID trong từng ô để đo mức thay đổi chỉ do chọn ảnh khác. Các danh sách dùng chung pool và các vòng có trùng ảnh.
- **Phép kiểm đầu tiên.** Trên manifest truck-rare đã khóa, giữ nguyên backbone trích feature, ảnh train, điểm chuẩn hóa, cap, khối lượng mỗi lớp và mục tiêu Matched. Tính lại điểm OT với từng ref, rồi giải lại nhiệt độ. Chỉ số chính là tổng xác suất rút các ảnh train thuộc bốn ô bị bỏ khỏi ref ở vòng đó. Đo cùng bốn ô trong cả ba nhánh. Báo thay đổi theo từng vòng, từng lớp và độ dịch chuyển xác suất trên toàn bộ ảnh train.
- **Quyết định trước khi xem kết quả.** Với từng vòng, lấy trị tuyệt đối của chênh khối lượng bốn ô giữa ref rộng và hẹp, đối chiếu với chênh giữa hai ref rộng. Chỉ xem xét chạy GPU nếu trung vị của chênh rộng–hẹp đạt ít nhất 1 điểm phần trăm và vượt trung vị của đối chứng đổi ảnh. Mốc 1 điểm là ngưỡng dùng ngân sách do tác giả đề xuất. Đây là phép sàng lọc mô tả. Nếu đạt, chọn vòng gần trung vị nhất để tránh chọn hiệu ứng lớn nhất, rồi chạy hai nhánh với cùng ba seed, loss và checkpoint rule. Khóa metric accuracy trung bình của bốn ô trước khi train, báo thêm WGA, Avg và kết quả mọi ô. Nếu chưa đạt, hoàn tất bài với ref cố định và báo kết quả sàng lọc đúng phạm vi.
- **Tình trạng.** Đã kiểm số ảnh, số ô, ngân sách từng lớp, ID duy nhất trong từng danh sách và component tách khỏi validation chọn checkpoint. Các kết quả OT và WGA của pilot còn chưa đo.

## Dữ liệu để kiểm lại bản thảo

Các đường dẫn lấy từ gốc repo. Bảng ESS lấy từ `revision_ot_diagnostics/evidence/handoff_main_results.csv`, khoảng bất định từ `conditional_uncertainty.csv` cùng thư mục. Bảng nhiệt độ dùng `revision_ot_diagnostics/extracted/blockc_temp9/summaries/` và `revision_ot_diagnostics/extracted/nico_b2_e2/`. Số liệu theo hình cắt lấy từ `revision_roadvehicles/paired_foreground_context.csv`, được dựng bằng `paired_foreground_context.py` từ manifest và 12 file dự đoán. Số nhóm tăng, bằng và giảm lấy từ `revision_ot_diagnostics/evidence/nominal_matched_group_changes_by_seed.csv`. Các số về độ phủ lịch sử lấy từ `revision_roadvehicles/source_exposure.csv`.

Nguồn LaTeX và hai hình PDF có trong gói Overleaf. Từ repo, chạy `paper_rv_reference_diagnostics/make_figure.py` để dựng hình và `prepare_reference_pilot.py` trong cùng thư mục để dựng lại danh sách ref. Gói LaTeX chứa minh họa ảnh ghép dùng để đọc và phản biện nội bộ. Cần xác minh điều kiện sử dụng ảnh trước khi công bố công khai.
