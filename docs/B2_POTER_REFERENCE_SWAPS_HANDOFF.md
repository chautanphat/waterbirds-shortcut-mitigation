# Handoff · Chuyển trọng số lấy mẫu của POTER trên NICO++ B2

**Câu hỏi nghiên cứu.** Có thể lấy lại một phần lợi ích của Fast-DRO bằng cách chọn lại *ảnh nào được lấy mẫu thường xuyên*, rồi huấn luyện bằng cross-entropy lấy trung bình không? Đây là phép thử trên một nhóm ảnh của NICO++ B2. Hai cấu hình mới đã có notebook và chưa có kết quả train.

## Vì sao thử cách này?

POTER dùng tập tham chiếu để tính xác suất rút từng ảnh train. Cross-entropy lấy trung bình cho mỗi lượt ảnh trong minibatch cùng hệ số loss. Fast-DRO điều chỉnh hệ số này theo loss hiện tại, sau khi sampler đã rút ảnh.

Với cùng sampler POTER trên B2, chuyển từ cross-entropy lấy trung bình sang Fast-DRO nâng **accuracy trung bình của sáu nhóm `airways` từ 61,93% lên 77,47%** và **độ chính xác nhóm thấp nhất trên đủ 36 nhóm từ 47,20% lên 59,60%** qua năm seed. [Kết quả từng seed](../revision_ot_diagnostics/evidence/b2_replication/p0_p1_comparison/AUDIT_P0_P1_B2.md)

Bảng dưới ghi cách Fast-DRO phân bổ trọng số loss trong **`airways/outdoor`** khi replay trên checkpoint đã train bằng cross-entropy lấy trung bình và trên batch do POTER rút.

| Xác suất rút theo POTER gốc | Hệ số Fast-DRO trung bình mỗi lượt xuất hiện | Thay đổi phần trọng số trong toàn batch |
|---|---:|---:|
| 20% ảnh ít được rút nhất | 2,53× | +0,78 điểm phần trăm |
| 60% ảnh ở giữa | 1,59× | +3,20 điểm phần trăm |
| 20% ảnh được rút nhiều nhất | 0,15× | −6,04 điểm phần trăm |

Hệ số 1× tương ứng với chia đều trong batch. Fast-DRO chuyển ảnh hưởng khỏi các ảnh POTER ưu tiên nhất tại các checkpoint đã đo. ESS của phần trọng số loss tích lũy theo ảnh trong `airways/outdoor` đi từ 151,9 xuống 146,3 trên 317 ảnh. Vì thế phép thử tập trung vào **ảnh nào nhận trọng số**. Replay quan sát phân bổ tại checkpoint cố định. Nó chưa xác định việc phân bổ đó gây ra mức tăng accuracy khi train.

## Notebook thay đổi gì?

**Ví dụ trực giác.** Trong một cặp ảnh cùng nhóm, giả sử POTER gán 4 đơn vị trọng số cho ảnh X và 1 đơn vị cho ảnh Y. Sau khi đổi chỗ, X còn 1 và Y được 4. Nhóm vẫn có tổng 5 đơn vị và cùng bộ giá trị `{4, 1}`. ESS của sampler, tính từ độ tập trung của các xác suất lấy mẫu, giữ nguyên. Điều thay đổi là ảnh nào xuất hiện thường xuyên.

1. **Chấm điểm bằng tập tham chiếu.** Trích embedding bằng ResNet-50 ImageNet cố định cho 317 ảnh train `airways/outdoor` và 300 ảnh tham chiếu thuộc các nhóm xung đột đã dùng cho POTER. Với mỗi lớp, tính cosine similarity trung bình của năm ảnh tham chiếu gần nhất. Lấy điểm của lớp thật trừ điểm cao nhất trong các lớp khác. Điểm cao nghĩa là ảnh gần lớp thật hơn so với lớp dễ nhầm nhất theo embedding này. Việc chọn ảnh dùng tập train và tập tham chiếu, với quy tắc cố định trước khi xem test mới.
2. **Chuyển trọng số theo điểm tham chiếu.** Trong 64 ảnh POTER rút nhiều nhất, chọn 16 ảnh có điểm thấp để cho trọng số. Trong 253 ảnh còn lại, chọn 16 ảnh có điểm cao để nhận. Hoán đổi trọng số của từng cặp.
3. **Chuyển trọng số ngẫu nhiên có ghép xác suất.** Giữ cùng 16 ảnh cho. Với mỗi ảnh nhận ở cách theo tham chiếu, chọn ngẫu nhiên một ảnh khác trong năm ứng viên còn lại gần nhất về log xác suất rút ban đầu, cùng dải xác suất thấp hoặc giữa. Cách này giúp hai nhánh chuyển trọng số với mức tương tự. Đối chiếu mức chuyển thực tế trong `weight_swap_pairs.csv`.

Cả hai cách giữ nguyên tổng xác suất rút của từng nhóm, tập giá trị trọng số trong từng nhóm, ESS và số ảnh phân biệt kỳ vọng trong một epoch. Hai mô hình train bằng **cross-entropy lấy trung bình**. [Notebook Kaggle](../notebooks/OTDiag_B2_POTER_reference_swaps_CE_2xT4.ipynb)

## Chạy và đọc kết quả

- **10 lượt train mới** gồm hai cách chuyển trọng số × năm seed `41001–41005`. Mỗi lượt 100 epoch với ResNet-50. Trên **Kaggle T4 ×2**, năm lượt mỗi GPU, dự kiến **3 giờ 25 phút–4 giờ**. Log B2 trước ghi **39–45 phút/lượt**. Trích embedding cho 617 ảnh thêm vài phút dự kiến. Hai mốc POTER giữ nguyên đã đóng gói sẵn dưới dạng kết quả từng seed. Input Kaggle là ảnh Track1 của B2. [Log thời gian mốc](../revision_ot_diagnostics/evidence/b2_replication/p1_ce/run_metrics.csv)
- **Đọc so sánh theo điểm tham chiếu với ngẫu nhiên trước.** Chỉ số chính là accuracy trung bình trên sáu nhóm `airways`. Độ chính xác nhóm thấp nhất trên 36 nhóm là chỉ số phụ. Xem thêm accuracy riêng `airways/outdoor` để biết thay đổi có tập trung ở nhóm được can thiệp hay không. So từng seed, trung bình và khoảng tin cậy ghép cặp 95% trong `paired_results.csv` và `paired_summary.csv`.
- **Sau đó đối chiếu hai mốc POTER giữ nguyên.** Nếu chuyển theo tham chiếu hơn ngẫu nhiên và hơn cross-entropy lấy trung bình gốc, điểm tham chiếu có tín hiệu hữu ích để chọn ảnh nhận trọng số. Nếu hai cách chuyển cải thiện tương tự và khoảng bất định còn rộng, lợi ích riêng của điểm tham chiếu vẫn chưa rõ. Khoảng cách đến kết quả Fast-DRO cho biết cách sửa sampler thu lại được bao nhiêu lợi ích trên B2.

Notebook xuất `NICO_B2_POTER_reference_swaps_CE_results.zip` trong `/kaggle/working`.

## Ba câu hỏi nhờ người đọc phản biện

1. **Điểm tham chiếu chọn được ảnh hữu ích hay chủ yếu chọn ảnh dễ?** Hãy xem tiêu chí gần lớp thật và xa lớp khác có phù hợp với mục tiêu ưu tiên ảnh POTER ít gặp hay không.
2. **Đối chứng ngẫu nhiên có ghép đủ sát không?** Hai nhánh dùng cùng ảnh cho và cùng bộ trọng số. Xác suất ban đầu của các ảnh nhận chỉ được ghép gần đúng. Có thể kiểm tra từng cặp và tổng lượng trọng số dịch chuyển qua các seed.
3. **Phạm vi kết luận tới đâu?** Nhóm `airways/outdoor` được chọn sau khi xem replay, và can thiệp dùng nhãn bối cảnh của nhóm này. Hai cấu hình mốc đến từ các phiên huấn luyện trước. Một kết quả tốt sẽ ủng hộ cách sửa sampler trên B2 và mở đường cho kiểm tra trên nhóm hoặc dataset khác.
