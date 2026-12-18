# Hướng 1 — Mạch bài và sơ đồ bảng hình

## Luận điểm trung tâm

**ESS cho biết trọng số tập trung đến mức nào. Ma trận lớp–bối cảnh cho biết trọng số đó rơi vào nhóm nào. Validation cho biết dữ liệu hiện có phân biệt được những lựa chọn nhiệt độ nào.** Ba phép đo đi theo cùng một pipeline POTER, từ đặt mục tiêu trước huấn luyện đến đọc kết quả sau huấn luyện.

Câu hỏi của bài là cần quan sát những gì để hiểu và chọn một sampler OT cân bằng lớp khi một lớp xuất hiện trong nhiều bối cảnh. RoadVehicles 4×8 cung cấp ma trận đầy đủ, các phân bổ train được khóa, nguồn ảnh và tập test cân bằng chung. NICO++ B2 kiểm tra xem hình thái phân bổ đã thấy có xuất hiện trên ảnh thật. Đóng góp nằm ở phép đánh giá kết hợp và kết quả thực nghiệm. Trần ESS và phân rã Pearson là các công cụ để thực hiện phép đánh giá ấy.

**Tên làm việc**  
*What Effective Sample Size Misses in Class-Balanced OT Reweighting*

**Câu đóng góp dùng khi viết abstract**  
*We use RoadVehicles and a real-photo NICO++ allocation to trace class-balanced OT reweighting from its ESS target to the groups it exposes and the temperatures selected by validation. A within-class permutation audit quantifies the contribution of the saved OT assignment to conflict-group exposure at fixed concentration. Comparisons at fixed scores and loss, together with a replay of validation decisions, show how the findings change across allocations.*

## Thứ tự lập luận

1. **Đặt đúng mục tiêu tập trung.** Mở bằng bài toán từ ref của POTER sang nhiều lớp, nhiều bối cảnh. Trong phần Concentration, giải thích vì sao cân bằng lớp có thể làm $E_{\max}$ thấp hơn $N$. Cùng $E/N=43\%$ tương ứng $E/E_{\max}=73{,}46\%$ trên truck-rare và $80{,}63\%$ trên B2. Global Matched đưa cả hai về 43% trần. Giữ cặp kết quả cùng điểm OT và Fast-DRO, gồm hiệu ứng âm trên NICO++ parent. Chốt bằng câu hỏi *sau khi đặt đúng mức tập trung, trọng số lớn đang rơi vào đâu?*

2. **Phân bổ trọng số là kết quả trung tâm.** Trong phần Allocation, giải thích $1/C_{\mathrm{ref}}-1=B+W$ bằng ví dụ tám ảnh. Khi đổi Nominal → Matched, phần trong nhóm chiếm **72,1%** mức tăng trên truck-rare và **91,2%** trên B2. Đọc tiếp đối chứng hoán vị *trong từng cấu hình*, giữ nguyên đa tập trọng số mỗi lớp, ESS và tổng độ phủ ảnh kỳ vọng. Với Matched, khối lượng xung đột quan sát là **10,18%** so với trung bình hoán vị **4,00%** trên truck-rare và **24,46%** so với **17,18%** trên B2. Cả tám cấu hình đều có 0/1.000 lượt đạt mức quan sát. Phân rã cho biết độ tập trung chủ yếu tăng ở đâu. Hoán vị cho biết cách gán trọng số OT thực sự ưu tiên nhóm nào so với gán ngẫu nhiên có cùng trọng số.

3. **Chọn nhiệt độ là một quyết định khác.** Nối phân bổ với sweep CPU. Trên lưới đã thử, khi tăng $T$, ESS và độ phủ ảnh kỳ vọng tăng hoặc giữ nguyên, còn khối lượng xung đột có đoạn tăng và đoạn giảm. Sau đó mới đưa kết quả validation và test. Dò local thắng Matched **3,33 điểm WGA** ở truck-rare, thua **4,00 điểm** ở B2. Chuyển $T=1$ sang B2 thua Matched **4,67 điểm**. Hai lưới đều chọn điểm biên. Trên B2, Matched và local hòa validation WGA ở **60% trong cả ba seed**. Mười ảnh mỗi nhóm cho bước nhảy 10 điểm, nên báo luôn quy tắc phá hòa. Đây là quan sát về các ứng viên đã thử. Tác động riêng của việc tăng số ảnh validation vẫn bỏ ngỏ.

4. **Kết bài bằng cách đọc một sampler.** Báo target và trần khả đạt trước. Báo khối lượng nhóm và số ảnh/nguồn kỳ vọng khi có provenance. Cuối cùng báo kích thước nhóm validation, tie và biên lưới. Các chênh lệch accuracy chính là so sánh ghép seed ở loss cố định. Hai khoảng 95% paired-seed của WGA trên truck-rare và B2 đều chứa 0, dù cả ba chênh lệch trên mỗi phân bổ dương. WGA của các phương án hoán vị vẫn chưa được đo.

## Bài chính — hai bảng, hai hình

Các số thứ tự dưới đây là sơ đồ cho vòng viết tiếp theo. Hình rút gọn được mô tả để dàn trang sau.

| Vị trí | Nội dung chốt | Nguồn và quyết định biên tập |
|---|---|---|
| **Bảng 1 · Concentration** | Bốn dòng phân bổ. Cột $E_{\max}/N$, $E/E_{\max}$ Nominal → Matched, WGA Nominal → Matched, $\Delta$Worst-4 và $\Delta$Avg. Giữ truck-rare, car-rare, B2 và NICO++ parent. | Rút từ [bảng đối chứng hiện tại](../paper_ot_diagnostics/sections/05_unified_table.tex) và [CSV gốc](../revision_ot_diagnostics/evidence/handoff_main_results.csv). Đánh dấu ESS parent là giá trị suy từ target. Nêu seed âm của car-rare và khoảng bất định của hai kết quả trọng tâm ngay sau bảng. |
| **Hình 1 · Allocation — hình trọng tâm** | Hai phân bổ, mỗi phân bổ có hai ô hình. Ở trên là cột chồng giữa/trong nhóm cho **Nominal và Matched**. Ở dưới là xác suất nhóm xung đột quan sát, trung bình null và dải phân vị 2,5–97,5% cho chính hai cấu hình. Chú thích ghi 1.000 phép hoán vị mỗi vector và các đại lượng bất biến. | Rút từ [hình Audit A đầy đủ](../revision_ot_diagnostics/evidence/audit_a_permutation/allocation_and_permutation.png) và [bảng tám cấu hình](../revision_ot_diagnostics/evidence/audit_a_permutation/report_table.csv). Dải null mô tả các hoán vị. Đối chứng accuracy dùng dự đoán của các cấu hình đã train. |
| **Hình 2 · Cầu nối Allocation → Selection** | Hai panel truck-rare và B2. Trục ngang là $T$ log-scale, trục dọc là **xác suất rút nhóm xung đột**. Đánh dấu nhiệt độ đã train. Ghi một câu dưới hình về ESS/độ phủ và các con số B2 $T=1$ → $3{,}36$. | Lấy hàng giữa từ [hình sweep đầy đủ](../revision_ot_diagnostics/evidence/direction1_optimization/temperature_path.png). Trục test WGA nằm ở Bảng 2, vì sweep chỉ đo sampler. Nếu cần tiết kiệm trang, chuyển Hình 2 xuống phụ lục trước và giữ câu tóm tắt trong bài chính. |
| **Bảng 2 · Selection** | Năm dòng gồm Matched và local $T=1$ trên truck-rare, Matched, transfer $T=1$ và local $T=3{,}36$ trên B2. Cột rule, $T$ nếu cố định, $E/E_{\max}$, validation WGA, test WGA và số fits ở đích. Đánh dấu hai local winners ở biên lưới. | Phát triển từ [bảng Selection hiện tại](../paper_ot_diagnostics/sections/05_results.tex) và [kết quả replay](../revision_ot_diagnostics/evidence/direction1_optimization/temperature_selection.csv). Ghi rõ Matched dùng ba fits và vẫn chọn checkpoint bằng validation, local search dùng chín fits, transfer dùng ba fits ở đích và cũng nằm trong lưới B2. |

Phần Setup ghi bằng văn bản ngắn ba điều trước khi đến các bảng. RoadVehicles có 32 nhóm. Các so sánh chính giữ score và Fast-DRO cố định trong từng phân bổ. Nhãn nhóm được dùng để dựng ref, chọn checkpoint và làm audit. Chi tiết quyền truy cập nhãn theo phương pháp để ở bảng supervision phụ lục.

## Phụ lục — bằng chứng kiểm tra và kết quả mở rộng

| Hạng mục | Đưa vào phụ lục |
|---|---|
| **Trần ESS và RCC** | Hình *attainable_ess.pdf* hiện có, chứng minh đầy đủ, ví dụ nhân bản lớp và kiểm định RCC P0. Trong bài chính giữ một câu về RCC và mức TV nhỏ trên score chuẩn hóa. Giữ hình *fig1_too_sharp_too_flat.pdf* ở bản mở rộng với chú thích rõ cấu hình nào đổi cả sampler lẫn loss. [Phần ESS hiện tại](../paper_ot_diagnostics/sections/04_math_analysis.tex) · [Audit RCC](../revision_ot_diagnostics/evidence/p0_rcc_gate2_summary.json) |
| **Allocation ngoài cặp chính** | Hình bốn cấu hình Nominal/Matched/Per-class/RCC, phân rã với hai trọng số lớp, khối lượng từng lớp/nhóm và cận theo hoán vị. Hình *group_changes.png*, *conflict_enrichment.pdf* và *fig3_32group_source_audit.pdf* là kết quả mở rộng. [Hình thay đổi theo nhóm](../revision_ot_diagnostics/evidence/audit_a_permutation/group_changes.png) · [Phần kiểm kê nguồn](../paper_ot_diagnostics/sections/06_source_audit.tex) |
| **Sweep và nguồn ảnh** | Hình nhiệt độ đầy đủ 3×2, 104 yêu cầu target, clipping, miền khả thi và kiểm tra khôi phục điểm truck-rare. Giữ kiểm kê nguồn cho RoadVehicles. B2 chỉ có độ phủ theo ảnh trong audit này. [Hình 3×2](../revision_ot_diagnostics/evidence/direction1_optimization/temperature_path.png) · [Bảng khả thi](../revision_ot_diagnostics/evidence/direction1_optimization/target_feasibility.csv) |
| **Chi tiết lựa chọn và độ bất định** | Đủ ứng viên validation kể cả ứng viên thiếu test, số epoch hòa theo seed, bảng kết quả từng seed và các khoảng bất định theo seed/ảnh. Giữ ô test trống khi thiếu lượt đánh giá. [Checkpoint đã tái lập](../revision_ot_diagnostics/evidence/direction1_optimization/validation_replay.csv) · [Các khoảng bất định](../revision_ot_diagnostics/evidence/conditional_uncertainty.csv) |
| **So sánh lịch sử và provenance** | Các run CE-only, Waterbirds, Moderate/Hard, chi tiết DFR/AFR, bảng supervision và kiểm tra nguồn. Phân tích 391 hình cắt thuộc bản RoadVehicles riêng, với giới hạn về chất lượng nhãn. [Phụ lục hiện tại](../paper_ot_diagnostics/sections/08_appendix.tex) · [Ma trận quyền dùng nhãn](../paper_ot_diagnostics/sections/03_setup.tex) |

**Thứ tự khi tích hợp.** Chốt Bảng 1 và Hình 1 trước. Viết cầu nối bằng Hình 2 và kết thúc ở Bảng 2. Sau khi bốn đối tượng khớp với các đoạn văn, kiểm tra số trang từ bản biên dịch. Mốc làm việc là 15 trang LNCS gồm tài liệu tham khảo, theo định dạng bản hiện tại.

**Cách nói trong một phút.** Cùng mục tiêu ESS 43% có thể tương ứng với 73–81% trần thực tế. Đưa về cùng 43% trần vẫn chưa cho biết lượt học đến nhóm nào. Trong hai tập đã kiểm tra, phần lớn mức tập trung tăng thêm xảy ra bên trong nhóm, đồng thời OT ưu tiên nhóm xung đột rõ hơn cách gán ngẫu nhiên ở cùng đa tập trọng số. Cuối cùng, nhiệt độ chọn tốt trên một lưới có thể xếp sau cách hiệu chỉnh cố định ở phân bổ khác. Đây là lý do bài đo cả độ tập trung, phân bổ và lựa chọn.
