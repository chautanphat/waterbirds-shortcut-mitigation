# Can thiệp Fast-DRO trên NICO++ B2

## Điều kiện để bắt đầu

Replay trên checkpoint CE phải cho tín hiệu theo hướng đã định. Trong panel common, A và B nhìn cùng ảnh. Với $G$ là lớp airways, tính phần trọng số loss vượt tỷ lệ ảnh trong batch, $Q_G-P_G$. Chuyển sang train can thiệp nếu trung bình này dương ở A, cao hơn B, với cả hai điều kiện cùng chiều ở ít nhất bốn trong năm seed. Panel native dùng để kiểm tra độ nhạy khi lấy ảnh theo sampler của từng nhánh. Nếu hai panel khác chiều, ghi rõ phụ thuộc vào cách tạo batch trước khi quyết định train.

Replay là phép đo tại checkpoint. Điều cần kiểm tra trong lượt train mới là liệu cắt phần trọng số loss bổ sung cho airways có làm giảm lợi thế của A trên lớp này hay không. [Ghi chú và notebook replay](../revision_ot_diagnostics/evidence/b2_replication/p1_ce/FAST_DRO_DIAGNOSTIC.md)

## Can thiệp

Trong mỗi minibatch có $n$ ảnh, đặt $P_G=n_G/n$ là tỷ lệ ảnh airways đã được sampler rút. Với vector trọng số loss $q$, đặt $Q_G=\sum_{i\in G}q_i$. Cả hai loss dùng cùng quả cầu $\chi^2$ của Fast-DRO với $\rho=0.50$:

$$
\max_q \sum_i q_i\ell_i,\qquad
q_i\ge 0,\quad \sum_i q_i=1,\quad
\tfrac12(n\sum_i q_i^2-1)\le0.50.
$$

Ở nhánh can thiệp, **thêm ràng buộc $Q_G\le P_G$**, rồi giải lại bài toán trong cùng quả cầu. Khi nghiệm gốc đã thỏa ràng buộc, dùng nguyên nghiệm đó. Khi nghiệm buộc phải đổi, solver vẫn có thể ưu tiên ảnh loss cao bên trong từng phía của ràng buộc. Cùng bán kính giữ nguyên cận dưới của ESS loss trong batch. ESS đạt được sau can thiệp có thể đổi và cần ghi vào log. Ràng buộc dùng nhãn lớp của ảnh train và không dùng dữ liệu test. [Fast-DRO gốc](https://arxiv.org/abs/2010.05893)

Kiểm tra CPU trước khi chạy. Solver có cap phải khớp solver gốc khi cap không hoạt động, giữ tổng $q$ bằng một, giữ $q$ không âm, thỏa cả hai ràng buộc và ổn định cho batch không có airways, batch toàn airways, loss đồng hạng và batch cuối nhỏ hơn 128. So nghiệm và objective với solver lồi tham chiếu trên một tập batch nhỏ. Nếu dùng vector nghiệm để backprop, coi nó là hằng số trong bước đạo hàm của tổng loss có trọng số.

## Ma trận chạy

| Nhánh | Sampler | Loss |
|---|---|---|
| A Full | Global Matched gốc | Fast-DRO gốc |
| B Full | Hoán vị trong từng nhóm lớp–bối cảnh | Fast-DRO gốc |
| A Cap | Cùng vector A Full | Fast-DRO với cap airways |
| B Cap | Cùng vector B Full của đúng seed | Fast-DRO với cap airways |

Chốt **5 seed mới ghép cặp**, từ **42001 đến 42005**, tổng **20 lượt**. Mỗi seed có đúng một phép xáo B dùng lại ở cả hai loss. Cả bốn nhánh train từ đầu. Giữ manifest B2, pretrained ResNet-50, 100 epoch, batch 128, FP16 AMP, optimizer và luật chọn checkpoint của P0/P1. Tách RNG của sampler và augmentation khỏi RNG của mô hình. Dùng cùng các seed và lịch rút trong mỗi so sánh Full/Cap của cùng sampler. Ghi môi trường theo lượt. Tốc độ B2 cũ cho mốc xấp xỉ **7–9 giờ trên hai T4** cho 20 lượt, cộng chi phí solver cap nếu benchmark cho thấy đáng kể.

Khóa seed, thuật toán, metric và tiêu chí bên dưới trước khi mở kết quả test. P0/P1 là bằng chứng nền từ đợt trước. Tất cả lượt trong ma trận mới được báo theo cohort mới.

## Phân tích đã định trước

Chỉ số chính là **accuracy test trung bình của sáu nhóm airways**, tính riêng cho mỗi mô hình. WGA trên đủ 36 nhóm, Worst-4, overall và danh tính nhóm thấp nhất là kết quả phụ. Với mỗi seed, tính

$$
D_s=(\operatorname{Airways}_{A,\mathrm{Full}}-\operatorname{Airways}_{B,\mathrm{Full}})
   -(\operatorname{Airways}_{A,\mathrm{Cap}}-\operatorname{Airways}_{B,\mathrm{Cap}}).
$$

Báo cả hai hiệu ứng riêng $A_{\mathrm{Full}}-A_{\mathrm{Cap}}$ và $B_{\mathrm{Full}}-B_{\mathrm{Cap}}$. Điều này cho biết $D_s$ xuất phát từ A suy giảm, B cải thiện, hay cả hai. Báo từng cặp, trung bình và khoảng t ghép cặp 95% với seed là đơn vị lặp.

Log theo epoch và theo nhóm. Với cùng batch và cùng loss hiện tại, lưu $P_G$, $Q_G$ của nghiệm Full tính song song để chẩn đoán và $Q_G$ thực sự được dùng ở nhánh Cap, tỷ lệ batch kích hoạt cap, ESS loss đạt được và khối lượng trọng số được chuyển đi. Xem riêng epoch 21–60 theo tín hiệu validation P0/P1 đã quan sát, đồng thời lưu đủ trace để báo cả 100 epoch. [Kết quả P0/P1 trên B2](../revision_ot_diagnostics/evidence/b2_replication/p0_p1_comparison/AUDIT_P0_P1_B2.md)

## Điều kiện để báo bằng chứng cơ chế

1. **Can thiệp đã tác động đúng.** Trong nhánh Full mới, airways nhận thêm trọng số loss và mức tăng của A cao hơn B theo hướng replay. Cap triệt đúng phần vượt $P_G$ mà sampler vẫn giống giữa Full và Cap trong từng nhánh.
2. **Kết quả đầu ra theo đúng hướng.** Đề xuất khóa trước ngưỡng thực tế là trung bình $D_s\ge4$ điểm accuracy trên airways, có ít nhất 4/5 seed dương và cận dưới khoảng ghép cặp 95% lớn hơn 0. $A_\mathrm{Full}-A_\mathrm{Cap}$ cần cho thấy A thực sự giảm accuracy airways, với chênh lệch ghép cặp dương rõ ràng. Ngưỡng 4 điểm là tiêu chí lập kế hoạch dựa trên hiệu ứng khoảng 12 điểm đã quan sát. Năm seed vẫn có thể cho khoảng rộng.
3. **Claim theo đúng đích đo.** Khi hai bước trên giữ được, có bằng chứng can thiệp rằng quyền tăng trọng số loss cho airways **góp phần** vào lợi thế accuracy của A ở lớp này trong B2. Chỉ nối claim tới WGA toàn bộ nếu WGA cũng giảm theo hướng và điểm sàn dịch phù hợp. Báo độ nhạy ESS loss và phân bổ lại trọng số ở các nhóm khác.

Để bảo vệ phát biểu mạnh hơn về **tính đặc thù của airways**, thêm **A Cap đối chứng và B Cap đối chứng** trên cùng năm seed, thành **30 lượt** nếu tải tính toán phù hợp. Chọn trước một lớp khác với tỷ lệ ảnh và phần trọng số dư bị cắt gần airways trên batch replay hoặc validation, ưu tiên cả mức thay đổi ESS tương đương. Chốt lớp bằng replay trước khi xem test của lượt mới. So trực tiếp $D_{\mathrm{airways\ cap}}-D_{\mathrm{control\ cap}}$ trên cùng seed. Nếu hai cap làm hiệu ứng suy giảm tương tự, ghi nhận khả năng tác động đến từ việc thu hẹp bài toán Fast-DRO nói chung. Với 20 lượt, phát biểu phù hợp là hiệu ứng của can thiệp cap airways trong giao thức đã chạy.

Nếu can thiệp giữ đúng target nhưng accuracy không dịch theo dự báo hoặc khoảng còn rộng, báo kết quả ở mức đó. Giữ đủ các seed đã khóa và dùng toàn bộ 36 nhóm cho WGA chính.
