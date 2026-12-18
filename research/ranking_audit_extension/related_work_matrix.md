# P0 · Đối chiếu đóng góp với nghiên cứu đã công bố

**Who Gets the Weight? · R6 · 14/12/2026**  
Phạm vi là đánh giá khoảng cách với các công trình gần nhất. Đây là rà soát có mục tiêu, không phải tổng quan hệ thống. Các nhận định P1 là thiết kế dự kiến. Chưa có kết quả chạy kNN mới.

## Kết luận biên tập

**Điểm có thể bảo vệ** là cách đo hai hiệu ứng riêng biệt của việc gán các xác suất có sẵn cho từng ảnh. Với cùng danh sách xác suất trong từng ô lớp × bối cảnh, R = B−F đo thiệt hại do đảo chiều so với xáo trộn, G = A−B đo lợi ích của giữ nguyên thứ hạng so với cùng đối chứng. Tách R khỏi G cho phép thấy hai hiệu ứng đổi khác theo loss, ngay cả khi A−F gần như không thay đổi. Trên NICO++ B2, tương tác của G và R lần lượt là +11,2 và −10,0 điểm. Tương tác giữa hai đầu A−F chỉ còn +1,2 điểm.

Ba tiền lệ phải nói ngay trong Related Work và khi giới thiệu P1.

1. **POTER đã có đối chứng kNN trên Waterbirds** [1]. Họ thay điểm OT bằng khoảng cách kNN cùng lớp đến reference. Các giá trị trọng số và mức phân bổ giữa nhóm có thể thay đổi. P1 của ta giữ nguyên toàn bộ dãy xác suất của POTER ở mỗi nhóm và chỉ dùng kNN để xác định ảnh nào nhận từng giá trị. Không gọi P1 là lần đầu so OT với kNN hay triển khai đầy đủ một phương pháp weighting thứ hai.
2. **Thứ tự thuận, ngẫu nhiên và ngược đã xuất hiện trong curriculum learning** [2]. Thay đổi thứ tự đưa ví dụ vào quá trình học khác với thay xác suất rút có hoàn lại được giữ cố định mọi epoch.
3. **Data valuation đã so sánh hai đầu ranking và random** [3–5]. Phần đáng kiểm tra thêm là giá trị gia tăng của audit trong bối cảnh giữ nguyên phân phối trọng số từng nhóm, mọi ảnh đều còn xác suất dương và người dùng quan tâm nhóm yếu nhất.

## Ma trận đối chiếu

| ID | Nghiên cứu và can thiệp | Đại lượng được giữ hoặc đối chứng | Outcome và nhãn nhóm | Điều cần phân biệt trong paper |
|---|---|---|---|---|
| 1 | Jo et al., POTER. Dùng thế đối ngẫu OT class-conditioned. So thêm điểm kNN đến cùng reference | Giữ biểu diễn, reference và quy trình downstream khi đổi scorer. Thống kê trọng số theo nhóm thay đổi | WGA, chuyển dịch phân nhóm và nhiễu nhãn. POTER dùng annotation ở validation | R6 cần nhãn nhóm train để hoán vị. P1 giữ multiset của từng nhóm. Cùng kNN không đồng nghĩa cùng câu hỏi |
| 2 | Hacohen & Weinshall, curriculum, anti-curriculum, random | Đối chứng theo hướng của điểm và pacing, thay quá trình mở rộng tập học | Đường học và accuracy. Nhãn lớp phục vụ phân loại | Không thể nhận novelty của bộ ba thuận/ngẫu nhiên/ngược. R6 dùng một phân phối lấy mẫu cố định suốt epoch |
| 3 | Ghorbani & Zou, Data Shapley | Xếp hạng rồi thêm hoặc loại điểm có giá trị cao/thấp so với random. Số mẫu thay đổi theo từng bước | Utility của mô hình trên dữ liệu đánh giá | R6 giữ tập hỗ trợ và phân phối số ảnh phân biệt. Không ước lượng Shapley value |
| 4 | Jiang et al., OpenDataVal | Benchmark chung, point removal theo ranking, random baseline và phát hiện điểm lỗi | Utility sau loại mẫu, chất lượng phát hiện dữ liệu. Không cần strata lớp × bối cảnh cho bài toán loại mẫu | Khả năng phát hiện điểm xấu và tìm điểm hữu ích đã được phân biệt. R và G là hai contrast cụ thể trong phép hoán vị có kiểm soát |
| 5 | Wang & Jia, Data Banzhaf | Độ ổn định của thứ hạng khi utility nhiễu do huấn luyện ngẫu nhiên | Mức ổn định và chất lượng valuation | Một shuffle trên một seed không tách được nhiễu permutation khỏi training. P4 mới xử lý được |
| 6 | Just et al., LAVA | Giá trị dựa vào biến thiên chi phí OT khi thay khối lượng một điểm train so với validation | Nhận diện điểm chất lượng thấp, không buộc training bằng một classifier định trước | Scorer OT khác là tiền lệ cho OT valuation. Đổi scorer khác với đổi backbone. Không dùng kết quả LAVA cũ như replication P1 |
| 7 | Sorscher et al., data pruning | Đánh giá metric xếp hạng qua kích thước tập giữ lại | Sai số khi loại dữ liệu và scaling | R6 giữ mọi xác suất dương, kể cả ở F. Không kết luận về hiệu quả pruning |
| 8 | Elvira et al., Rethinking the Effective Sample Size | Phân tích ESS dựa trên trọng số và sự phụ thuộc vào hàm tích phân | Độ chính xác của importance sampling | Hạn chế của ESS đã được biết. Trong R6, ESS là số đo concentration, Eq. 4 minh họa vai trò ghép ảnh với trọng số |
| 9 | An, Ying & Zhu, resampling so với reweighting | So hai cách sửa sampling bias có thể cùng kỳ vọng nhưng khác nhiễu gradient | Quỹ đạo và hội tụ SGD | R6 thay xác suất trong nhóm, sau đó so mean CE với minibatch DRO. Không đồng nhất hai toán tử |
| 10 | An & Ying, kết hợp resampling và reweighting | Kết hợp hai bước tác động lên gradient để kiểm soát phương sai | Động lực tối ưu | Không nhận novelty chỉ vì kết hợp offline và online. Cần đo tương tác trên R và G |
| 11 | Levy et al., minibatch DRO | Tối ưu rủi ro robust trên minibatch, có biến thể χ² | Loss và tối ưu robust | Fast-DRO là tên triển khai trong repo. Ghi phương trình, hệ số 1/2 và ρ. Không nhầm với Group DRO |
| 12 | Sagawa et al., Group DRO | Tối ưu theo nhóm với group labels, xét regularization | Worst-group generalization | Trong R6, nhãn nhóm dùng để dựng split, control, chọn và đánh giá. Loss robust nhận loss từng ví dụ |
| 13 | Idrissi et al., class/group balancing | Thay lượng dữ liệu theo nhóm hoặc lớp bằng reweighting/subsampling | WGA. Phụ thuộc loại nhãn dùng để cân bằng | R6 giữ nguyên chính khối lượng này trong mỗi đối chứng và can thiệp bên trong nhóm |
| 14 | Liu et al., JTT | Tăng trọng số mẫu mô hình sớm dự đoán sai | WGA, không cần nhãn nhóm train để định nghĩa error set | Cung cấp một nguồn priority khác. Chưa được chạy như đối chứng trong paper này |
| 15 | Yang et al., SubpopBench | Đánh giá các phương pháp theo dịch chuyển và quy tắc lựa chọn | Robustness trên nhiều benchmark | Hai allocation của R6 cho bằng chứng có điều kiện. Không coi đó là bảng xếp hạng chung |
| 16 | Spawrious, NICO++, FACTS | Cấu trúc breed/scene và class/context, các nguồn dữ liệu gốc | Định nghĩa shift, benchmark và bias slices | Báo rõ custom allocation Spawrious và subset B2. Kết quả không phải số benchmark chính thức |

## Kiểm tra chi tiết POTER

- [Trang arXiv của tác giả](https://arxiv.org/abs/2610.01028) ghi accepted tại NeurIPS 2026. Tên bài xuất hiện trong [danh sách tải của hội nghị](https://neurips.cc/Downloads/2026). Chưa gán số trang proceedings khi chưa có thông tin chính thức. Nguồn phiên bản mã đối chiếu là [commit upstream a4a46ff](https://github.com/Sung-Ho-Jo/POTER/tree/a4a46ffe3d08c7453b67bb19c394baa7b7a58e0a).
- Phần so sánh Waterbirds trong [bản arXiv](https://arxiv.org/pdf/2610.01028) và [bản lưu phản hồi của tác giả, mục Comparison with simpler distance-based weighting](https://acceptodds.com/papers/neurips2026-149217) báo WGA 90,9% cho POTER và 76,7% cho đối chứng kNN. Con số này thuộc bài gốc. Chúng không phải baseline so trực tiếp với B2. Đã đối chiếu bằng chỉ mục toàn văn của arXiv và bản lưu phản hồi. Không dùng số trang PDF hay giá trị k cụ thể của bài gốc khi chưa xác minh trực tiếp. Không nhầm đối chứng reference-kNN này với KNN-RAD sửa nhãn.
- Upstream sử dụng nhiệt độ dựa trên median × f_power và clip toàn cục sau cân bằng. R6 khóa ESS/Emax qua shared temperature và clip trong lớp trước khi đặt lại class mass. Ghi “class-balanced POTER variant” nhất quán. Tránh ngụ ý các con số R6 là reproduction theo đúng thông số mặc định của bài gốc.

## Nguồn đối chiếu và định vị cụ thể

1. [Jo et al., Optimal Transport Reweighting for Robust Learning under Spurious Correlations and Label Noise](https://arxiv.org/abs/2610.01028), NeurIPS 2026, arXiv:2610.01028. Xem xác minh ở trên.
2. [Hacohen & Weinshall, On The Power of Curriculum Learning in Training Deep Networks](https://proceedings.mlr.press/v97/hacohen19a.html), ICML 2019, 2535–2544. [PDF, trang 3](https://proceedings.mlr.press/v97/hacohen19a/hacohen19a.pdf#page=3), hai control về hướng và random.
3. [Ghorbani & Zou, Data Shapley](https://proceedings.mlr.press/v97/ghorbani19c.html), ICML 2019, 2242–2251. [Figure 1](https://proceedings.mlr.press/v97/ghorbani19c/ghorbani19c.pdf#page=6).
4. [Jiang et al., OpenDataVal](https://proceedings.neurips.cc/paper_files/paper/2023/hash/5b047c7d862059a5df623c1ce2982fca-Abstract.html), NeurIPS 2023, [28624–28647](https://www.proceedings.com/075280-1244.html). [PDF, trang 7](https://proceedings.neurips.cc/paper_files/paper/2023/file/5b047c7d862059a5df623c1ce2982fca-Paper-Datasets_and_Benchmarks.pdf#page=7).
5. [Wang & Jia, Data Banzhaf](https://proceedings.mlr.press/v206/wang23e.html), AISTATS 2023, 6388–6421.
6. [Just et al., LAVA](https://openreview.net/pdf?id=JJuP86nBl4q), ICLR 2023, [arXiv:2305.00054](https://arxiv.org/abs/2305.00054).
7. [Sorscher et al., Beyond Neural Scaling Laws](https://proceedings.neurips.cc/paper_files/paper/2022/hash/7b75da9b61eda40fa35453ee5d077df6-Abstract-Conference.html), NeurIPS 2022, [19523–19536](https://www.proceedings.com/068431-1419.html).
8. [Elvira, Martino & Robert, Rethinking the Effective Sample Size](https://arxiv.org/abs/1809.04129), arXiv:1809.04129.
9. [An, Ying & Zhu, Why resampling outperforms reweighting for correcting sampling bias with stochastic gradients](https://arxiv.org/abs/2009.13447), arXiv:2009.13447.
10. [An & Ying, Combining resampling and reweighting for faithful stochastic optimization](https://arxiv.org/abs/2105.14694), arXiv:2105.14694.
11. [Levy et al., Large-Scale Methods for Distributionally Robust Optimization](https://proceedings.neurips.cc/paper_files/paper/2020/hash/64986d86a17424eeac96b08a6d519059-Abstract.html), NeurIPS 2020, [8847–8860](https://www.proceedings.com/content/059/059066webtoc.pdf#page=50).
12. [Sagawa et al., Distributionally Robust Neural Networks for Group Shifts](https://arxiv.org/abs/1911.08731), ICLR 2020.
13. [Idrissi et al., Simple Data Balancing Achieves Competitive Worst-Group-Accuracy](https://proceedings.mlr.press/v177/idrissi22a.html), CLeaR 2022, 336–351.
14. [Liu et al., Just Train Twice](https://proceedings.mlr.press/v139/liu21f.html), ICML 2021, 6781–6792.
15. [Yang et al., Change is Hard](https://proceedings.mlr.press/v202/yang23s.html), ICML 2023, 39584–39622.
16. [Spawrious](https://arxiv.org/abs/2303.05470), arXiv:2303.05470. [NICO++](https://openaccess.thecvf.com/content/CVPR2023/papers/Zhang_NICO_Towards_Better_Benchmarking_for_Domain_Generalization_CVPR_2023_paper.pdf), CVPR 2023, 16036–16047. [FACTS](https://openaccess.thecvf.com/content/ICCV2023/papers/Yenamandra_FACTS_First_Amplify_Correlations_and_Then_Slice_to_Discover_Bias_ICCV_2023_paper.pdf), ICCV 2023, 4794–4804.

## Cách tìm và quyết định

Tìm theo tiêu đề, dấu vết trích dẫn và cụm từ trên arXiv, PMLR, NeurIPS, CVF và OpenReview. Các cụm đối chiếu gồm “within-group permutation sample reweighting”, “shuffled weights sample importance”, “anti-curriculum random difficulty”, “point removal high low data values”, “resampling versus reweighting”, “POTER class-conditioned kNN”. Dùng nội dung thí nghiệm và đại lượng được giữ để phân biệt công trình. Không suy ra tính mới từ việc tìm kiếm không có kết quả. Với nguồn không có phân trang hội nghị xác thực, giữ mã arXiv hoặc URL.

Trong các công trình đã kiểm tra, chưa xác định được công trình dùng đồng thời hoán vị chính xác multiset theo nhóm, hai contrast R/G và so tương tác trên hai objective theo cùng seed. Phạm vi rà soát không đủ để khẳng định chưa từng có. Điểm phân biệt cần đem kiểm tra bằng P1 là liệu thứ hạng khác có dẫn đến quyết định khác về giữ nguyên trọng số so với xáo trộn. P2 kiểm tra việc đổi benchmark.

**Câu đề xuất cho lần sửa paper, chưa chèn vào bản thảo**

> We evaluate how a fixed set of within-group sampling probabilities is assigned to images. A shared shuffle separates the gain from following a ranking from the penalty for reversing it. Comparing both quantities across objectives exposes changes that can cancel in an endpoint comparison.

Ưu tiên thêm [2–4] và [9–10] vào Related Work. Đối chiếu [1] ngay bên cạnh P1. Không dùng “first”, không diễn giải Pos như phương pháp tối ưu và không ghi giá trị kiểm định P1 trước khi có dữ liệu.

