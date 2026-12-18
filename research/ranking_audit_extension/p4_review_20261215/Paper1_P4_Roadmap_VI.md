# Paper 1 · Kế hoạch sau P3

**Who Gets the Weight?** · Bản đánh giá ngày 15/12/2026 · Đối chiếu với author_revision_handoff_consolidated.md và bản P3, 21 trang.

**Quyết định đề xuất** — Giữ Paper 1 là nghiên cứu về cách kiểm tra ranking. Ưu tiên tái lập NICO++ rồi thay kiến trúc classifier và kiểm tra độ tập trung. Chỉ mở sang scorer độc lập nếu muốn mở rộng phạm vi kết luận ra ngoài phân phối xác suất OT. Chưa chạy mô hình P4. Các kiểm tra CPU bên dưới đã hoàn tất. Đây là đề xuất để chốt protocol, chưa phải bản đăng ký trước.

## 1. Câu hỏi quyết định giá trị bài

Khi giữ nguyên xác suất mỗi nhóm và toàn bộ danh sách xác suất trong từng nhóm, việc gán chúng cho ảnh cụ thể tạo ra lợi ích gì? Với A là gán gốc, B là một hoán vị ngẫu nhiên cố định suốt quá trình huấn luyện trong từng nhóm, F là đảo thứ tự trong nhóm, tính WGA bằng cách lấy min trên nhóm trong mỗi lượt trước khi lấy trung bình.

- R = B − F đo thiệt hại tương đối của đảo thứ tự. F cực đại hóa khoảng cách bình phương của hai vector xác suất trong lớp hoán vị xét tới. F không bảo đảm WGA thấp nhất.
- G = A − B đo lợi ích của việc giữ thứ tự gốc. Đối chứng B vẫn có các xác suất khác nhau trong nhóm. R lớn không cho biết G có dương hay không.
- D = R − G đo chênh lệch độ lớn có dấu. D dương vẫn có thể đi kèm G dương. D dùng B hai lần nên đặc biệt nhạy với shuffle. Giữ R và G làm kết quả trung tâm. D được đề xuất sau khi xem kết quả lịch sử.
- I = R_FastDRO − R_CE. Hệ số loss U đo cách phân bổ trọng số trên mẫu đã lấy. Không suy ra hướng gradient hoặc cơ chế nhân quả từ U và I.

**Điểm mình điều chỉnh so với handoff.** Giữ kiểm định R để tiếp nối Waterbirds. Bổ sung phép so sánh trực tiếp D trong kế hoạch NICO++ mới. Không diễn giải hai khoảng tin cậy riêng biệt như một phép kiểm định R khác G. Ưu tiên đổi classifier trước scorer vì bài hiện đặt câu hỏi về OT, và chọn thử ESS bằng cách giữ tổng xác suất nhóm. Nếu chuyển sang tuyên bố về mọi loại reweighting, scorer độc lập sẽ quan trọng hơn.

## 2. Đã kiểm tra bằng CPU

### Dự đoán cũ dưới CE

| Thiết lập | R chọn / cuối | G chọn / cuối | D chọn và khoảng 95% theo seed |
|---|---:|---:|---:|
| Spawrious OT cũ | 9,00 / — | 6,00 / — | 3,00 [−3,86, 9,86] |
| NICO++ OT cũ | 17,20 / — | −4,80 / — | 22,00 [17,35, 26,65] |
| NICO++ 5-NN trên xác suất OT | 11,63 / 12,63 | 1,20 / −0,02 | 10,43 [1,92, 18,95] |
| Waterbirds OT | 10,05 / 9,64 | 10,65 / 10,56 | −0,60 [−4,30, 3,09] |
| NICO++ OT P3 sau lọc | 12,20 / 13,82 | thiếu A | thiếu A |

Mốc cuối là sau 100 epoch. Trong gói phân tích P3, hai bộ lịch sử đầu chỉ có dự đoán test cho checkpoint đã chọn. Kiểm kê P0 ghi nhận 0 file trọng số trong 7 ZIP nguồn. Tìm thêm checkpoint rời nếu có trước khi kết luận không thể đánh giá lại. Với kNN và Waterbirds, đã khớp dự đoán từng ảnh với WGA từng lượt ở cả hai mốc. P3 dùng bảng từng lượt đã kiểm tra trước đây. Bảng existing_contrasts.csv có số theo cả hai loss và từng seed.

Kết luận hợp lệ hiện tại tập trung vào R dương và sự bất định của G trong một số thiết lập. Trên NICO++ OT cũ, G có khoảng [−11,03, 1,43]. Nếu bỏ airways khi tính WGA, G đổi từ −4,80 sang +6,40. Đây là phân tích độ nhạy hậu nghiệm. Không bỏ class ở kết quả chính.

### NICO++ đã sẵn sàng đến đâu

- Dùng bản ghi hash file và pixel từ P0. Sau lọc còn 5.400 dòng train, 300 reference thực dùng, 358 selection, 1.792 test. Trong các bản ghi lặp còn hoạt động, không thấy khóa trùng giữa các split. Có 43 dòng dư trong train và 4 dòng dư trong test. Đây là kiểm tra lại hồ sơ cũ, chưa đọc lại từng file ảnh trên máy chạy mới.
- Đề xuất giữ 1.792 làm chính để khớp P1/P3 và 1.788 làm độ nhạy, giữ ID nhỏ nhất trong mỗi cụm trùng. Tập duy nhất còn ít nhất 48 ảnh mỗi nhóm. Không tự cắt 43 dòng train vì sẽ đổi trọng số và phân bổ huấn luyện. Ghi rõ đơn vị là dòng dữ liệu, không tuyên bố mọi ảnh đều duy nhất.
- Đã kiểm SHA-256 của mảng feature 5.700 × 2.048 và thứ tự ID. Feature là ResNet-50 V1 FP32 đã trích lại trên CPU. Tính lại chi phí Euclidean bình phương và Sinkhorn log-domain float64. Hai biên của 6 lớp đều đạt sai số L1 dưới 10⁻¹⁰ sau 130–270 vòng. Sai số lớn nhất khoảng 9,14 × 10⁻¹¹.
- Vector ứng viên có T ≈ 1,58641, ESS = 1.238,40, ESS/Emax = 0,43, TV so với A cũ ≈ 0,00666. TV(A,F) = 0,64028. Đã kiểm tra chính xác các danh sách xác suất trong từng nhóm qua A/B/F. Không dùng B/F cũ để ghép với A mới. Sự gần nhau của hai vector chưa chứng minh WGA giống nhau.

## 3. P4A · Tái lập NICO++ đồng bộ

**30 lượt.** A/B/F × CE/FastDRO × 41001–41005. Nếu ngân sách giới hạn, chạy đủ 15 lượt CE trước. Phần FastDRO cũ phải giữ nhãn lịch sử nếu chưa chạy lại. Không cần Pos/Neg cho phép so sánh chính.

1. Trước training, đối chiếu lại ID và hash ảnh gốc theo đúng thứ tự, kiểm tra trùng trong và giữa các split, khóa manifest, scorer, mã nguồn, vector từng seed, seed cho khởi tạo, sampler và augmentation. Nếu sai đầu vào, dừng và lập phiên bản mới. Nếu nhiều nghiệm nhiệt độ, quy tắc ứng viên chọn nghiệm lớn nhất trong các khoảng đổi dấu trên lưới log 501 điểm [0,001, 100]. Không tự đổi target nếu solver lỗi.
2. Giữ recipe P3 cho ResNet-50, 100 epoch, batch 128, SGD, learning rate 10⁻⁵, momentum 0,9, weight decay 1,0, chi-square radius 0,5. Thử 1–2 epoch chỉ để kiểm tra bộ nhớ, tốc độ, loss, trace và resume. Xóa ảnh hưởng của smoke test bằng việc khởi tạo lại từ đầu. Không truy cập test trong smoke test.
3. Ghi validation theo từng ảnh mỗi epoch. Chọn WGA lớn nhất, sau đó overall lớn nhất rồi epoch sớm nhất. Lưu checkpoint đã chọn và cuối cùng cùng mã băm. Tách script train và mở test. Ghi skipped AMP, lỗi, resume và thời gian. Ghép draw theo seed và arm giữa CE/FastDRO. Không ép A/B/F phải thấy cùng ảnh.
4. Với FastDRO, ghi hệ số từng mẫu, loss, batch size, step, ID, quantile OT gốc và skip mask. Kiểm tổng hệ số gần 1 và ID hợp lệ. Đo U trên bước cập nhật thành công, so với 1/b trên cùng mẫu. Dùng quantile của A mới cố định theo ID. Báo cáo riêng U_F, U_B, hiệu của chúng và I. Không gộp với P3.
5. Trước khi mở test, lưu protocol có ngày, kế hoạch phân tích, bảng job hoàn thành, hash lựa chọn checkpoint. Công bố lịch sử đã thấy kết quả trước. Chỉ so sánh mô tả với lịch sử vì solver, random stream và quy tắc lọc có thể cùng thay đổi.

### Kế hoạch thống kê đề xuất

- Chính là R dưới CE tại checkpoint chọn bằng validation, trên 1.792 dòng test. Ước lượng theo hiệu từng seed rồi lấy trung bình và khoảng t hai phía 95% với 4 bậc tự do. Tiêu chí tái lập là cận dưới trên 0. Giữ mọi kết quả bất kể dấu.
- G là ước lượng bắt buộc. Nếu muốn tuyên bố kiểm định về bất đối xứng, định trước chuỗi kiểm định R rồi D cùng mức 5% theo thứ tự cố định, chỉ diễn giải D theo hướng xác nhận nếu R vượt tiêu chí và D có cận dưới dương. Các khoảng khác là danh nghĩa. Công bố D ngay cả khi R chưa đạt. Không gọi quy trình này là preregistration nếu chưa đăng ký.
- Tính riêng 10.000 bootstrap theo ảnh trong từng nhóm, cùng chỉ số cho mọi model, min lại từng fit. Ưu tiên chạy độ nhạy trên 1.788 ảnh phân biệt để tránh xem bản sao là độc lập. Tách bất định theo seed và theo ảnh. Không ghép hai khoảng thành một. Với 5 seed, tránh tuyên bố tương đương khi khoảng chứa 0.
- Với mỗi cặp A/B, chọn nhóm thấp nhất của B theo ID nhỏ nhất nếu hòa. Báo cáo thay đổi của nhóm đó, khoảng cách tới min mới của A, tần suất nhóm thấp nhất kể cả hòa. Kèm Worst-4, overall, epoch cuối và độ nhạy bỏ lần lượt từng class. Kiểm tra landways/water và airways/autumn nhưng báo cáo nhóm thực tế nếu khác.

| Kết quả mới | Cách xử lý |
|---|---|
| R dương rõ, G âm rõ | Nêu phản ví dụ trong đúng cấu hình đã kiểm tra. |
| R dương rõ, G chưa phân giải, D dương rõ | Nêu bất đối xứng. Chưa chứng minh thứ tự gốc gây hại. |
| R và G cùng dương rõ | Công bố lợi ích và điều chỉnh câu chuyện. Nếu D yếu, bỏ tuyên bố về bất đối xứng ở lượt mới. |
| R chưa rõ hoặc đảo dấu | Kiểm tra lỗi đầu vào, TV, SGD và selection. Nếu hợp lệ, báo cáo giới hạn, không thay seed để cứu giả thuyết. |
| U ổn định nhưng I chưa rõ | Giữ bằng chứng ở mức trọng số loss. Không kết luận FastDRO khắc phục WGA. |

## 4. P4B · Thay classifier

**15 lượt CE.** Giữ nguyên vector NICO++ mới do ResNet-50 tạo, thay classifier bằng ConvNeXt-Tiny pretrained nếu chạy được trên T4. Chốt checkpoint pretrained và recipe riêng theo kiến trúc trước khi xem test. Với batch nhỏ hơn, ghi rõ gradient accumulation, số bước, augmentation và thay đổi optimizer. Kiểm tra loss, overall và tốc độ trong pilot. Nếu không đủ tài nguyên, chốt ResNet-18 trước khi mở test và thu hẹp kết luận về chuyển giao trong họ ResNet.

Báo cáo R và G theo từng kiến trúc. Nếu muốn nói hai kiến trúc khác nhau, báo cáo trực tiếp hiệu các contrast với quy tắc ghép seed đã định. Đây là kiểm tra thay classifier và recipe, chưa thay feature extractor của OT. LAVA cũ có dataset và protocol khác không thay thế thí nghiệm này.

## 5. P4C · Thử độ tập trung mà giữ nguyên xác suất nhóm

**15 lượt CE trên Waterbirds.** Với uᵢ = m_g/n_g trong nhóm của i, lấy p′ = u + s(p − u) cho từng vector A/B/F sẵn có. Vì tổng phần dư trong từng nhóm bằng 0, bình phương chuẩn của p′ là ‖u‖² + s²‖p−u‖². Chọn s bằng căn bậc hai của (1/(0,70 Emax) − ‖u‖²)/‖p−u‖². Giá trị đã kiểm là 0,496675, trần ESS/Emax khi giữ mass nhóm là 0,88119.

| Thiết lập | ESS | Mass hai nhóm xung đột | TV(A,F) |
|---|---:|---:|---:|
| Gốc 0,43 | 1.470,00 | 7,61% và 6,13% | 0,64682 |
| Đổi nhiệt độ lên target 0,70 | 2.393,03 | 5,18% và 4,53% | Chưa dùng cho training |
| Co tuyến tính trong nhóm tới 0,70 | 2.393,03 | 7,61% và 6,13% | 0,32126 |

Đã kiểm tra mass, thứ tự A trong nhóm và danh sách xác suất qua các nhánh. Cách co giữ thứ tự, cùng shuffle và tổng xác suất nhóm, đồng thời thay đổi số ảnh phân biệt kỳ vọng từ 2.194,32 lên 2.539,88. Đây là stress test của độ tập trung trong nhóm, không phải lần chạy POTER thuần bằng một nhiệt độ khác. Không kết luận ESS là nguyên nhân duy nhất. Nếu mục tiêu là độ nhạy của riêng hyperparameter nhiệt độ, chọn nhánh temperature thay cho co tuyến tính và báo cáo thay đổi mass. Cả hai target 0,25 và 0,70 đều có nghiệm khi đổi nhiệt độ.

Khớp lại P2 về split, RNG, selection, model và optimizer trước khi ghép 15 lượt cũ 0,43 với 15 lượt mới. Nếu không khớp, báo cáo riêng hoặc chạy lại đối chứng. So sánh R(0,70) − R(0,43) và G tương ứng kèm khoảng ghép cặp nếu hợp lệ. Dù TV giảm một nửa cũng không dự đoán WGA giảm theo cùng tỷ lệ.

## 6. Các nhánh chỉ triển khai khi có mục tiêu rõ

- **P4D, scorer độc lập.** 15 lượt CE và chi phí pilot. Dùng một ERM pilot chỉ trên train với seed và epoch sớm chốt trước, tính CE từng ảnh ở chế độ eval với crop xác định. Đặt f = −loss, chuẩn hóa theo lớp và hiệu chỉnh vector riêng. Kiểm tra chiều, MAD, ties và ESS. Cùng pilot cho 5 seed thì kết luận điều kiện trên pilot. Không gọi là JTT. Chỉ so A/B/F trong từng scorer. Nếu bài muốn nói về instance reweighting nói chung, nâng nhánh này lên trước P4C.
- **Biến thiên shuffle.** Khi D hoặc G là trụ cột còn nhạy, ưu tiên độ bền của B. Thêm 2 B ngẫu nhiên riêng cho mỗi seed tốn 10 lượt, tạo thiết kế lồng. Hoặc chọn 3 hoán vị chung cho 5 seed, tổng 15 ô B trong thiết kế chéo. Chỉ tái dùng ô trùng đủ vector và RNG. Lấy trung bình B theo từng seed trước khi so A và F. Không xem 15 ô là 15 lần lặp độc lập.
- **Ứng dụng.** Nếu chỉ thêm một nhánh đối chứng, huấn luyện B để đo G. Nếu G không rõ hoặc âm, xem nhóm nào đổi vị trí và đánh giá lựa chọn trên validation riêng. Không chọn B hoặc Pos vì thấy kết quả test. Nếu cần kiểm chứng một chính sách, khóa quy tắc chọn bằng validation độc lập với chọn epoch và đánh giá trên holdout mới. Module học ranking để dành cho Paper 2.

## 7. Tài nguyên và cấu trúc bài

Lịch dự kiến trong proposed_jobs.csv có 4 khối × 15 lượt. Mỗi khối chia 3 phiên, mỗi phiên 5 lượt trên 2 GPU, một GPU chạy 3 lượt và GPU còn lại chạy 2. Đây là ma trận đề xuất, chưa có notebook training P4.

- P3 NICO++ thực đo 20 lượt trên Tesla T4, trung bình 39,27 phút/lượt. P4A ước khoảng 19,6 GPU-giờ. Mỗi phiên có khoảng 118 phút training trên GPU bận nhất nếu tốc độ tương đương. Dành thêm thời gian cho giải nén, trace, checkpoint và test. Với giới hạn 2–2,5 giờ, chọn 6 phiên × 5 thay vì 4 phiên × 7–8. Nếu mỗi lượt vượt 45 phút đều đặn, cân nhắc 4 lượt/phiên.
- Waterbirds CE P2 trung bình 37,54 phút/lượt trên 15 lượt. P4C ước khoảng 9,4 GPU-giờ, 3 phiên. Chi phí P4B chờ benchmark kiến trúc. Không dùng tốc độ ResNet-50 làm cam kết cho ConvNeXt.
- Bản tối thiểu cho riêng câu hỏi CE là 15 lượt. Bản đồng bộ hai loss là 30. Thêm kiến trúc thành 45. Thêm ESS thành 60. Thêm scorer độc lập thành 75 cộng pilot. Không có ngưỡng số lượt bảo đảm accept.

**Viết lại thành 7 phần.** Mở đầu bằng ví dụ A−F có thể che khuất G. Đặt Related Work trước protocol và mệnh đề bất biến. Đưa Waterbirds cùng NICO++ mới vào bảng chính A/B/F, R, G. Tiếp theo giải thích thay đổi nhóm yếu nhất và phạm vi tổng quát hóa. Giữ FastDRO là mục phụ. Kết bằng quy trình audit, phạm vi nhãn nhóm và giới hạn. Đưa các đường cong lịch sử năm nhánh, nhật ký, ma trận từng seed và kiểm tra solver chi tiết vào phụ lục nếu venue cho phép. Không ghép Pos/Neg cũ vào A/B/F mới. Không xóa kết quả trái chiều. Chốt giới hạn trang khi đã có hội nghị cụ thể.

**Điểm dừng.** Sau P4A rà lại kết luận và mọi sai khác. Nếu lỗi kỹ thuật, sửa trước khi mở rộng. Nếu kết quả hợp lệ nhưng yếu hơn, cập nhật phạm vi, không chạy thêm seed chỉ để tìm dấu thuận lợi. Sau P4B và P4C có thể dừng nếu trọng tâm vẫn là kiểm toán OT. Trước khi nộp, ánh xạ mỗi claim sang bảng, cohort, split, checkpoint, script và mức độ xác nhận. Ghi 180 lượt lịch sử có 10 đối chứng chạy lại, báo cáo riêng số lượt mới thực sự đã chạy.
