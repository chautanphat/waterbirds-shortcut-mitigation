# RoadVehicles benchmark — Handoff chạy 24 lượt đối chứng

**Mục tiêu.** Đo xem ERM và POTER mặc định thay đổi WGA như thế nào khi chuyển từ **một nền trội** sang **hai nền đồng trội** mỗi lớp xe. Thực hiện trên hai cách gán nền, với cùng tập test RoadVehicles. Đợt chạy này cung cấp kết quả cho bài benchmark `paper_roadvehicles/main.pdf`. Tình trạng kiểm tra ngày 07/12/2026.

**Notebook chạy.** `notebooks/RoadVehicles_Topology_A_2GPU.ipynb` và `notebooks/RoadVehicles_Topology_B_2GPU.ipynb` đã bật sẵn **18 lượt/cặp**, gồm 12 lượt lõi và sáu lượt uniform có hoàn lại. Cả hai nhúng mã train, ma trận, manifest test và split validation. Mỗi bản chạy độc lập với cùng ZIP RoadVehicles, tạo metadata và cache tự động, rồi xuất backup riêng theo cặp. Nếu phiên hết giờ, gắn backup cùng cặp vào Add Input và chạy lại notebook đó.

## 1. Đã có gì và còn thiếu gì

| Hạng mục | Đã có | Còn thiếu trước khi chốt phần tương ứng |
|---|---|---|
| Manuscript | `paper_roadvehicles/main.pdf` (9 trang), `paper_roadvehicles/main.tex`, `paper_roadvehicles_overleaf.zip`. Bảng Hard/Moderate, sweep 1×/2×/4× và phân tích độ phủ đủ 32 ô. | Kết quả topology để thêm vào bài. Hai phân bổ Hard/Moderate hiện thay đổi cả N và sức dự đoán của nền. |
| Ảnh và test cố định | `data/RoadVehicles_4x8_POTER_final.zip` chứa 12.000 JPEG, metadata và manifest provenance. Tập test có 2.880 ảnh, 90 ảnh/ô. Đã kiểm tra 2.880/2.880 hash trên thư mục dữ liệu hiện tại. | Người nhận cần được cấp bản ZIP hoặc thư mục ảnh đúng phiên bản. Khả năng dựng từ nguồn thô bên ngoài repo và quyền phân phối riêng bộ ảnh vẫn đang chờ xác minh. Đợt chạy nội bộ dùng archive hiện có. |
| Kiểm lại bảng cũ | `road_vehicles_4x8_poter/reproduction/` có manifest test, verifier, và dự đoán ERM của ba seed mỗi regime. Lệnh `paper-row` tái tính đúng dòng ERM từ dự đoán lưu sẵn. `revision_roadvehicles/metrics_by_seed.csv` và `accuracy_by_group_seed.csv` lưu các kết quả đã kiểm. | Sáu file dự đoán mẫu phục vụ kiểm lại số, còn các checkpoint của lượt mới do người chạy lưu. |
| Đối chứng topology | Cặp A lấy từ `revision_roadvehicles/evidence.json`. Cặp B dưới đây đổi cách gán nền. Bốn ma trận đã được đối chiếu với dung lượng từng ô của pool train. | Notebook tạo **4 manifest có ID ảnh cụ thể** và lưu số lượng, provenance và hash. Chưa có lượt topology đủ 300 epoch. |
| Reference và checkpoint selection | `revision_roadvehicles/proposed_validation_split.csv` có hai pool validation tách theo ID nguồn đã ghi nhận. Mỗi pool 960 ảnh, 30/ô. Có 420 ảnh được đánh dấu `ot_reference=True` ở phía reference. | Dùng các ID đó để tạo hai metadata cho pipeline. Các bảng lịch sử dùng giao thức reference/selection khác. |
| Code train | Notebook 2×T4 có queue, kiểm cache theo ID, bảng kết quả từng nhóm và xuất backup. Dùng `fast_matrix_c_hard_worker.py` và `extract_features.py`. | Người chạy cấp dataset đúng phiên bản và thực hiện phiên GPU A/B. |
| Chất lượng benchmark | `revision_roadvehicles/human_audit_images.zip` có 320 ảnh đã đổi tên mù và phiếu chấm. Key ở `human_audit_coordinator_key.csv`. | Chưa có kết quả hai người chấm độc lập và probe full/foreground-only/background-only. Hai việc này thuộc đánh giá benchmark, nằm ngoài 24 lượt topology và có thể tiến hành song song. |

SHA-256 của archive đang dùng: `7b3dc0dbdddf3ad4b282474a3bdd45b20c4a825ec3050da0f2cc57de705331d6`. Metadata và ảnh nằm dưới `data/final_dataset/` bên trong ZIP. Từ gốc repo, khi có thư mục ảnh, kiểm tra bằng:

```bash
python road_vehicles_4x8_poter/reproduction/reproduce.py verify data/roadvehicles/data/final_dataset
python road_vehicles_4x8_poter/reproduction/reproduce.py paper-row
```

Dòng ERM cần hiện Moderate Avg **91.02%**, WGA **83.33 ± 1.11%**, Hard Avg **86.53%**, WGA **63.70 ± 2.31%**. Các ± là SD giữa seed. Đây là soát bảng cũ từ dự đoán lưu sẵn.

## 2. Bốn ma trận cần chạy

Thứ tự hàng `y=0,1,2,3` là car, motorcycle, truck, bicycle. Thứ tự cột `place=0..7` là highway, parking lot, downtown, bridge, construction site, desert road, park, forest path. `group_id = 8*y + place`.

```text
A_single                          A_dual
 60 214  70  12  12  60  12  60     36 142 142  60  36  12  12  60
 60  12  60 214  12  70  12  60     12  12  60 142  60 142  36  36
 70  12  60  12 214  60  12  60    142  36  36  12 142  60  60  12
 60  12  60  12  12  60 214  70     60  60  12  36  12  36 142 142

B_single                          B_dual
214  70  12  12  60  60  60  12    142 142  60  36  36  12  60  12
 12  60 214  12  60  70  60  12     12  60 142  60  12 142  36  36
 12  60  12 214  70  60  60  12     36  36  12 142 142  60  12  60
 12  60  12  12  60  60  70 214     60  12  36  12  60  36 142 142
```

B dùng cùng hoán vị cột **[1, 2, 3, 4, 0, 5, 7, 6]** trên cả hai ma trận A. Cách gán nền trội đổi cho cả bốn lớp. Tập hai nền chính đổi ở ba lớp và giữ cặp park/forest path của bicycle, với thứ tự trội đổi ở nhánh single. Dung lượng dư nhỏ nhất sau khi lấy số lớn hơn giữa single và dual trong một ô là 2 ảnh ở mỗi cặp.

Mỗi ma trận có **N=2.000, 500 ảnh/lớp, 250 ảnh/nền, đủ 32 ô, tối thiểu 12 ảnh/ô**. Trong từng lớp, hai nền chính chuyển từ **214 + 70** sang **142 + 142**. Cả bốn ma trận có `sum_b max_y n[y,b] / 2000 = 56.8%` cho dự đoán nhãn xe chỉ từ nhãn nền trong tập train. MI là **0.590261 bit** ở single và **0.429473 bit** ở dual. Histogram kích thước ô cũng thay đổi. Phát biểu kết quả cho hai **cách phân bổ đã thử**. So sánh này chưa cô lập được số nền trội khỏi MI và histogram.

## 3. Chuẩn bị metadata và cache

1. **Tạo train manifest.** Từ `metadata.csv` của archive, chỉ lấy `split=0` rồi ghép provenance bằng `img_id`. Sắp xếp mỗi ô theo `img_id` trước khi bốc mẫu. Dùng một thứ tự xáo trộn cố định mỗi ô cho cả single và dual trong cùng cặp. Mỗi nhánh lấy prefix theo số đếm của nhánh đó. Cách này giữ tối đa số ảnh chung trong cùng ô và giữ phép so sánh ghép cặp. Dùng seed lấy ảnh **424201 cho A, 424202 cho B** với `numpy.random.default_rng`, duyệt group ID tăng dần. Cố định bốn danh sách này cho mọi train seed và phương pháp. Lưu danh sách theo đúng thứ tự nạp feature, SHA-256 của metadata, số ảnh chung trong từng ô và số foreground/background source chung giữa các cặp. A và B dùng chung pool, vì vậy có thể trùng ảnh và nguồn giữa hai cặp.
2. **Khóa validation và test.** Cho tất cả 24 lượt, dùng đúng 960 ID `pool=selection` cho validation trong worker. Dùng một tập reference cố định gồm đúng 420 ID `ot_reference=True` cho tất cả bốn lượt dựng cache. Đây là 30 ảnh/ô ở 14 ô conflicting được xác định từ protocol gốc. Giữ nguyên danh sách này giữa A, B, single và dual. Kiểm tra nhóm có đủ các lớp và source ID giữa reference/selection không giao nhau. Giữ nguyên đúng 2.880 ID, nhãn, group và JPEG test. Chạy verifier ở phần 1. Giữ nguyên cột `split=0/1/2` và layout ảnh của RoadVehicles.
3. **Tạo hai metadata view cho mỗi manifest.** Một view dùng trong worker với 2.000 train + 960 selection + 2.880 test. Một view dùng trong extractor với cùng **2.000 train theo đúng thứ tự**, 420 reference đặt ở `split=1`, và cùng test. Có thể symlink cây ảnh trên Kaggle. Extractor lấy reference từ `split=1`, nên truyền `--ref_per_group` theo đúng 420 ID (30 mỗi ô có mặt). Dùng cấu trúc `<feature_data_root>/roadvehicles/data/final_dataset/` cho `extract_features.py --dataset RoadVehicles --data_dir <feature_data_root>`. Tham khảo lệnh trong `baselines/poter/scripts/build_kaggle_r1_imbalance_notebooks.py`. Mỗi manifest sinh một cache riêng, dùng chung cache đó cho ba seed POTER. Cùng ResNet-50 ImageNet và preprocessing của extractor cho cả bốn.
4. **Kiểm tra ghép hàng feature.** Hai manifest cùng cấu trúc nhãn có thể có `y_train` giống nhau dù feature thuộc ảnh khác. Extractor trong notebook lưu `train_img_ids` theo thứ tự nạp và `ref_img_ids` theo thứ tự thực tế sau `make_reference_subset`. Launcher kiểm tra các ID và kích thước cache trước khi xếp job. Worker đối chiếu lại thứ tự ID train. Notebook lưu hash cho hai metadata và cache.
5. **Preflight trên Kaggle.** Kiểm tra đúng 4 ma trận, đủ ảnh mỗi ô, mỗi manifest có 500/lớp và 250/nền, không lẫn split, đúng tập test, đúng kích thước feature/cache, đúng GPU và FP16. Chạy thử một epoch ERM và POTER trên một manifest nếu cần kiểm tra plumbing, lưu ra thư mục smoke riêng. Mỗi chạy chính phải lưu riêng output. Ghi GPU, PyTorch/CUDA, manifest SHA, cache SHA và bản source đã dùng.

Lệnh mẫu dựng cache, chạy từ gốc repo. Chuỗi 14 nhóm dưới đây đã đối chiếu với `proposed_validation_split.csv`. Thay các đường dẫn trong dấu góc bằng đường dẫn thật.

```bash
python baselines/poter/extract_features.py --dataset RoadVehicles \
  --data_dir <feature_data_root> --output <manifest_cache.pt> --batch_size 64 --gpu 0 \
  --ref_seed 42 --ref_per_group 4:30,6:30,7:30,9:30,12:30,15:30,17:30,22:30,23:30,24:30,25:30,27:30,28:30,29:30
```

## 4. Ma trận 24 lượt và cấu hình worker

**4 manifest × 2 phương pháp × 3 train seed**. Dùng seed **1, 2, 3** cho mỗi arm. Mỗi cặp A hoặc B có 12 lượt. Train seed khác với seed chọn ảnh. Ví dụ ID `A_single_erm_s1` hoặc `B_dual_poter_s3`.

| Arm | Cấu hình |
|---|---|
| ERM | `--method erm`, cross-entropy, minibatch shuffle thông thường |
| POTER mặc định | `--method poter --cache <cache_của_manifest> --f-power 0.10 --clip-cap 20 --reg-scale 0.03`, cross-entropy, sampling có hoàn lại |
| Cả hai | ResNet-50 ImageNet, 300 epoch, batch 128, SGD `lr=1e-5`, momentum 0.9, weight decay 1.0, FP16, cùng augmentation mặc định của worker, `--eval-every 1`, `--fast-dro-rho 0`. Tối đa Val WGA, hòa thì chọn Val Avg. Giữ lựa chọn này cho mọi job. |

```bash
python baselines/poter/scripts/fast_matrix_c_hard_worker.py \
  --method erm --rv-dir <worker_view> --run-dir <run_dir> --seed 1 \
  --epochs 300 --batch-size 128 --lr 1e-5 --weight-decay 1.0 \
  --eval-every 1 --fast-dro-rho 0
```

Với POTER, đổi method và gắn flags POTER như bảng trên. Worker có log `mean_A/N/C` theo role Matrix C lịch sử. Phân tích thí nghiệm này theo ID ô và theo **ma trận mới**. Với cùng loss, chênh POTER–ERM gồm cả cách lấy mẫu có hoàn lại và sử dụng reference. Nếu cần tách riêng hai yếu tố đó thì phải thêm đối chứng ngoài 24 lượt.

**Đối chứng bổ sung đã cài trong notebook.** Uniform có hoàn lại, cùng CE, thêm 4 manifest × 3 seed = **12 lượt**. Dùng `--method erm --class-balanced` trên đúng manifest 500 ảnh/lớp, nên mọi ảnh có xác suất bằng nhau. So uniform có hoàn lại với ERM để đo chênh do chế độ lấy mẫu. So POTER với uniform có hoàn lại để đo chênh do trọng số OT cùng chế độ lấy mẫu. Tổng là **36 lượt** nếu bật cả hai cặp. Giả định thời gian ~58 phút/lượt thì phần train thêm khoảng **5 giờ 45 phút trên 2×T4**.

Log sweep 2.000 ảnh/300 epoch trên T4 cho mốc **~58 phút/lượt**. Dự trù **~11,5 giờ train** trên 2×T4, một job/GPU, và **14–16 giờ ngân sách GPU** gồm chuẩn bị cache, đổi session và dự phòng. Có thể chạy A/B trong hai session. Lưu tiến độ sau mỗi job. Worker dùng `test_eval.json` như dấu hoàn tất, nên khi thu nhận cần xác minh `epochs_completed == 300` và có đủ test predictions. Đưa lượt chạy dở vào thư mục lưu riêng và chạy lại đúng cấu hình vào thư mục mới.

## 5. Cách báo kết quả và bàn giao

- **Chỉ số chính** là WGA trên 32 nhóm, tính min theo từng model và seed. Trong từng cặp A/B, tính `Δ_ERM = WGA(dual,ERM) − WGA(single,ERM)`, tương tự `Δ_POTER`, rồi tính **`Δ_POTER − Δ_ERM`** cùng seed. Báo ba giá trị ghép cặp, mean và độ phân tán riêng cho A và B. Hai cách gán và ba seed không cung cấp 24 lần lặp độc lập. Kiểm tra cả mức chênh và sự nhất quán giữa hai cách gán.
- **Chỉ số phụ** gồm Avg, trung bình bốn nhóm thấp nhất mỗi seed, nhóm tệ nhất, accuracy từng ô, và độ phủ sampler ở 32 ô. Lưu `img_id,p` sau khi POTER normalize trọng số và thứ tự ảnh tương ứng. Tính số ảnh khác nhau kỳ vọng từ xác suất trong 2.000 lần bốc. ERM duyệt không hoàn lại nên một epoch đầy đủ đi qua toàn bộ 2.000 ảnh. Với các kết quả sát nhau, nhớ một ảnh đúng trong một nhóm test đổi accuracy nhóm **1.11 điểm**.
- **Diễn giải đã chốt.** Nếu cả hai phương pháp thay đổi tương tự, mô tả độ khó của hai phân bổ. Nếu chênh thay đổi của POTER so với ERM cùng chiều ở cả A và B, báo độ nhạy của POTER trong các cấu hình đã thử. Nếu hiệu ứng đảo chiều hoặc biến động lớn, giữ kết quả riêng từng cặp và ghi bất định. Báo cả kết quả gần 0 và nhóm đi lùi. Không chọn seed, tách lại source hay đổi reference dựa trên WGA test.
- **Gói trả về** gồm manifest và hash của bốn train view, danh sách ref/selection/test, 24 thư mục `config.json`, `val.csv`, `test_eval.json`, `test_predictions.csv`, checkpoint tốt nhất hoặc đường dẫn lưu checkpoint, file trọng số POTER, bảng theo seed và theo nhóm, bảng Δ ghép cặp, runtime và ghi chú cho job lỗi. Ghép và kiểm tra ID dự đoán với manifest test trước khi tính chỉ số. Có thể kiểm tra từng file bằng `reproduce.py score <path/to/test_predictions.csv>`.

**Ưu tiên khi giao việc.** Gửi file handoff này, bản paper, checkout có worker/extractor, archive dataset và `proposed_validation_split.csv`. Người chạy khóa bốn manifest và split trước, chạy 12 lượt A và 12 lượt B theo cùng protocol, rồi trả cả kết quả và minh chứng dữ liệu. Đợt này hoàn tất khi có 24 lượt đủ 300 epoch và bảng ghép cặp cho cả hai cách gán.
