# Handoff Kaggle · Chạy A và E1 song song, sau đó chạy E2

**Khởi chạy A và E1 trong hai phiên độc lập. Chờ cả hai hoàn tất rồi mới chạy E2.** Mỗi phiên chọn **GPU T4 ×2**, bật **Internet** và bấm **Save & Run All**. Nếu Kaggle chỉ cấp một phiên 2×T4, chạy lần lượt A → E1 → E2.

## Đợt 1 · Hai notebook chạy song song

| Notebook | Input cần gắn qua **Add Input** | File cần giữ từ **Output** | Ước tính |
|---|---|---|---|
| [A · Tune temperature trên Block C truck-rare](../notebooks/OTDiag_BlockC_TruckRare_TuneTemperature_9runs_2xT4.ipynb) | Dataset RoadVehicles đã dùng ở P1, chứa `RoadVehicles_4x8_POTER_final.zip` hoặc thư mục đã giải nén có `metadata.csv`, `composite_manifest.parquet` và `images/`. | **`BlockC_TruckRare_Temperature9.zip`** | 4,5–5 giờ |
| [E1 · NICO++ B2 12×](../notebooks/OTDiag_E1_NICO_B2_12x_9runs_2xT4.ipynb) | NICO++ Track-1 dưới dạng `track_1.zip` hoặc thư mục ảnh đã giải nén. Nếu chưa gắn ảnh, notebook sẽ thử tải qua Internet. Manifest B2 đã nhúng sẵn. | **`NICO_B2_E1_results.zip`** | 3,25–4,25 giờ |

File cũ `OTDiag-P1-BlockC-TruckRare-backup.zip` chứa chín lượt P1. Để nhận diện đúng ZIP của A, mở `BlockC_TruckRare_Temperature9.zip` và tìm **`summaries/selected_temperature.json`**. Đây là temperature thắng khi so sánh T = 1, 2, 4 trên validation.

## Nếu A hoặc E1 bị ngắt

Bản notebook có phục hồi sẽ in dòng **Recovery folder** khi chạy. A lưu tại `/kaggle/working/OTDiag_A_resume/`, E1 lưu tại `/kaggle/working/OTDiag_E1_resume/`. Mỗi GPU ghi riêng cho lượt của mình. Sau mỗi 10 epoch hoàn tất, log có dòng **CHECKPOINT**. Thư mục chứa trạng thái train mới nhất của mỗi lượt đang chạy và model tốt nhất của các lượt đã xong.

- **Phiên còn giữ file:** bấm **Run All** lại. Dòng **RESUME** cho biết số epoch đã hoàn tất tại mốc khôi phục. Các lượt đã có kết quả validation đầy đủ được bỏ qua.
- **Mở phiên mới:** dùng **Add Input** gắn output đã lưu của phiên trước, giữ nguyên cả thư mục `OTDiag_A_resume` hoặc `OTDiag_E1_resume` cùng các tệp bên trong. Gắn lại input ảnh ban đầu rồi **Run All**. Kaggle phải còn giữ output hoặc bạn phải có bản sao của thư mục đó. Chỉ ghi vào `/kaggle/working` chưa đảm bảo file sống sót nếu máy ảo bị thu hồi trước khi lưu output.
- **Phiên cũ đã chạy trước bản cập nhật:** cứ để chạy đến hết. Bản cũ dùng lại lượt đã hoàn tất trong cùng phiên, nhưng chưa lưu optimizer giữa lượt. Thay file notebook ở repo không nâng cấp phiên đang chạy.

Hai ZIP kết quả dùng cho E2 vẫn lấy theo danh sách bên dưới. Khi khôi phục giữa lượt, trạng thái ngẫu nhiên của tiến trình chính được nạp lại; augmentation trong các worker nạp ảnh có thể khác đôi chút sau khi khởi động lại.

## Đợt 2 · Gắn đúng input vào E2

Mở [E2 · Chuyển temperature từ RoadVehicles sang NICO++ và tune tại B2](../notebooks/OTDiag_E2_NICO_B2_TransferTune_9runs_2xT4.ipynb). Trong **Add Input**, gắn output của **cả hai phiên đã hoàn tất** để E2 đọc được hai ZIP sau. Giữ nguyên tên file.

- [ ] **Từ A** — `BlockC_TruckRare_Temperature9.zip`
- [ ] **Từ E1** — `NICO_B2_E1_results.zip`
- [ ] **Ảnh cho E2** — gắn lại cùng dataset **NICO++ Track-1** đã dùng cho E1, hoặc bật Internet để notebook tải ảnh. Hai ZIP kết quả cung cấp temperature, manifest và điểm OT. E2 vẫn cần ảnh để train.

Bấm **Save & Run All**. E2 kiểm tra lựa chọn từ validation của A, dùng lại đúng điểm OT của E1 và chạy 9 lượt. Sau khoảng **3,25–4,25 giờ**, tải **`NICO_B2_E2_results.zip`** từ Output. Bảng `paired_contrasts.csv` trong ZIP này ghi chênh lệch WGA và accuracy trung bình theo từng seed.

**Tổng thời gian chờ ước tính** là **8–10 giờ** nếu A và E1 chạy song song, hoặc **11–14 giờ** nếu chỉ dùng một phiên tại một thời điểm. Thời gian tải ảnh và chờ Kaggle cấp GPU có thể kéo dài lịch này.
