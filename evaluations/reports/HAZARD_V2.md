# SeeVia · Cảnh báo vật cản v2 · 09/12/2026

## Kết quả nghiệm thu

| Tiêu chí | Kết quả |
| --- | --- |
| Cảnh báo trong nhà giảm ≥5× | 600 → 44 với P1, → 61 với FT 11s QVGA trên 51.120 khung. Giảm 9,84×. |
| Vật đứng yên ≤1 lần nhắc / 30 s | Đạt. Sau lần báo đầu còn 0 lần nhắc trong ca kiểm một vật. |
| Recall trong lối không giảm | 34,19 % → 82,84 % trên non-COCO test QVGA. |
| Người và xe tiến gần lên mức 3 ≤300 ms | Đạt trên ca danh nghĩa 8 fps. Split nhiễu/rụng khung còn trượt. |
| Server p90 ≤30 ms, một kính | FT 11s QVGA 8 fps 12,85 ms. Đạt. |
| Toàn bộ test VH | Đạt. 1.744 pass, 2 skip. |

Bản gốc là VH `8782a31` trên nhánh tích hợp. Phần triển khai và bàn đo nằm trên `vat-can-v2`. Các cờ thử nghiệm được cấp qua env của từng tiến trình. 29 cảnh báo trong 3,5 phút là số từ báo lỗi kính thật. Hồ sơ ngày 09/12 có ảnh lượt rời, vì vậy replay trong báo cáo đo hành vi trên cảnh tĩnh thay cho chuỗi JPEG nav của sự cố.

Các commit triển khai gồm P1 `bf56df4`, `a7b9776`, `9a7d998`, P2 `27bd423`, `c9c21da`, P3 `f977428` và bàn đo `0344bed`.

## P1 · Luật mức và chống làm phiền

- Luật v2 ghép IoU ≥ 0,2 theo nhóm lớp, mỗi hộp gán tối đa một track. Track nhớ thời điểm thấy cuối, hướng, lịch sử diện tích 1 giây và lần đã cảnh báo. Nó được phép báo lại sau khi mất dấu ít nhất 2 giây, đổi hướng có dung sai, tăng mức do tiến gần, hoặc đến hạn 2 giây và diện tích tăng rõ cả trong lịch sử lẫn so với lần báo trước.
- Luật dùng tăng diện tích trên 20% trong 100–250 ms cho ca nhanh và so trung vị các mẫu đầu/cuối trong cửa sổ cho xu hướng dài hơn. Với xe thấp bị cắt đáy, bề rộng hộp hỗ trợ xếp mức 3. Tăng chậm chỉ tạo cảnh báo xe khi hộp còn giao với dải giữa ảnh. Ghế băng và vật tĩnh cần vừa rất lớn vừa có dấu hiệu tiến lại gần mới lên mức 3. Xe đứng yên chỉ lên mức 3 trực tiếp khi chiếm trên 45% ảnh và đạt điểm từ 0,85.
- Mức 2 xác nhận đủ khoảng 104 ms theo mặc định. Mức 3 phát ngay khi đủ điều kiện. Mỗi khung gửi tối đa một cảnh báo, ưu tiên mức rồi điểm. Vật đã báo có thể nhường lượt cho một vật khác. Hộp xe dưới ngưỡng vẫn cập nhật chuyển động nhưng mức của chính hộp đó bằng 0.

### Chọn điểm xe chỉ trên validation

Dùng `dets_any` từ bàn đo val 1.266 ảnh đã lưu. Lọc nhóm non-COCO, ảnh giả lập qua kính, hộp xe trong lối và so đúng lớp tại IoU ≥ 0,5. Có 248 GT trong lối. Chọn ngưỡng nhỏ nhất trong {0,55, 0,60, 0,65, 0,70} cải thiện precision xe của cả bốn model so với 0,35. Các nhóm còn lại giữ 0,35.

| Model | Precision tại 0,35 | Precision tại 0,55 | GT xe bắt đúng |
| --- | --- | --- | --- |
| coco_n | 32,03 % | 35,71 % | 50 → 35 / 248 |
| ft_11s_last | 89,24 % | 92,38 % | 199 → 194 / 248 |
| ft_26s_last | 89,47 % | 91,40 % | 204 → 202 / 248 |
| ft_11m_last | 90,09 % | 91,16 % | 200 → 196 / 248 |

### Chuỗi hộp từ bàn hazard_scenarios

Mốc bắt đầu tính trễ là khung đầu tiên có vật trong hành lang hình học Z < 2 m và |X| < 0,6 m. Cảnh báo sớm hơn mốc này được tính là kịp. Các case chiếu pinhole và bơm hộp giả vào tracker. Mỗi loại chạy 50 seed. Số đo thể hiện luật sau detector.

| Split | Ca | Cũ ≤300 ms | v2 ≤300 ms | Muộn nhất có mức 3 (ms) |
| --- | --- | --- | --- | --- |
| 8 fps danh nghĩa | Người tiến thẳng | 0/50 | 50/50 | 0,0 |
| 8 fps danh nghĩa | Xe máy tiến thẳng | 0/50 | 50/50 | -125,0 |
| 8 fps danh nghĩa | Người + rung | 0/50 | 50/50 | 250,0 |
| 8 fps danh nghĩa | Xe máy + rung | 8/50 | 49/50 | 125,0 |
| 5 fps danh nghĩa | Người tiến thẳng | 0/50 | 50/50 | 0,0 |
| 5 fps danh nghĩa | Xe máy tiến thẳng | 0/50 | 49/50 | 0,0 |
| 5 fps danh nghĩa | Người + rung | 0/50 | 45/50 | 400,0 |
| 5 fps danh nghĩa | Xe máy + rung | 6/50 | 49/50 | 0,0 |
| Test nhiễu + rớt khung | Người tiến thẳng | 0/50 | 25/50 | 505,1 |
| Test nhiễu + rớt khung | Xe máy tiến thẳng | 15/50 | 44/50 | 123,4 |
| Test nhiễu + rớt khung | Người + rung | 0/50 | 23/50 | 405,5 |
| Test nhiễu + rớt khung | Xe máy + rung | 20/50 | 42/50 | 0,0 |
| Test nhiễu + rớt khung | Xe máy xuất hiện đột ngột | 8/50 | 30/50 | 257,2 |

Phân tích các seed trượt hoặc muộn của split test trong cửa sổ 500 ms trước tới 300 ms sau mốc nguy hiểm.
Trong 6 seed xe máy tiến thẳng trượt, 5 chỉ có tối đa một hộp vừa trong lối vừa đạt ngưỡng xe trong cửa sổ.
Ở nhóm người tiến thẳng, 23/25 seed trượt vẫn có từ hai hộp trong lối trở lên, nên mất khung chỉ giải thích một phần.
Thử giảm ngưỡng hình học của người trên split dev kéo số ca người tiến thẳng kịp thời từ 27/50 lên 46/50, đồng thời tăng cảnh báo ở ca người cắt ngang an toàn từ 1 lên 7. Giữ ngưỡng bảo thủ.

Với một hộp đứng yên ở giữa, cả xe lẫn ghế băng đều **15 cảnh báo mức 3 → 1 cảnh báo mức 2 trong 30 giây ở 8 fps**. Sau tiếng đầu có 0 lần nhắc. Kiểm thử thêm trường hợp hai xe cùng lớp và hướng, hộp biến mất ngắn rồi trở lại, hộp dưới ngưỡng và xe đi ngang bên lề.

| Split | Ca an toàn | Tổng số cảnh báo | Luật cũ p50/p90 ms | Luật v2 p50/p90 ms |
| --- | --- | --- | --- | --- |
| 8 fps danh nghĩa | 600 | 50 → 2 | 0,01 / 0,01 | 0,07 / 0,12 |
| 5 fps danh nghĩa | 600 | 50 → 0 | 0,01 / 0,01 | 0,08 / 0,12 |
| Test nhiễu + rớt khung | 2003 | 1012 → 407 | 0,01 / 0,01 | 0,08 / 0,13 |

Cột trễ lớn nhất tính trên các seed có phát. Seed trượt được giữ trong mẫu số.

## P2 · Model, recall và báo oan trong nhà

### Phương pháp

- Obstacle-Dataset test 1.583 ảnh, chấm recall trong lối không phân lớp tại IoU ≥ 0,5 theo `hazard_models.lane_pr`. Nhóm chính non-COCO có 775 GT trong lối. Mỗi ảnh được đổi kích thước toàn khung thành 320×240 hoặc 640×480, giữ tọa độ GT chuẩn hóa, rồi nén OpenCV JPEG q15 hoặc q12 tương ứng. Cách đổi tỷ lệ này khác bàn cũ giữ tỷ lệ nguồn, vì vậy baseline đo lại là giá trị so sánh trực tiếp. Tham số JPEG OpenCV là quy ước mô phỏng của bàn đo, khác thang chất lượng của cảm biến ESP32.
- 213 ảnh COCO val 2017 lấy theo caption về bếp, nhà hàng, quán hoặc cửa hàng, có nhãn đồ vật nội thất và loại ảnh có nhãn xe, tàu, thuyền hoặc máy bay. Mỗi ảnh mô phỏng một cảnh đứng yên trong 30 giây ở 8 fps, giữ nguyên detector rồi chạy tracker và quyết định phát trên từng mốc khung. Báo cáo số khung thật sự phát mức ≥2. Chỉ số này đo việc phát quá mức ở các cảnh tĩnh. Một số ảnh có người hay đồ vật thực sự chắn lối, nên tách số cảnh có ít nhất một cảnh báo và số cảnh báo nhãn xe. [COCO](https://cocodataset.org/)
- Chạy thêm 54 JPEG ảnh lượt thật trong ngày 09/12 từ hồ sơ kính được chỉ định, nguyên byte JPEG. Ảnh rời được lặp 30 giây như trên và chưa có nhãn lối đi. Báo số phát để đối chiếu hành vi, không quy mọi lần phát thành báo oan. Ảnh lượt vẫn ở thư mục nguồn, kết quả chỉ ghi mã mẫu và sự kiện.
- Tất cả lần detect dùng `CUDAExecutionProvider` trên RTX 2080 Ti số 0, GPU duy nhất của máy. Bàn đo dừng nếu detector không dùng CUDA. p50/p90 tính trên từng khung sau warmup. Tổng gồm decode JPEG, detector, tracker, chống làm phiền và tạo JSON nếu phát. Đo ngoài mạng. Quá trình export ONNX dùng CPU, inference bàn đo dùng GPU.

### Recall và độ trễ theo cấu hình

| Model | Ảnh | Recall non-COCO | Recall tất cả | Detect p50/p90 ms | Tổng p50/p90 ms | JPEG B/khung |
| --- | --- | --- | --- | --- | --- | --- |
| YOLO11n COCO | QVGA | 34,19 % | 40,50 % | 6,66 / 9,47 | 7,16 / 10,19 | 5246 |
| YOLO11n COCO | VGA | 39,48 % | 49,89 % | 6,64 / 9,12 | 7,95 / 10,86 | 14666 |
| FT 11s | QVGA | 82,84 % | 69,79 % | 6,60 / 9,85 | 7,37 / 10,83 | 5246 |
| FT 11s | VGA | 84,65 % | 72,43 % | 7,24 / 10,24 | 9,02 / 12,49 | 14666 |
| FT 26s | QVGA | 83,48 % | 70,71 % | 6,92 / 10,27 | 7,68 / 11,28 | 5246 |
| FT 26s | VGA | 85,03 % | 71,68 % | 7,11 / 10,54 | 8,71 / 12,70 | 14666 |
| FT 11m | QVGA | 86,06 % | 72,31 % | 7,98 / 11,08 | 8,80 / 12,04 | 5246 |
| FT 11m | VGA | 87,48 % | 75,11 % | 7,28 / 10,31 | 8,87 / 12,32 | 14666 |
| FT 11s input 480 | VGA | 82,97 % | 69,57 % | 10,30 / 13,92 | 11,94 / 15,95 | 14666 |
| FT 11s input 640 | VGA | 68,65 % | 58,01 % | 15,27 / 20,19 | 16,99 / 22,52 | 14666 |
| YOLOv8s-Worldv2 | QVGA | 17,81 % | 14,42 % | 6,82 / 9,26 | 7,45 / 10,05 | 5246 |
| YOLOv8s-Worldv2 | VGA | 34,32 % | 26,83 % | 6,45 / 8,43 | 7,90 / 10,25 | 14666 |

Bảng dùng baseline đo lại bằng cùng bộ JPEG đã cache. p90 tổng QVGA tăng từ 10,19 lên 10,83 ms với FT 11s, tức thêm 0,64 ms cho phương án thử có recall cao hơn. Lượt baseline ban đầu khi GPU đang tải cao đạt 13,49 ms QVGA và 15,25 ms VGA. Các con số paced ở P3 có lịch khung và tải dùng chung riêng.

Chấm lại JSON lịch sử QVGA giữ tỉ lệ nguồn, cùng ngưỡng mới cho xe ở các model FT. coco_11n 37,29 %, ft_11s_last 89,16 %, ft_26s_last 88,65 %, ft_11m_last 90,06 %. Dùng cặp đo mới trong bảng cho so sánh độ trễ.

### Cảnh báo mức ≥ 2 sau chống làm phiền

| Cấu hình | Ảnh | Khung phát ≥2 / tổng | Cảnh có phát / 213 | Mức 3 | Nhãn xe |
| --- | --- | --- | --- | --- | --- |
| Cũ · COCO | QVGA | 600/51120 (1,17 %) | 40 | 150 | 0 |
| Cũ · COCO | VGA | 855/51120 (1,67 %) | 57 | 225 | 0 |
| P1 · COCO + area v2 | QVGA | 44/51120 (0,09 %) | 40 | 0 | 0 |
| P1 · COCO + area v2 | VGA | 65/51120 (0,13 %) | 57 | 0 | 0 |
| FT 11s + area v2 | QVGA | 61/51120 (0,12 %) | 54 | 0 | 3 |
| FT 11s + area v2 | VGA | 59/51120 (0,12 %) | 52 | 0 | 1 |
| FT 26s + area v2 | QVGA | 53/51120 (0,10 %) | 49 | 0 | 1 |
| FT 26s + area v2 | VGA | 49/51120 (0,10 %) | 47 | 0 | 0 |
| FT 11m + area v2 | QVGA | 56/51120 (0,11 %) | 51 | 1 | 2 |
| FT 11m + area v2 | VGA | 55/51120 (0,11 %) | 50 | 1 | 2 |
| YOLOv8s-Worldv2 + area v2 | QVGA | 33/51120 (0,06 %) | 31 | 0 | 0 |
| YOLOv8s-Worldv2 + area v2 | VGA | 74/51120 (0,14 %) | 64 | 0 | 0 |
| FT 11s input 480 + area v2 | VGA | 42/51120 (0,08 %) | 37 | 0 | 0 |
| FT 11s input 640 + area v2 | VGA | 34/51120 (0,07 %) | 33 | 0 | 1 |

Ảnh lượt thật, suy luận trên JPEG nguyên gốc, model input 320.

| Cấu hình | Khung phát ≥2 / tổng | Ảnh có phát / 54 | Mức 3 | Nhãn xe |
| --- | --- | --- | --- | --- |
| Cũ · COCO | 330/12960 (2,55 %) | 22 | 30 | 315 |
| P1 · COCO + area v2 | 2/12960 (0,02 %) | 2 | 0 | 1 |
| FT 11s + area v2 | 10/12960 (0,08 %) | 9 | 0 | 6 |
| FT 26s + area v2 | 32/12960 (0,25 %) | 32 | 16 | 26 |
| FT 11m + area v2 | 21/12960 (0,16 %) | 21 | 7 | 18 |
| YOLO-World + area v2 | 1/12960 (0,01 %) | 1 | 0 | 0 |

Trên QVGA, **P1 giữ COCO giảm 13,64×** số khung phát trong nhà. FT 11s + v2 giảm **9,84×** so với bản cũ và nâng recall **34,19 % → 82,84 %**. Profile obstacle dùng FT 11s vì cải thiện recall lớn với ngân sách của model nhỏ. Giữ chế độ này ở dạng thử nghiệm do kết quả deadline ở split nhiễu. Số cảnh COCO có ít nhất một lần phát tăng từ 40 lên 54. Mức giảm chủ yếu đến từ việc bỏ nhắc lặp. Các màu/phản chiếu và độ nghiêng máy trên kính thật cần đo chuỗi riêng. 320 trên VGA có recall cao hơn 320 trên QVGA. Hai bản export VGA input 480/640 tăng trễ và giảm recall so với VGA input 320 trong phép đo này.

### Open-vocabulary

Đã đóng băng từ vựng tiếng Anh cho YOLOv8s-Worldv2 trước khi xuất ONNX tĩnh 320. Từ vựng gồm shopping cart, stairs, door, glass door, table, chair, pole, wall, person, motorcycle, car, bicycle, traffic cone, curb, pothole, trash can. Đầu ra (1, 20, 2100) dùng cùng decoder ONNX và chung luật đánh giá. [Ultralytics YOLO-World](https://docs.ultralytics.com/models/yolo-world/)

Detect p90 QVGA **9,26 ms**. Trong trần 15 ms của bài thử. Benchmark hiện chưa có nhãn cửa kính, bậc, lề, hố hay xe đẩy để xác nhận recall của những lớp này. Recall QVGA chỉ 17,81 % so với 34,19 % của COCO, nên giữ ngoài profile.

### Dữ liệu công khai cho lớp còn thiếu

| Lớp | Nguồn |
|---|---|
| Bậc đơn, bậc thang | 5.538 ảnh, nhãn bậc/lối dốc. Có chiều cao bậc theo nhóm để phân loại mức. [Accessibility Barriers](https://zenodo.org/records/6382090) |
| Lề đường | Mặt nạ curb, curb cut, sidewalk. Có thể dựng hộp từ mask hoặc huấn luyện head segmentation nếu cần mặt cắt lối đi. [Mapillary Vistas](https://github.com/mapillary/mapillary_vistas) |
| Hố | Lớp D40 pothole, ảnh đường ở nhiều quốc gia. Bổ sung ảnh góc kính nhìn xuống mặt đường. [RDD2022](https://arxiv.org/abs/2209.08538) |
| Cửa kính | Mask kính trong cảnh thực. Tách cửa khỏi cửa sổ và vách cố định bằng nhãn bổ sung. [GSD](https://jiaying.link/cvpr2021-gsd/) |
| Xe đẩy hàng, xe đẩy khay | 2.793 ảnh định dạng YOLO gồm cả cảnh nền. Thu thêm xe đẩy khay inox trong quán để bắt đúng kiểu vật gây lỗi. [Shopping Trolley Dataset](https://data.mendeley.com/datasets/vj9g4mn4vv/1) |

Đợt này dùng checkpoint sẵn và so model mở. Chưa train thêm các lớp trên. Khi mở rộng bộ dữ liệu cần tách theo clip/địa điểm và bổ sung kiểm thử tại Việt Nam để tránh ảnh gần trùng giữa các split.

## P3 · Camera và hợp đồng với kính

| Cấu hình | Ảnh | fps | Khung | Server p50/p90 ms | Ngân sách |
| --- | --- | --- | --- | --- | --- |
| YOLO11n + luật cũ | QVGA | 8 | 64 | 11,85 / 27,98 | Đạt |
| YOLO11n + luật cũ | VGA | 8 | 64 | 14,08 / 61,88 | Vượt 30 ms |
| FT 11s + v2 | QVGA | 8 | 80 | 11,34 / 12,85 | Đạt |
| FT 11s + v2 | VGA | 8 | 80 | 13,07 / 14,45 | Đạt |
| FT 11s + v2 | QVGA | 5 | 80 | 10,88 / 18,49 | Đạt |
| FT 11s + v2 | VGA | 5 | 80 | 12,20 / 14,51 | Đạt |

Lượt paced gửi JPEG theo đồng hồ thực, gồm dispatch executor, xử lý và tạo JSON. Không tính mạng, audio, nén tại kính hoặc thời gian chờ khung. So QVGA với VGA cùng checkpoint và lưu GPU lúc đầu/cuối mỗi lượt để thấy biến động của tải dùng chung. JPEG giả lập trung bình 5.246 B QVGA và 14.666 B VGA, tương đương khoảng 42 và 117 kB/s ở 8 fps trước overhead WebSocket.

JSON server gửi mặc định **`{"t":"cam","size":"qvga","fps":8,"quality":15,"mode":"nav"}`**. OCR gửi VGA 5 fps q12 và `mode:"ocr"`, gồm cả luồng thử lại đọc tiền. Nav VGA q12 có cờ riêng. Firmware cũ chỉ đọc size/fps/quality.

Sửa firmware ở lượt riêng. Tại `src/net/device_session.cpp`, đọc `mode` của khung cam và chuyển vào callback `onCam` trong `device_session.h`. Tại `src/audio/audio_service.cpp::hCam`, dùng mode hợp lệ để chọn `LIVE_NAV` hoặc `LIVE_OCR` rồi tiêu thụ `s_pendingLive`. Nếu mode vắng hoặc lạ thì giữ cơ chế reply pending rồi suy luận từ size. `cameraParseSize` chỉ chọn cỡ cảm biến. Kiểm trên kính thực các đường nav VGA bật độc lập, OCR xen ngang rồi trở về nav VGA, nhấn nút và giữ nav qua mốc timeout OCR, sau đó kiểm `end`, tải mạng và p90 từ camera đến loa. Kính hiện tại vẫn dùng QVGA. Repo firmware và kính chưa được sửa/nạp.

## Cách bật bản thử và quay lui

Cấp các biến sau vào môi trường của riêng tiến trình VH thử. Worktree hiện dùng liên kết đến `.env` của bản thật.

```bash
HAZARD_LOGIC=area
HAZARD_AREA_V2=1
HAZARD_VEHICLE_MIN_SCORE=0.55
HAZARD_MODEL_PROFILE=obstacle
HAZARD_MODEL_PATH=/data/work/luanhh/local/SeeVia_system/evaluations/train/models/ft_11s_last_320.onnx
HAZARD_IMGSZ=320
HAZARD_CAM_SIZE=qvga
HAZARD_CAM_FPS=8
```

`HAZARD_MODEL_PROFILE=obstacle` đi với bảng 20 lớp đã commit và đối chiếu thứ tự lớp trong metadata ONNX. Nếu đặt riêng `HAZARD_CLASSES_JSON` thì đường tùy chỉnh vẫn ưu tiên file đó. Cấu hình trên dùng đúng model đã đo và không cần thay symlink model. Quay lui về bản cũ bằng `HAZARD_AREA_V2=0`, `HAZARD_MODEL_PROFILE=coco`, bỏ path fine-tune và giữ QVGA/8 fps. `HAZARD_LOGIC` mặc định vẫn là `area`, nhánh `predict` giữ lựa chọn riêng.

## Kiểm chứng và tái lập

- `CUDA_VISIBLE_DEVICES=0 ~/.venvs/seevia/bin/python -m pytest -q` → **1744 passed, 2 skipped, 8 warnings in 164.08s (0:02:44)**. Test WebSocket kiểm tra mode của Nav và OCR cùng cấu hình VGA/5 fps.
- Lượt test song song đầu tiên có 5 ca OCR lỗi cấp phát khi cuBLAS tạo handle. Log `pytest_gpu_pressure.log` giữ lỗi gốc. Lượt cuối chạy riêng sau ma trận. Benchmark inference dùng CUDA, bench logic dùng hộp tổng hợp và test WebSocket dùng TestClient.

Biến đối chiếu trong shell của worktree:

```bash
root=/data/work/luanhh/local/SeeVia_system
vh="$root/vh-vat-can"
out="$root/evaluations/results/hazard_v2"
bench="$vh/evaluations/bench/hazard_v2.py"
export SEEVIA_VH_DIR="$vh" PYTHONPATH="$root/evaluations:$vh"
export CUDA_VISIBLE_DEVICES=0 ONNX_DEVICE=cuda
cd "$vh"
~/.venvs/seevia/bin/python "$bench" --out "$out" calibrate
HAZARD_BENCH_FPS=8 ~/.venvs/seevia/bin/python "$bench" --out "$out" logic
~/.venvs/seevia/bin/python "$bench" --out "$out" capture
~/.venvs/seevia/bin/python "$bench" --out "$out" model --tag ft_11s_recheck \
    --weights "$root/evaluations/train/models/ft_11s_last_320.onnx" --profile obstacle \
    --real-dir "$root/visioncare-host-demo/storage/turns/2026-12-09/glasses-123" --paced 80
```

Lệnh `indoor` đọc `instances_val2017.json` và `captions_val2017.json` từ COCO val 2017 trong thư mục kết quả, tải JPG theo manifest. Hai bản ONNX 480/640 xuất từ `ft_11s/weights/last.pt` với opset 17, batch tĩnh, simplify tắt. Cùng nguồn checkpoint với 320. Tệp `world_classes.json` lưu bảng lớp của YOLO-World. Manifest, SHA-256 của các ONNX, log cài gói, kết quả JSON và log pytest ở `SeeVia_system/evaluations/results/hazard_v2/`.

### Gói cài vào `~/.venvs/seevia`

Dùng `uv pip install --overrides` để pin `torch==2.9.1+cu130`, `torchvision==0.24.1+cu130` và giữ các gói NVIDIA hiện có. OpenCV headless có sẵn cung cấp `cv2`. Đối chiếu danh sách gói trước/sau thấy 19 gói mới, không có gói bị thay hoặc gỡ. Không cài torch cu12.

- Export và model mở: `ultralytics==8.4.231`, `onnx==1.23.2`, `torchvision==0.24.1+cu130`, `clip==1.0` từ Ultralytics/CLIP commit `7ffa84b`.
- Phụ thuộc: `contourpy==1.4.0`, `cycler==0.12.1`, `fonttools==4.69.1`, `ftfy==6.3.1`, `kiwisolver==1.5.1`, `matplotlib==3.11.2`, `ml_dtypes==0.7.0`, `nvidia-ml-py==13.615.71`, `polars==2.2.0`, `polars-runtime-32==2.2.0`, `psutil==7.2.2`, `pyparsing==3.3.3`, `ultralytics-platform==0.1.145`, `ultralytics-thop==2.2.5`, `wcwidth==0.9.6`.
