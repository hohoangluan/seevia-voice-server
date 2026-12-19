# Firmware kính: việc kính phải làm và endpoint

Dành cho người viết firmware ESP32-S3. Mọi khung, mã và con số đọc từ mã nguồn
(`live/device_session.py`, `live/ws_adapter.py`, `live/protocol.py`, `pipeline/guard.py`,
`pipeline/pending_action.py`, `pipeline/cues.py`, `app.py`, `config.py`) và đối chiếu với E2E thật
(`docs/guides/E2E_FULL_FLOW.md`). Đường chính là **một WebSocket mỗi kính: `WS /v2/session`**.
Đường POST cũ (`/process`) vẫn chạy cho firmware cũ (mục 8).

## 17/12/2026 • OV3660: ảnh lớn, OCR không căn khung, cảnh báo bằng âm thanh

Thay mục 16/12 ở ba điểm: kính **khai năng lực** trong `hello`, server **xin ảnh tới QXGA 2048 × 1536**, và cảnh báo vật cản
tới kính **dưới dạng âm thanh** (không còn khung JSON `hazard`). URL, token, `cue_version`, khung `0x01/0x02/0x03/0x04`, `cam`,
`capture`, `cue`, `end` giữ nguyên. Kính chưa sửa vẫn chạy được: server coi là OV2640 (tối đa `uxga`) và gửi cảnh báo bằng `0x02`.

### 1. `hello` khai năng lực (mới, không bắt buộc)

```json
{"t":"hello","device":"glasses-123","token":"…","cue_version":2,"fw":"2.2.0","accept":"ima_adpcm",
 "camera":{"sensor":"ov3660","max":"qxga"},"urgent_audio":true}
```

| Trường | Ý nghĩa | Thiếu thì |
|---|---|---|
| `camera.sensor` | `ov3660` / `ov2640` (đọc `sensor->id.PID`) | `ov2640` |
| `camera.max` | cỡ lớn nhất kính chụp được **mà không init lại camera**: `qxga` với OV3660 (cấp frame buffer lúc init ở QXGA); **`svga`** với kính XIAO OV2640 nén JPEG bằng phần mềm (16/12). Nhận mọi tên trong `qvga vga svga xga hd sxga uxga qxga` | `uxga` |
| `urgent_audio` | `true` khi kính phát được khung `0x05` (mục 3) | server dùng `0x02` |

Server không bao giờ xin cỡ lớn hơn `camera.max` (cả `cam`, `capture` lẫn `hello_ok.turn_size`).

### 2. Cỡ ảnh

- Thêm tên cỡ **`qxga` = 2048 × 1536** cho `cam` và `capture` (`cameraParseSize`). OV3660 init với `frame_size = FRAMESIZE_QXGA`
  (2 buffer PSRAM ≈ 2 × 630 KB) rồi hạ về cỡ ảnh lượt. Kính OV2640 giữ trần `uxga`.
- **`hello_ok` có thêm ba trường phẳng** (chỉ gửi cho kính có khai `camera`):
  `{"t":"hello_ok",…,"turn_size":"xga","turn_quality":10,"turn_images":3}` → dùng cỡ/chất lượng này cho ảnh lượt `0x01`
  (đang là SVGA q12); `turn_images` xem gạch dưới.
  Không có các trường này thì giữ SVGA q12, một ảnh mỗi lượt.
- **Nhiều ảnh lượt (mới, không bắt buộc):** `hello_ok` có thêm `"turn_images":3`. Kính được gửi **tối đa `turn_images`
  khung `0x01` trong một lượt**: ảnh đầu ngay khi bấm (như cũ, đường đoán sớm dùng nó), thêm 1–2 ảnh trong lúc người dùng
  còn giữ nút, cách nhau ≥ 600 ms. Mọi ảnh phải tới **trước `turn_end`**; ảnh tới sau bị bỏ qua cho lượt đó. Server giữ
  ảnh mới nhất nếu đủ nét, ảnh mới nhất nhoè thì dùng ảnh nét hơn hẳn (`pipeline/image_buffer.py`, Laplacian ở thang QVGA,
  vài ms) — chọn ảnh không cộng thêm độ trễ. Chụp ảnh không được chặn đọc mic I2S (audio `0x03` vẫn đều, khung `0x01` xen
  giữa các khung `0x03` được). Gửi một ảnh như cũ vẫn đúng; server cũ coi ảnh sau đè ảnh trước nên cũng vô hại.
- Trần khung `0x04` nâng **300 KB → 700 KB** (`LIVE_MAX_FRAME_BYTES`). QXGA q10 cảnh nhiều chữ ~250–450 KB. Khung vượt trần bị bỏ.
- Khi đổi cỡ, vẫn bỏ khung cũ tới khi JPEG mang đúng bề rộng mới (luật `cameraSetMode` hiện có). Server nhận khung có bề rộng
  **≥ 0,9 × bề rộng cỡ xin** là ảnh đúng cỡ.

Lệnh server sẽ gửi (fps thấp, ảnh lớn):

| Việc | Lệnh | Ghi chú |
|---|---|---|
| Đọc chữ | `{"t":"cam","size":"qxga","fps":3,"quality":10,"mode":"ocr"}` | chụp **một loạt** ~1–3 s, server tự chọn ảnh nét nhất rồi gửi `end`. **Không còn cue căn khung** (`look_left`, `move_closer`…) |
| Tìm đồ | `{"t":"cam","size":"uxga","fps":4,"quality":12,"mode":"ocr"}` | server có thể hạ `xga` khi đo được fps nhận < 2 |
| Cảnh báo vật cản | `{"t":"cam","size":"qvga","fps":15,"quality":15,"mode":"nav"}` | như cũ |

Kính OV2640 (không khai `camera`) nhận `uxga` thay cho `qxga`. Kính khai `max: "svga"` nhận **`svga`** cho đọc chữ và tìm đồ
(ảnh ≥ 720 px là đủ cỡ, không chờ), `turn_size: "svga"`; tìm đồ không hạ cỡ khi fps thấp. Cảnh báo vẫn `qvga`.

### 3. Cảnh báo vật cản = âm thanh `0x05` (thay khung `hazard`)

- **Server LUÔN gửi cảnh báo bằng âm thanh** (không còn công tắc, kính không bao giờ nhận khung JSON `hazard` nữa).
  Mỗi cảnh báo là **một khung binary `0x05` + một clip ADPCM trọn vẹn**
  (IMA 4-bit, 16 kHz, mono, khối 256 byte như `0x02`), thường ≤ 1,5 s, tối đa ~2 s, ≤ 24 KB. Mức 3 có bíp cao dần và
  lời “Dừng lại! Xe máy phía trước.”, mức 2 có bíp và lời như “Cột bên trái.”. Mức 1, nếu bật, chỉ có bíp.
  Khởi động dựng clip giọng ở nền, clip chưa sẵn phát bíp ngay.
- Kính xử lý `0x05` như **clip khẩn** hiện có của `hazard`: cắt câu đang phát, phát clip ngay, không chờ `reply_end`, không gửi
  `played`. Clip khẩn mới thay clip khẩn đang phát. Đang GIỮ nút thì phát sau khi nhả (luật cũ, mic chung I2S).
- `0x05` **không** bị luật "chặn reply của lượt cũ" bỏ và không cần `reply`/`reply_end` bao quanh. Bấm nút (`pqFlush()`)
  xoá câu nói đang chờ nhưng **giữ clip khẩn mới nhất**, phát ngay sau khi nhả nút.
- Kính chưa khai `urgent_audio` (firmware 2.1.0 hiện tại) nhận cùng clip qua `0x02`. Firmware 2.1.0 có phát được (`hAudio` →
  hàng phát, không cần `reply`), nhưng clip **xếp sau phần câu nói đã đệm trong kính** — đang đọc câu dài thì cảnh báo có
  thể trễ vài giây — và bị bỏ nếu kính đang chặn reply lượt cũ. Vì vậy cần làm `0x05` trước các việc khác.

### 4. Kiểm tại bàn

1. Serial in `hello` có `camera` và `urgent_audio`; log server: `camera=ov3660/qxga urgent=True` (kính XIAO:
   `camera=ov2640/svga urgent=True` — đã thấy trên server thật 16/12 22:38 với fw 2.2.0).
2. Nói "đọc chữ" trước trang sách: kính nhận `cam qxga 3`, gửi vài khung 2048 px rồi nhận `end`; nghe đọc chữ, không nghe cue căn khung.
3. Bật cảnh báo, đưa người/xe vào giữa khung: nghe bíp + câu cảnh báo cắt ngang câu đang đọc.
4. Nhiều ảnh lượt: giữ nút nói "tôi đang cầm gì thế", lắc nhẹ đầu lúc bấm rồi giữ yên. Log server có
   `ảnh lượt: chọn 2/3 (độ nét …)`; hồ sơ lượt có `image.jpg`, `image-2.jpg`, `image-3.jpg`. Audio không bị ngắt quãng.

### 5. Kính XIAO OV2640 nén phần mềm (trả lời góp ý firmware 16/12)

- `camera.max = "svga"`: server đã kẹp mọi lệnh về ≤ SVGA (mục 1, 2). Kính bỏ qua `turn_size`/`turn_quality`/`turn_images`
  vẫn đúng: một ảnh lượt SVGA q12 mỗi lượt.
- Khung nav `cam qvga` ra **400 × 300**, ~5 fps: server nhận được (bộ dò và luật dùng toạ độ chuẩn hoá, mốc thời gian là
  lúc server NHẬN khung). Cứ xin `fps 15`, kính chạy nhanh nhất có thể.
- Ở ~5 fps có hai phần **không chạy** (người dùng chấp nhận 16/12): bù chuyển động nền khi quay đầu (bỏ cặp khung cách
  > 250 ms) và dò người/xe lao ngang vào lối (cần 3 khung trong ≤ 250 ms). Khi đó cảnh báo chỉ dùng luật hộp theo thời gian
  như bản 15/12. Mô phỏng 5 fps có rung nhịp (16/12): báo kịp tụt ~5× so với 15 fps (141 so với 688 ca), báo nhầm không tăng.
  Phần này là việc của server, kính không cần đổi gì.
- `quality` nav giữ 15 (IJG 55). Chưa hạ xuống 20 cho tới khi đo bộ dò trên chính khung của kính.
- Clip `0x05` của server ≤ 24 KB, dưới trần 26 KB của kính.

## 16/12/2026 • Sửa firmware cảnh báo va chạm — ĐÃ THAY BẰNG MỤC 17/12, FIRMWARE BỎ QUA MỤC NÀY

**Từ 17/12 server không còn gửi khung JSON `hazard`** (cảnh báo luôn là clip âm thanh, xem mục 17/12). Phần phát cue
`hazard_1` bên dưới chỉ giữ để tham khảo; firmware không cần giữ đường đó.

**Tiếp tục dùng `WS /v2/session` trên cùng kết nối đã xác thực.** Máy chủ dự báo vật có thể đi vào lối, kể cả vật đứng yên khi người đeo tiến tới. Thay đổi ở kính là cách chọn âm sau khi nhận `hazard`. Giữ nguyên URL, token, phiên bản bộ âm và định dạng khung.

### Camera và gói tin

1. Nhận lệnh `cam`. Với cấu hình cảnh báo mặc định, máy chủ gửi khung text sau.

```json
{"t":"cam","size":"qvga","fps":15,"quality":15,"mode":"nav"}
```

2. Gửi mỗi JPEG mới trong **một khung binary gồm byte `0x04` rồi đến JPEG**, mặc định 320 × 240. Đọc cấu hình từ từng lệnh `cam`. Máy chủ cần chuỗi ảnh để bám vật và ước lượng độ trượt nền khi quay đầu. Kính không cần gửi IMU, tốc độ, tọa độ vật hoặc thời gian dự kiến va chạm.
3. Máy chủ có thể gửi từng khung text dưới đây ngay giữa các khối audio `0x02`. Hai ví dụ là hai cảnh báo riêng biệt.

```json
{"t":"hazard","level":2,"dir":"left","kind":"pole"}
```

```json
{"t":"hazard","level":3,"dir":"center","kind":"motorbike"}
```

4. Đưa từng cảnh báo vào hàng phát khẩn ngay khi nhận. Không chờ `reply_end`, không gửi `played` riêng cho `hazard`. Máy chủ đã lọc bíp lặp và có thể tăng từ mức 2 lên 3 cho cùng vật. Không gộp các khung theo `kind` hoặc chặn mức 3 vì vừa phát mức 2.
5. Tiếp tục gửi ảnh khi kính đang im lặng. Khi nhận `{"t":"end"}`, dừng luồng camera live. Không tự phát câu “đường an toàn” khi không có cảnh báo hoặc khi mất hình.

### Cách sửa bộ phát trên ESP32-S3

**Mỗi khung chỉ phát một bíp `hazard_1` dài 80 ms.** Giữ nguyên `level` để quyết định lời nói. Mặc định máy chủ gửi mức 2 và 3.

| `level` nhận từ máy chủ | Thứ tự đưa clip vào hàng khẩn | Người đeo nghe |
|---|---|---|
| 1, nếu được bật | `hazard_1` | Một bíp |
| 2 | `hazard_1` → `dir_*` | Một bíp và hướng của vật |
| 3 | `hazard_1` → `dir_*` → `stop_now` | Một bíp, hướng của vật, “Dừng lại.” |

- `dir` là **hướng có vật**. `left` chọn `dir_left` “Bên trái.”, `center` chọn `dir_center` “Phía trước.”, `right` chọn `dir_right` “Bên phải.”. Đây không phải lệnh rẽ. Nếu hướng thiếu hoặc lạ, bỏ clip hướng và vẫn phát `stop_now` ở mức 3.
- `kind` dùng cho nhật ký. Nhãn mới hoặc không nhận ra vẫn phát theo mức và hướng. Không đọc tên vật. Hai clip cũ `hazard_2` và `hazard_3` vẫn nằm trong bộ âm. Bỏ cách ghép tên clip từ số mức vì hai clip này phát ba nhịp và một âm dài 600 ms.
- Trong repo firmware, `src/net/device_session.cpp` đã đọc các trường và gọi `onHazard`. Ở `src/audio/audio_service.cpp`, hàm `hHazard` giới hạn mức 1–3 rồi gọi `queueHazardCues(level, dir, pqUrgent)`. Hàm chọn clip nằm trong **`src/audio/hazard_cues.h`**. Khi chuyển sang bản firmware khác, mang theo cả tệp này và dòng `#include "hazard_cues.h"`. Trên máy chủ, xem `lanes/nav_live.py` và `live/protocol.py`.
- **Kiểm tra tại bàn** bằng hai khung mẫu liên tiếp. Kỳ vọng lần đầu nghe bíp và “Bên trái.”, lần sau vẫn nghe bíp, “Phía trước.” rồi “Dừng lại.”. Thử thêm mức 3 với `dir` trống, nhãn lạ và lúc đang đọc câu trả lời. Xác nhận vẫn có câu dừng, luồng ảnh vẫn chạy và chỉ dừng khi nhận `end` hoặc kết thúc phiên.

### Đoạn C++ cho bản firmware riêng

Nếu bản của bạn chưa có `hazard_cues.h`, tạo tệp đó cùng thư mục với `audio_service.cpp` và chép phần sau. Nếu đã có hàm `queueHazardCues`, chỉ đối chiếu nội dung để tránh định nghĩa trùng.

```cpp
#pragma once
#include <string.h>

inline void queueHazardCues(int level, const char *dir, void (*enqueue)(const char *)) {
  enqueue("hazard_1");
  if (level < 2) return;
  if (dir) {
    if (!strcmp(dir, "left"))        enqueue("dir_left");
    else if (!strcmp(dir, "center")) enqueue("dir_center");
    else if (!strcmp(dir, "right"))  enqueue("dir_right");
  }
  if (level >= 3) enqueue("stop_now");
}
```

Trong `audio_service.cpp`, thêm `#include "hazard_cues.h"` cạnh các include khác. Thay hàm `hHazard` hiện có bằng đoạn dưới. Giữ đăng ký callback và hàng đợi `pqUrgent` sẵn có.

```cpp
static void hHazard(int level, const char *dir, const char *kind) {
  // Server da chong lam phien — kinh phat MOI khung nhan duoc.
  if (level < 1) level = 1;
  if (level > 3) level = 3;
  Serial.printf("<< HAZARD muc %d, %s, %s\n", level, dir, kind);
  queueHazardCues(level, dir, pqUrgent);
}
```

Mã nguồn cục bộ đã biên dịch cho ESP32-S3 và kiểm tra thứ tự clip. Chưa nạp kính hoặc đo loa thật. Khi thu giọng hoặc hàng đợi đầy, câu cảnh báo có thể chậm hoặc thiếu clip. Chạy thử bộ chọn âm từ thư mục gốc repo firmware bằng các lệnh sau.

```bash
out=$(mktemp -d)
g++ -std=c++11 -Itest/host test/hazard_cues_check.cpp src/audio/adpcm_codec.cpp -o "$out/hazard_cues_check"
"$out/hazard_cues_check"
```

## Cập nhật 15/12/2026

- **Tìm đồ với Gemma UIT ở máy chủ** dùng đúng luồng ảnh hiện tại. Kính tiếp tục gửi từng JPEG mới trong gói `0x04` theo nhịp `cam`, dừng khi có `end`. Máy chủ chọn một khung cho mỗi yêu cầu Gemma, bám vật qua nhiều khung và có thể kiểm tra lại vùng nhỏ ở khung sau. Không ghép ba ảnh ở kính. Không cần sửa endpoint hoặc lưu khóa UIT trên kính.
- Hướng đầu có thể có tên vật, ví dụ “Cốc ở bên phải.” Khi mất ảnh, lời nhắc chờ và lỗi kết nối đi qua audio như cũ. Không suy ra trạng thái phiên từ nội dung câu nói.

- **Giữ nguyên `WS /v2/session`, token và loại khung.** Khóa Goong nằm trên máy chủ. Không thêm khóa hoặc endpoint Goong trên kính.
- Lời xác nhận điểm đến đi qua audio `0x02`. Báo `played` khi đã phát xong. Người dùng xác nhận, đổi địa chỉ hoặc hủy bằng một lượt nói mới trên cùng phiên. Không suy ra đồng ý từ `played`. Không tự bật camera vì vừa nghe tên địa điểm. Chờ lệnh `cam`.
- Đọc `mode`, `size`, `fps` và `quality` từ từng lệnh `cam`. Cảnh báo trên kính mặc định QVGA 15 fps q15; tìm đồ và đọc chữ đã đổi ở mục 17/12 (thử lại tiền vẫn VGA 5 fps q12). Tăng cỡ ảnh tự động trên trình duyệt không làm thay đổi lệnh gửi kính.
- **Nếu dùng Android mới để cấp Wi-Fi ngoại tuyến**, tên BLE trong dữ liệu quét phải trùng mã kính đã ghép, ví dụ `glasses-001234`. Quảng bá kèm UUID dịch vụ NUS `6e400001-b5a3-f393-e0a9-e50e24dcca9e`. Nếu dùng mạng cài đặt, `GET http://192.168.4.1/wifi/status` phải trả `device_id` khớp ở cấp gốc, ví dụ `{"device_id":"glasses-001234"}`. Khi mã khớp ứng dụng mới gửi `POST /wifi/config` tới kính với `ssid` và `password`. Phản hồi thành công là `{"ok":true}` sau khi lưu.
- Chưa triển khai bản sửa này, cài APK hay thử firmware thật. Các mốc lịch sử dưới đây phản ánh bản tại ngày ghi nhận.

## 0. Việc firmware nên xem lại (cập nhật 09/12/2026)

Bảy điểm dưới đây là chỗ kính gửi/nhận khác với tài liệu cũ hoặc có hậu quả mới. Chi tiết ở mục được chỉ.

1. **`played` bắt buộc cho MỌI `reply` có audio, kể cả `result-*` và `result-phone-*`** (mục 7, 17.3). Từ 09/12 server dùng nó làm biên nhận khi
   đọc tin nhắn nhiều dòng và báo tin/cuộc gọi đến: chỉ phát tiếp dòng sau khi kính báo `played` của dòng trước. Không gửi thì server chờ
   (độ dài câu + 10 s) rồi bỏ phần còn lại; gửi `"aborted":true` khi phát bị cắt giữa chừng thì server dừng đọc.
2. **Token riêng từng kính là bắt buộc** để nhận báo tin và cuộc gọi đến (mục 2, 17.3). Lệnh SIM dùng phiên đã xác thực.
3. **Ảnh `capture` (mục 6.1):** trả đúng một JPEG có bề rộng **≥ 90 % cỡ xin** bằng khung `0x04`, trong vòng ~12 s. Từ 09/12 server nhận ảnh
   này kể cả khi nó tới sát một khung live (trước đó bị bỏ và kính phải chờ 12 s). Vẫn nên ngừng gửi khung live lúc đang chụp.
4. **Kính phải làm theo `cam` / `end` và phát clip cảnh báo `0x05` (kính cũ: `0x02`) bất cứ lúc nào, kể cả khi không có lượt nói trước đó**
   (mục 17/12, 17.2): khi có tuyến đi bộ, server tự bật
   cảnh báo vật cản (`cam qvga 15 fps`) và tự tắt (`end`) khi dừng chỉ đường.
5. **Gọi và nhắn qua SIM điện thoại** (mục 17.1). Kính dùng lượt thoại thường và nhận kết quả bằng `reply result-*`.
6. **Khung `reply` có thể đến không do bấm nút** (`result-*`, `result-phone-*`): không được coi là trả lời cho lượt gần nhất, không được dừng
   audio đang phát của câu khác (server đã xếp hàng, mục 4.2).
7. **Đường lên vẫn là chỗ nghẽn** (mục 12.1): đo thật 08/12 cho thấy `turn_end` tới server trễ 5–8 s vì ảnh `0x01` lớn gửi trước giữ cả audio.
   Giảm cỡ/chất lượng JPEG của lượt hoặc gửi ảnh sau audio rồi đo lại; server đã chịu được ảnh tới sau audio tối đa 1,5 s.

## 1. Checklist việc kính phải làm (theo thứ tự)

**Bật máy**
1. Nạp token từ NVS (mục 2). Không biên dịch cứng, không in ra log/serial, không đặt trong URL.
2. Khai `cue_version` = giá trị trong `assets/cues/manifest.json` của bộ clip đang nằm trong flash (mục 7).

**Kết nối**
3. Mở `wss://api.visioncare-host.uk/v2/session` (TLS, cổng 443). Server `accept` trước rồi mới kiểm `hello`, nên
   **luôn đọc mã đóng WS**, không dựa vào HTTP status.
4. Gửi `hello` làm khung đầu tiên trong **10 s** (kèm token). Chờ `hello_ok` rồi mới được gửi `turn_start`.
5. Gửi `ping` mỗi **25 s**, kể cả khi rảnh. Server đóng 1001 sau **60 s** không nhận khung ứng dụng.
6. **Giữ socket mở**, không mở lại mỗi lượt.

**Bấm nút -> nhả nút (một lượt)**
7. Bấm: dừng mọi thứ đang phát, gửi `turn_start` (`turn` = id kính tự sinh, `t_press_ms` = `millis()`).
   Server huỷ lượt trước và lệnh điện thoại đang chờ (mục 5).
8. Gửi ngay ảnh lượt `0x01` + JPEG (<= 2 MB), song song với audio. Cỡ/chất lượng theo `hello_ok.turn_size/turn_quality` nếu có;
   được gửi thêm tới `turn_images − 1` ảnh trong lúc giữ nút, cách nhau ≥ 600 ms, trước `turn_end` (mục 17/12 §2).
9. Trong lúc giữ nút, stream audio `0x03` + ADPCM theo từng mảnh (mọi cỡ), không gom đến lúc nhả.
10. Nhả: gửi `turn_end` (`turn` khớp, `t_release_ms`).

**Phát audio theo hàng đợi**
11. Nhận `reply` -> phát mọi `cues` từ flash ngay (clip không qua mạng) -> các khối `0x02` đến sau đó -> `reply_end`.
12. Phát **tuần tự đúng thứ tự nhận**: server đã xếp hàng, kính không cần tự trộn (mục 4.2). Dựng đệm `preroll_s` (0,2 s) trước
    khi phát khối đầu.
13. Báo `played` (`first_byte_ms`, `first_audio_ms`) sau mỗi lượt có audio.

**Cảnh báo vật cản (luôn là âm thanh, không có khung JSON `hazard`)**
14. Khung `0x05` có thể đến bất cứ lúc nào, kể cả giữa hai khối `0x02`. Phát clip khẩn ngay theo mục 17/12 §3: cắt câu đang phát,
    không chờ `reply_end`, không bị bỏ vì chặn reply lượt cũ; đang giữ nút thì phát ngay sau khi nhả.

**Live (OCR / chỉ đường)**
15. Chỉ làm đúng lệnh vừa nhận (`cam`, `capture`, `cue`, `end`); gửi khung `0x04` + JPEG (mục 6).

**Rớt mạng / mở lại**
16. Socket rớt: dừng phát, tắt camera live, bỏ lượt dở, mở lại theo backoff 0,5 -> 1 -> 2 -> 4 -> 8 s (trần 8 s, nhiễu
    +-20%, thành công thì về 0,5 s). Sau khi mở lại gửi `hello` mới. Nhận `4000` thì **không** tự mở lại (mục 9).

## 2. Token

- Server đọc từ `VISIONCARE_DEVICE_CLIENT_TOKEN`; đây là token **kính** cho MỌI endpoint kính (HTTP và WS), kể cả `localhost`
  (qua Cloudflare tunnel mọi request đều tới từ 127.0.0.1).
- Cách gửi: trường `token` trong `hello`, hoặc header `Authorization: Bearer <token>` (cũng nhận `X-Device-Token: <token>`)
  lúc bắt tay. Server chỉ dùng header khi `token` trong `hello` rỗng. So bằng `hmac.compare_digest`.
- Server chưa cấu hình token: HTTP **503**, WS đóng **4401**. Thiếu/sai token: HTTP **401**, WS đóng **4401**.
- Có hai loại token. **Token dùng chung**: `device` do kính tự khai, chỉ đủ cho lượt lệnh/live. **Token riêng từng kính**: ràng buộc
  với `device_id`, bắt buộc để gọi điện/nhắn tin/khẩn cấp (mục 16); cấp bằng `python tools/device_token.py add <device_id>` (in đúng một
  lần, server chỉ giữ sha256), nạp vào NVS của kính đó.

## 3. Khung kính -> server

Khung text là JSON UTF-8; khung binary có **byte đầu là loại**. Mọi khung WS tối đa ~2,1 MB (`--ws-max-size 2100000`; quá thì
server đóng 1009 hoặc trả `error too_large`).

| Khung | Nội dung | Ghi chú |
|---|---|---|
| text `hello` | `{"t":"hello","device":"glasses-123","token":"...","cue_version":2,"fw":"1.0.3","accept":"ima_adpcm"}` | Khung đầu tiên, trong 10 s. `device` cắt ở 64 ký tự (rỗng -> id mặc định của server). `fw`, `accept` chỉ ghi log. Sai/thiếu -> `error bad_frame` + đóng 4400; sai token -> đóng 4401. `hello` gửi lặp sau đó bị bỏ qua. |
| text `turn_start` | `{"t":"turn_start","turn":"<id>","t_press_ms":123456}` | Bấm nút. `turn` là chuỗi do kính sinh. Huỷ lượt đang chạy (mục 5). Vượt `DEVICE_TURNS_PER_MIN` (30/phút) -> `error rate_limited`, lượt bị bỏ, các khung ảnh/audio sau đó bị bỏ lặng lẽ. |
| binary `0x01` + JPEG | ảnh của lượt | Sau `turn_start`. Server tự xoay ảnh lộn ngược/nằm ngang (cả `0x04`), kính không cần xử lý; `CAMERA_ROTATE` để khoá cứng. Trần 2 MB (`DEVICE_MAX_IMAGE_BYTES`) -> `error too_large`. Không có lượt đang chạy thì bị bỏ lặng lẽ. |
| binary `0x03` + ADPCM | audio lượt | IMA ADPCM 4-bit, mono, 16 kHz, khối 256 byte, không header RIFF (mục 10). Trần 30 s (`DEVICE_MAX_AUDIO_S`): vượt thì một `error too_large` rồi bỏ phần còn lại. |
| text `turn_end` | `{"t":"turn_end","turn":"<id>","t_release_ms":125000}` | Nhả nút. `turn` không khớp lượt đang chạy thì bị bỏ qua. |
| binary `0x04` + JPEG | khung live | Chỉ có nghĩa khi live đang bật; ngoài live bị bỏ. Trần 700 KB từ 17/12 (`LIVE_MAX_FRAME_BYTES`), lọc khung quá sát ở 60 fps (`LIVE_MAX_FPS`), khung dư bị bỏ. |
| text `cancel` | `{"t":"cancel"}` | Huỷ lượt, live OCR và lệnh điện thoại đang chờ. Live **nav** vẫn chạy. |
| text `played` | `{"t":"played","turn":"<id>","first_byte_ms":412,"first_audio_ms":455}` | Mốc phát (mục 7). |
| text `ping` | `{"t":"ping"}` | Server trả `pong`. |

Text sai JSON/thiếu `t`/loại lạ, binary rỗng/loại lạ -> `{"t":"error","code":"bad_frame"}`, kết nối **vẫn mở**.

## 4. Khung server -> kính

| Khung | Nội dung | Ghi chú |
|---|---|---|
| text `hello_ok` | `{"t":"hello_ok","session":"a1b2c3d4e5f6","cue_version":2,"ping_s":25}` | `cue_version` là bản cue của server. |
| text `reply` | `{"t":"reply","turn":"<id>","cues":["received"],"live":null,"audio":{...},"stt":"mấy giờ rồi","intent":"chat"}` | `stt`, `intent` chỉ để gỡ lỗi (mục 7.2). Gửi **ngay** khi có kết quả, trước audio. `live` là `"ocr"`, `"nav"` hoặc `null`. `audio` là `null` khi chỉ có cue, nếu không `{"format":"ima_adpcm;rate=16000;channels=1;block=256","sample_rate":16000,"preroll_s":0.2}`. |
| binary `0x02` + ADPCM | khối audio | Bội số của 256 byte. |
| binary `0x05` + ADPCM | clip cảnh báo khẩn | Một clip hoàn chỉnh, chỉ khi kính khai `urgent_audio:true`. |
| text `reply_end` | `{"t":"reply_end","turn":"<id>","text":"Bây giờ là 2 giờ chiều."}` | Hết audio của `reply` đó. `text` = câu server đã đọc, chỉ để gỡ lỗi (mục 7.2). |
| text `cam` / `capture` / `cue` / `end` | khung live | Mục 6. Không còn khung text `hazard` (cảnh báo là `0x05`/`0x02`). |
| text `pong` | `{"t":"pong"}` | |
| text `error` | `{"t":"error","code":"rate_limited"\|"too_large"\|"bad_frame"}` | Kết nối giữ nguyên. |

**Mọi khung text server gửi cho kính (không bật `debug`) ngắn hơn 1536 byte** ở đường lượt lệnh; trường lạ thì kính bỏ qua.

**Lượt không nghe ra tiếng nói**: `reply` có `cues:["no_speech"]`, `audio:null`, `stt:""`, rồi `reply_end`; không có khối `0x02` nào. Kính
phải phát clip `no_speech` từ flash. Xem mục 5 về cách bấm nhanh để dừng.

Kính có `cue_version` thấp hơn server: `reply.cues` là `[]` và cue được **đọc thành tiếng** trong audio (kính cũ vẫn nghe đủ).

### 4.1 Khung `result-*` do server chủ động đẩy

Lệnh làn D có cửa sổ huỷ (nhắn SMS, phát nhạc, khẩn cấp) được đọc lại trước khi gửi (mục 5).
Khi đã khớp rõ tên trong danh bạ SIM đồng bộ, lệnh gọi gửi ngay và đọc kết quả trong lượt hiện tại.
Trong lúc SIM đổ chuông, kính nghe hướng dẫn “Nói nghe máy để nghe.” Lệnh nghe hoặc từ chối gửi ngay
và đọc theo kết quả điện thoại. Khi
điện thoại báo kết quả (thành công, `MULTIPLE_CONTACTS_FOUND`, `CONTACT_NOT_FOUND`, lỗi quyền...) server đẩy **một lượt trả lời
kính không yêu cầu** xuống đúng socket, cùng dạng với lượt thường:

```
{"t":"reply","turn":"result-<request_id>","cues":[],"live":null,"audio":{...}}
0x02 ...
{"t":"reply_end","turn":"result-<request_id>"}
```

Kết quả nhiều câu thì các câu sau mang `turn` = `result-<request_id>.1`, `.2`... Kính xử lý như mọi `reply` (phát, có thể báo
`played`) và **không** coi đó là trả lời cho lượt bấm gần nhất. Thông báo trạng thái dẫn đường đi qua
`result-*` như mọi lệnh khác (dẫn đường không còn là live). Kính chỉ dùng HTTP (`/v2/turn`, `/process`) không có phiên WS nên **không nhận được** khung này
và không nghe kết quả lệnh.

### 4.2 Hàng đợi audio theo phiên

Server giữ **MỘT kênh audio `0x02` có thứ tự** cho mỗi phiên. Mỗi câu (`reply`...`reply_end` của lượt, câu `result-*`, câu nói của
chỉ đường live, câu đọc chữ của OCR live, cue đọc thay clip cho kính cũ) được gửi **trọn câu** rồi mới tới câu sau, FIFO. Hai câu
không bao giờ xen khối `0x02` vào nhau, nên kính chỉ phát tuần tự theo thứ tự nhận.

- Câu của live (nav/OCR/cue đọc thay clip) **không có** `reply`/`reply_end` bao quanh: chỉ là khối `0x02` liên tục, hết câu thì
  ngừng đến. Phát hết đệm rồi đợi khối kế.
- Chỉ **khung JSON** không xếp hàng. Hazard mức >= 2 tới ngay và **ngắt** câu nói của chỉ đường đang gửi (khối `0x02` ngừng giữa
  chừng, câu được đọc lại đầy đủ khi yên ~1,5 s). Kính nên cho phép phát cụt, không coi là lỗi.
- `turn_start`, `cancel`, đóng socket hoặc phiên thay thế **bỏ** câu `result-*` đang phát dở và các câu chưa đọc.

## 5. Đọc lại lệnh, bấm huỷ, xác nhận "...phải không?"

Với lệnh có tác dụng phụ (gọi điện, khẩn cấp, gửi chỉ đường về điện thoại):

1. **Đọc lại**: server trả `reply` + audio đọc lại ("Đang gọi cho mẹ.", khẩn cấp: "Đang gọi khẩn cấp cho Mẹ. Bấm nút để huỷ.").
   Kính phát ngay như mọi audio.
2. **Cửa sổ huỷ**: đồng hồ đếm từ lúc **khối `0x02` đầu tiên của câu đọc lại rời server** (không phải lúc route xong), dài bằng thời
   gian đọc câu + đệm đầu phát + 0,15 s biên + 0,4 s TTS. Thực đo E2E: nhả nút -> lệnh tới điện thoại 2,4–3,7 s, phần lớn là thời
   gian đọc lại. Audio đọc lại chưa tới kính thì lệnh **không bao giờ chạy** (fail closed).
3. **Huỷ**: trong cửa sổ đó, bấm nút (`turn_start`), gửi `cancel`, hoặc đóng socket đều huỷ lệnh; lệnh không được gửi tới điện thoại.
   Kính không phải làm gì thêm ngoài việc gửi đúng khung. Rớt mạng giữa chừng cũng huỷ.
4. **Nghi ngờ thì hỏi lại**: khi server chưa đủ chắc, nó trả "Gọi cho mẹ phải không?" và chưa chạy gì. Với kính đây là một `reply` bình
   thường; người dùng trả lời bằng **lượt kế tiếp** ("đúng", "có", "không", "thôi"...).
   Máy chủ giữ câu hỏi xác nhận hoặc hỏi thêm thông tin tối đa 90 giây. Kính gửi nguyên lời người dùng.
   "Điểm hai" dùng để chọn giữa hai địa điểm. Nếu chỉ có một điểm, cần lời xác nhận rõ như "Đúng rồi".
5. **Bấm nút không nói** khi đang phát nhạc, chỉ đường hoặc cảnh báo vật cản: chỉ dừng nếu
   `t_release_ms - t_press_ms < BUTTON_STOP_MAX_MS` (mặc định 800 ms). Thiếu mốc thì dùng độ dài audio đã nhận.
   Giữ nút lâu hơn mà không nghe ra lời thì trả `no_speech` và giữ hoạt động đang chạy.
   Bấm rồi nói thì lượt được phân loại bình thường.
6. **Bấm nút 3 lần ngắn = gọi người thân khẩn cấp** (17/12). Firmware không phải đếm: cứ gửi mỗi lần bấm thành một lượt
   `turn_start`/`turn_end` như thường, **bắt buộc có `t_press_ms` và `t_release_ms`** (`millis()`), kể cả lần bấm rất ngắn.
   Server kích hoạt khi 3 lần giữ ≤ 500 ms nằm trọn trong 2,5 s, trả `reply` `intent:"emergency_call"` với câu
   "Đang gọi khẩn cấp cho Mẹ. Bấm nút để huỷ." (không biết tên: "Đang gọi người thân khẩn cấp. …").
   - Bấm dồn dập tiếp (cách lần trước ≤ 1,5 s) khi chưa nghe tới "Bấm nút để huỷ": vẫn gọi, câu trên được đọc lại dưới mã lượt mới.
   - Bấm khi đã nghe câu đó, hoặc một lần bấm rời: huỷ, kính nghe "Đã huỷ gọi khẩn cấp.".
   - Cửa sổ huỷ của lệnh khẩn cấp (nút lẫn giọng nói) dài hơn mục 2 là 2 s. Tắt ở server: `BUTTON_SOS=0`.

## 6. Live cho đọc chữ, tìm đồ và cảnh báo vật cản (nav)

Live chạy **trên chính socket này**. Lệnh `cam` có thể đến sau `reply_end` hoặc khi đã có tuyến và kính đang rảnh. Kính làm theo lệnh vừa nhận.

| Khung | Ý nghĩa |
|---|---|
| `{"t":"cam","size":"qxga","fps":3,"quality":10,"mode":"ocr"}` | đặt camera để đọc chữ, gửi JPEG `0x04` đến khi nhận `end`. Kính cũ nhận `uxga`. |
| `{"t":"capture","size":"uxga"}` | lệnh tương thích với server cũ, chụp một JPEG và gửi bằng `0x04` |
| `{"t":"cue","id":"hold_still"}` | phát clip "Giữ yên." một lần trước khi gửi loạt ảnh OCR |
| Binary `0x05` + ADPCM (kính cũ dùng `0x02`) | Phát một clip cảnh báo theo mục 17/12. |
| `{"t":"end"}` | kết thúc live: dừng gửi `0x04`, tắt camera live |

Clip cảnh báo nói tên vật do bộ dò `obstacle` trả về; các loại có thể gặp: `stop_sign`, `person`, `bicycle`, `bus`, `truck`, `car`, `motorbike`, `reflective_cone`, `ashcan`, `warning_column`, `spherical_roadblock`, `pole`, `dog`, `tricycle`, `fire_hydrant`, `chair`, `bench`, `plant`, `traffic_light`, `parking_meter`. Danh sách phụ thuộc mô hình trên máy chủ.

### 6.1 Đọc chữ một lần

- Ảnh lượt `0x01` rộng từ 1400 px, có chữ và đạt độ nét thì server đọc ngay trong lượt.
- Khi cần ảnh mới, server phát `hold_still` một lần rồi gửi `cam` theo mục 17/12.
  Kính có cue cũ nhận lời "Giữ yên." qua ADPCM. Gửi từng JPEG mới bằng `0x04`, tối đa 700 KB mỗi khung.
- Server chấm độ nét trong vùng chữ trên các khung rộng từ 90% cỡ xin. Dừng sớm khi gặp khung có chữ đủ nét,
  hoặc chọn ảnh có điểm cao nhất trong tối đa 8 khung hay 2,5 giây kể từ khung đúng cỡ đầu tiên.
  Nếu sau 8 giây vẫn chưa có khung đủ cỡ, server dùng ảnh dự phòng có được hoặc báo thiếu ảnh.
- Khi nhận `end`, kính tắt camera live và tiếp tục phát các khối ADPCM `0x02` đến sau đó.
  Server đọc ảnh đã chọn hoặc báo thiếu ảnh, mờ, không thấy chữ hay lỗi đọc. Muốn đọc tiếp thì nói lệnh đọc chữ mới.

**Nav sống qua lượt mới.** `turn_start`/`cancel` KHÔNG dừng nav live: người dùng hỏi gì giữa đường vẫn được cảnh báo vật cản. Nav
chỉ kết thúc khi `end` (người dùng nói/bấm dừng chỉ đường, `alert_off`), socket đóng, hoặc phiên thay thế.
**OCR live thì bị lượt mới huỷ** (dừng gửi `0x04` khi bấm nút hoặc khi nhận `end`). OCR mở giữa lúc đang chỉ đường **tạm thay** nav
(kính chỉ có một phiên live); OCR xong server tự dựng lại nav (kính nhận lại `cam` của nav).

`cam.mode` nhận `nav` hoặc `ocr`. Firmware hỗ trợ trường này dùng `mode` để chọn vòng đời live và
chính sách nút bấm, còn `size` chỉ dùng để đặt cỡ cảm biến. Khi server cũ thiếu `mode`, firmware
giữ suy luận cũ từ trạng thái reply và kích thước. VH mặc định giữ `qvga`/15 fps/q15 cho nav để tương thích
firmware hiện tại. Sau khi nạp firmware hiểu `mode`, có thể chọn `HAZARD_CAM_SIZE=vga` (q12),
`HAZARD_CAM_FPS` theo cấu hình.

Tìm đồ trên `WS /v2/session` mở `cam` UXGA/4 fps/q12 với `mode:"ocr"` (từ 17/12; server có thể hạ XGA khi fps nhận < 2). Kính nhận ADPCM `0x02` để nghe hướng
và nhận `end` khi đã tới gần, hết giờ hoặc dừng phiên. Tìm đồ qua `/process` hoặc `/v2/turn` chỉ định vị trên ảnh
của lượt và trả một câu, không trả `X-Live` cho lệnh này.

Chuỗi mẫu:

```
-- chat --
kính   {"t":"turn_start","turn":"t42","t_press_ms":10000} ; 0x01 <JPEG> ; 0x03 <ADPCM>... ; {"t":"turn_end","turn":"t42","t_release_ms":12300}
server {"t":"reply","turn":"t42","cues":["received"],"live":null,"audio":{...}} ; 0x02... ; {"t":"reply_end","turn":"t42"}
kính   {"t":"played","turn":"t42","first_byte_ms":13050,"first_audio_ms":13120}

-- gọi điện --
server reply(t45, đọc lại "Đang gọi cho Nam.") ; 0x02... ; reply_end   ... cửa sổ huỷ ... lệnh tới điện thoại
server {"t":"reply","turn":"result-9f1c...",...} ; 0x02... ; {"t":"reply_end","turn":"result-9f1c..."}   (server chủ động)

-- OCR live --
server reply(live:"ocr", cues:[]) ; reply_end ; cue(hold_still) ; {"t":"cam","size":"qxga","fps":3,"quality":10,"mode":"ocr"}
kính   0x04 <JPEG> ... 0x04 <JPEG>
server {"t":"end"} ; 0x02... (đọc ảnh nét nhất hoặc báo lý do chưa đọc được)

-- đọc tiền: y như chat, không live (17/12 bỏ lượt đọc lại) --
kính   {"t":"turn_start",...} ; 0x01 <JPEG> ; 0x03 <ADPCM>... ; {"t":"turn_end",...}
server {"t":"reply","turn":"t50","cues":[],"live":null,"audio":{...}} ; 0x02... ("40 nghìn đồng. Hai tờ 10 nghìn, một tờ 20 nghìn.") ; {"t":"reply_end","turn":"t50"}

-- nav --
server reply(live:"nav", cues:[], audio) ; 0x02... ("Đã bật cảnh báo vật cản.") ; reply_end ; {"t":"cam","size":"qvga","fps":15,"quality":15,"mode":"nav"}
kính   0x04 <JPEG>...   server 0x05 <clip ADPCM> (kính chưa khai urgent_audio nhận 0x02)
kính   (bấm nút hỏi giờ: turn_start mới, nav vẫn chạy, hazard vẫn tới)   server {"t":"end"} khi người dùng dừng
```

## 7. Cue clips và `played`

- Clip nằm ở `assets/cues/`: một file `<id>.wav` mỗi mã cue (WAV IMA ADPCM 16 kHz mono, khối 256 byte) cùng `manifest.json`
  `{"cue_version": N, "clips": {id: {"file","bytes","seconds","text","sha256"}}}`. Hiện `cue_version` = **2**, 31 clip:
  `received`, `shutter`, `hazard_1..3`, `system_busy`, `no_speech`, `no_image`; `ask_destination`, `ask_contact_name`,
  `ask_song`, `phone_pending`, `emergency_started`; `ocr_start`, `look_left/right/up/down`, `look_around`,
  `move_closer`, `move_away`, `hold_still`, `ocr_no_text`, `ocr_nothing_to_reread`; `dir_left/center/right`, `stop_now`,
  `nav_alert_on`, `nav_alert_off`. `received` là tiếng "tíc" khi nhả nút. Từ 17/12 các clip `hazard_*`, `dir_*`, `stop_now`
  (trước đây kính tự ghép khi nhận JSON `hazard`), `look_*`, `move_*` không còn được dùng; để nguyên trong flash cũng được.
- Nạp flash theo manifest, kiểm `sha256`, khai `hello.cue_version` = giá trị trong manifest. Đổi chữ cue thì tăng `CUE_VERSION` và
  sinh lại bằng `python tools/make_cue_clips.py --out assets/cues` (test `test_cue_manifest_complete` đỏ nếu quên).
- `played` ghi đủ 4 mốc theo `millis()` của kính: `t_press_ms` (trong `turn_start`), `t_release_ms` (trong `turn_end`), `first_byte_ms`
  (byte audio đầu tới kính), `first_audio_ms` (tiếng đầu ra loa). Server ghi mỗi lượt một dòng vào `<STORAGE_DIR>/metrics/turns.jsonl` và
  thêm một dòng bổ sung khi `played` tới (ghép theo `turn`). Kính cứ gửi đủ mốc, kể cả với `result-*`.

### 7.1 Thống kê sử dụng dùng `played` và `hello` (không đổi hợp đồng)

- Server chốt "một lượt dùng" khi kính báo `played` cho lượt đó (cộng điện thoại báo kết quả với lệnh làn D). Không có `played` thì lượt
  chốt `unconfirmed` sau độ dài audio + 10 s. `played` lặp lại cho cùng lượt bị bỏ qua. Firmware mới có thể thêm `"aborted":true` khi
  phát bị cắt giữa chừng (`pqFlush`) — server tính lượt đó là `completed_early`; firmware cũ không gửi thì thôi.
- `hello` có thể kèm (không bắt buộc) `uptime_ms`, `reset_reason`, `wifi_drops`, `last_wifi_reason`, `rssi` (số nguyên; `rssi` từ -127 tới 0)
  và `fw`. Server chỉ dùng làm số chẩn đoán của phiên kết nối; giá trị sai kiểu/ngoài khoảng bị bỏ, không làm hỏng `hello`.
- Server không ghi câu nói, ảnh, chữ đọc được, số tiền, tên/số điện thoại người thân vào thống kê; mã kính chỉ được AB lưu dưới dạng băm.

### 7.2 Gỡ lỗi: kính in được server nghe gì, nói gì

| Trường | Khung | Nội dung | Trần |
|---|---|---|---|
| `stt` | `reply` | chữ server nghe được từ `0x03` của lượt (`""` = không nghe ra, hoặc `result-*`) | 240 byte UTF-8 |
| `intent` | `reply` | ý định server hiểu (`chat`, `ocr`, `money`, `contact_call`, ... ; `""` khi `no_speech`) | |
| `text` | `reply_end` | các câu server đã đọc trong `reply` đó (`""` khi chỉ có cue) | 600 byte UTF-8 |

Một dòng (không có xuống dòng), dài quá thì cắt và thêm `…`. `text` nằm ở `reply_end` vì `reply` đi trước khi câu trả lời được sinh xong.
Lượt bị cắt (lượt mới, rớt mạng) thì không có `reply_end`. Chữ do live đọc (OCR) không có `reply_end`: muốn xem thì khai `hello.debug`
(mục 15.2, khung `say`). Firmware: đọc bằng `jStr(j,"stt",...)`, `jStr(j,"intent",...)`, `jStr(j,"text",...)` với bộ đệm `static` >= 241,
24 và 601 byte rồi in qua Serial. Không dùng ba trường này để điều khiển hành vi.

Server ghi vào `storage/server.log`, mỗi lượt WS hai dòng cùng id lượt (`grep '<turn>' storage/server.log`):

```
v2 turn t7 | nghe='mấy giờ rồi' -> chat/A (model) | mức=(-27.4, -6.1) dBFS (rms, đỉnh) | audio=1.80s upload=1.95s ...
v2 mốc t7 | turn_start 14:02:11.120 | ảnh +310ms (41230 B) | audio +330ms..+1900ms (14592 B) | turn_end +1950ms | reply +1990ms
  | tiếng đầu +2600ms | reply_end +3900ms | giữ nút 1800ms, đường lên trễ thêm 150ms | nghe='mấy giờ rồi' | cues=-
```

(`v2 mốc` là một dòng; ở đây ngắt cho dễ đọc.) Mốc `+ms` tính từ lúc server nhận `turn_start`; `reply`/`tiếng đầu` là lúc server **gửi**.
`đường lên trễ thêm` = (nhận `turn_end` − nhận `turn_start`) − (`t_release_ms` − `t_press_ms`): lớn thì ảnh/audio bị dồn ở WiFi, tunnel hoặc
hàng gửi của kính, không phải server xử lý. `mức` rất thấp (rms dưới khoảng -50 dBFS) kèm `no_speech` thì kiểm mic. Các mốc cũng nằm trong
`storage/metrics/turns.jsonl` (`server_ms`, `audio_rms_dbfs`, `audio_peak_dbfs`).

## 8. Đường HTTP còn giữ

Đều đòi token (`Authorization: Bearer`) và chịu cùng trần/rate limit như mục 11.

| Endpoint | Việc | Lỗi |
|---|---|---|
| `POST /process` | **đường cũ**: multipart `audio` (+ `image` tuỳ chọn), trả audio stream, luôn 200 (lỗi cũng thành câu nói). Chạy chung pipeline v2 (`single_shot`: OCR đọc thẳng ảnh, dẫn đường cần phiên WS có token riêng). Hợp đồng chi tiết: `docs/guides/SERVER_GUIDE.md` | 401, 413 (trước khi parse), 429, 503 |
| `POST /v2/image` | ảnh lượt (header `X-Turn-Id`, `X-Device-Id`), 204 | 401, 413, 429, 503 |
| `POST /v2/turn` | audio ADPCM chunked, trả audio; header `X-Cue`, `X-Live`, `X-Live-Token`; kính khai `X-Cue-Version` | 401, 429, 503 |
| `WS /v2/live` | live theo token một lần (`X-Live-Token`) cho kính dùng HTTP | sai/thiếu token kính hoặc token phiên: **bắt tay thành công rồi đóng WS 4401** |
| `GET /health` | kiểm sống, **không cần token** | |

Các đường HTTP là dự phòng; không có kênh đẩy `result-*`, không có `played`.

## 9. Mã đóng WebSocket

| Mã | Ý nghĩa | Kính làm gì |
|---|---|---|
| `4000` | phiên mới của cùng kính đã thay phiên này | không tự mở lại |
| `4400` | khung đầu không phải `hello` hợp lệ, hoặc quá 10 s chưa có `hello` | sửa firmware |
| `4401` | token sai/thiếu/server chưa cấu hình | không lặp lại; báo lỗi cấu hình |
| `1001` | server đóng vì 60 s không nhận khung ứng dụng | mở lại theo backoff |
| `1009` | khung quá lớn | sửa firmware |
| khác / rớt mạng | | mở lại theo backoff |

Mỗi kính chỉ một socket: phiên mới thay phiên cũ (đóng 4000 và huỷ sạch việc dở của phiên cũ).

## 10. Định dạng audio

Cả hai chiều (`0x03`, `0x02`, `0x05` từ máy chủ): IMA ADPCM 4-bit, mono, **16 000 Hz**, **khối 256 byte** (505 mẫu/khối, ~8 110 byte/s), **không header
RIFF/WAV**. Mỗi khối tự đủ (4 byte đầu giữ mẫu và chỉ số bước) nên giải mã từng khối được. Mảnh kính gửi cỡ tuỳ ý; mảnh server gửi
luôn là bội số 256 byte. Trên WS luôn là ADPCM; MP3/PCM chỉ có ở đường HTTP cũ theo `RESPONSE_FORMAT`.

## 11. Các trần

| Hạng mục | Giá trị | Biến | Khi vượt |
|---|---|---|---|
| Ảnh lượt (`0x01`, `/v2/image`) | 2 MB | `DEVICE_MAX_IMAGE_BYTES` | WS `error too_large`; HTTP 413 |
| Audio một lượt | 30 s | `DEVICE_MAX_AUDIO_S` | WS một `error too_large`, bỏ phần còn lại |
| Khung live (`0x04`) | 700 KB (từ 17/12), 60 fps để chống dội. Nhịp gửi theo `cam.fps` | `LIVE_MAX_FRAME_BYTES`, `LIVE_MAX_FPS` | bỏ khung |
| Lượt/phút | 30 | `DEVICE_TURNS_PER_MIN` | WS `error rate_limited`; HTTP 429 |
| Ảnh/phút (HTTP) | 40 | `DEVICE_IMAGES_PER_MIN` | 429 |
| Body `POST /process` | ảnh + audio + 64 KB | `DEVICE_MAX_PROCESS_BYTES` | 413 |

Rate limit khoá theo `device`. Nhận `rate_limited` thì báo người dùng bằng cue cục bộ, chờ vài giây, không thử lại dồn dập.

## 12. Độ trễ: dùng WS, không dùng POST qua Cloudflare

Đo trên `5963ad5` (bench trên chính máy server -> điểm Hồng Kông -> tunnel -> server, 4 lượt/luồng, **không gồm WiFi kính**).
Trung vị nhả nút -> tiếng đầu (ms):

| lượt | local POST | local WS | CF POST | CF WS |
|---|--:|--:|--:|--:|
| chat | 776 | 688 | 848 | 775 |
| space | 656 | 593 | 736 | 657 |
| ocr | 726 | 655 | 872 | 773 |
| money | 609 | 539 | 805 | 680 |
| contact | 537 | 444 | 708 | 619 |

Qua Cloudflare, WS nhanh hơn POST **70–125 ms** (bỏ TLS và kết nối mới mỗi lượt). Header trả về: CF POST ~385–510 ms so với CF WS
~285–335 ms. Ảnh qua POST CF mất 400–590 ms; trên WS không có lượt POST ảnh riêng. Cloudflare còn thêm 80–175 ms (chặng edge ->
cloudflared -> origin) mà firmware không giảm được. Hệ quả cho firmware:

1. **Dùng `WS /v2/session`**; POST chỉ là dự phòng.
2. **Giữ socket mở** (TLS bắt tay ~70–130 ms mỗi kết nối bị bỏ khỏi đường nóng), ping mỗi 25 s.
3. **Gửi ảnh qua socket** (`0x01`), không `POST /v2/image` riêng. Gửi ảnh ngay sau `turn_start`; ảnh tới sau audio thì lượt phải chờ
   tối đa `IMAGE_WAIT_S` = 1,5 s trước khi trả lời làn cần ảnh.
4. Stream `0x03` trong lúc nói, đừng gom đến lúc nhả nút: server đoán ý và khởi động sớm trên phần đã tới.

### 12.1 Đường lên là nút cổ chai cần canh

Đo trên kính thật 08/12/2026 (WiFi + tunnel), giữ nút ~3,15 s: server nhận `turn_end` sau `turn_start` 11,66 s (lượt `t110c-1`) và
7,99 s (`t110c-2`), tức đường lên trễ thêm 8,5 s và 4,8 s; server quyết định xong trong dưới 20 ms sau `turn_end`.

- Một khung WS đang gửi thì khung sau phải chờ: ảnh `0x01` lớn gửi trước sẽ giữ cả audio và `turn_end`. Đối chiếu dòng `Day xong anh
  ... KB trong ... ms` trên Serial với mốc `ảnh +...ms` của server.
- Giảm được thì giảm: cỡ/chất lượng JPEG của `0x01` (server thu về cạnh dài 896 px cho model; đọc tiền và đọc một ảnh cần nét hơn, đo lại
  sau khi giảm).
- Muốn đổi thứ tự gửi (audio trước, ảnh sau) thì đo trước: sau `turn_end` server chỉ chờ ảnh tối đa 1,5 s (`IMAGE_WAIT_S`).

## 13. Máy trạng thái gợi ý

```
OFFLINE --connect--> CONNECTING --hello_ok--> IDLE
IDLE --nhấn nút--> LISTENING (turn_start, 0x01 + 0x03)
LISTENING --nhả nút--> WAITING (turn_end)
WAITING --reply--> PLAYING (cue từ flash, rồi 0x02 sau preroll)
PLAYING --reply_end--> IDLE | LIVE_OCR | LIVE_NAV (theo reply.live)
LIVE_OCR --end/nhấn nút--> IDLE (hoặc LISTENING)
LIVE_NAV --nhấn nút--> LISTENING (nav vẫn chạy nền) ; LIVE_NAV --end--> IDLE
mọi trạng thái --socket rớt--> OFFLINE (dừng phát/camera, backoff mở lại)
```

Nhấn nút ở bất kỳ trạng thái nào: dừng phát, gửi `turn_start` mới. Rớt socket giữa lượt: bỏ lượt đó, mở lại và để người dùng nói lại.

## 14. Đã kiểm bằng E2E thật

`tools/e2e_full.py` (kính giả qua `WS /v2/session` -> VH -> app server -> phone_sim), `5963ad5`, 1 lượt mỗi kịch bản, tất cả PASS:
`call_mom`, `call_nam` (điện thoại báo `MULTIPLE_CONTACTS_FOUND`, người dùng nghe được), `music`
(có lời = đổi âm lượng, bấm không lời = dừng), `nav` (dẫn đường: lệnh `navigation_start` + `maps_url`, không live; bấm nút = `navigation_stop`), `alert` (hazard, chat giữa chừng không tắt cảnh báo), `emergency`,
`call_cancel` (điện thoại không nhận lệnh nào). Nhả nút -> tiếng đầu 502–560 ms; lệnh -> kết quả được đọc 483–992 ms. Bảng đầy đủ: `docs/guides/E2E_FULL_FLOW.md`.

## 15. Debug và phiên chỉ xem (chỉ demo)

Dành cho trang demo của giám khảo, **kính thật không dùng và không cần xử lý**.

### 15.1. `WS /v2/observe`: trang giám sát chỉ xem

Trang `index.html` KHÔNG đóng vai kính (không camera, micro, không gửi lượt). Nó nối `WS /v2/observe` để nhìn kính gửi gì và server xử lý ra sao.
Phiên xem **không thay phiên của kính** (khác `/v2/session`, không `4000`), không gửi được gì vào lượt/live của kính, và kính không biết có người xem.
Khung đầu tiên: `{"t":"hello","token":"...","device"?:"..."}` trong 10 s (hoặc token qua header như mục 2; sai/thiếu token đóng `4401`, khung đầu không phải
hello đóng `4400`). Token riêng chỉ xem được đúng kính của nó (khai `device` khác thì `4401`); token chung khai `device` thì xem kính đó, không khai thì xem mọi kính.
`ping` mỗi 25 s như kính.

| Hướng | Khung | Ghi chú |
|---|---|---|
| server → trang | `{"t":"hello_ok","role":"observer","watch":"<kính hoặc *>","ping_s":25,"glasses":bool}` | `glasses` = có kính đang nối |
| server → trang | `{"t":"glasses","online":bool,"device","session"}` | kính nối/ngắt; người xem vào giữa chừng nhận ngay một khung `online:true` + `mode` |
| từ kính | `{"t":"turn_start","turn"}`, `{"t":"turn_end","turn"}`, binary `0x01` + JPEG | đúng ảnh kính gửi lúc bấm nút (không có audio `0x03` của kính) |
| từ server tới kính | `reply`, `reply_end`, `cam`, `capture`, `cue`, `end`; binary `0x02` hoặc `0x05` + ADPCM (không còn text `hazard`) | bản sao nguyên văn (không có `pong`/`error`) |
| debug | `trace`, `say`, `mode` | như 15.2, nhưng kính **không phải khai `debug`**; `trace` đi trước `reply` |
| debug + JPEG | binary `0x04` + JPEG **ngay trước** JSON `det`/`ocr` của chính nó | JPEG là khung server vừa xử lý, nên box khớp hình dù server bỏ khung khi bận |

Hàng đợi mỗi người xem có chặn (400 gói): người xem chậm thì bỏ gói cũ nhất, `det`/`ocr` chỉ giữ gói mới nhất; không bao giờ làm chậm kính.

### 15.2. `hello.debug` trên `/v2/session` (công cụ kiểm)

Khai `"debug": true` trong `hello` (đúng kiểu boolean `true`)
thì `hello_ok` có thêm `"debug": true` và server gửi thêm các khung JSON text dưới đây. Không khai thì không có khung nào trong mục này,
mọi hành vi khác giữ nguyên. Khung debug **không chờ khoá audio** (xen được giữa hai khối `0x02`), không chặn đường hazard và lỗi gửi bị bỏ qua. Hàng đợi khung debug có chặn: `det`/`ocr`/`mode` chỉ giữ khung mới nhất khi đường truyền chậm (khung cũ bị bỏ), `say` tối đa 64 khung chờ; khung JPEG hỏng không sinh `det`.

| Khung | Khi nào | Trường |
|---|---|---|
| `{"t":"trace","turn",...}` | sau khi lượt xử lý xong, **trước** `reply` | `transcript:str`, `intent:str\|null`, `lane:str\|null`, `source:str` (nguồn quyết định ý định), `confidence:float\|null` (null khi không có bộ phân loại chấm), `params:dict` (tham số làn D; `{}` nếu không có), `cues:[str]`, `live:"ocr"\|"nav"\|null`, `timings:{audio_s,upload_s,final_stt_s,intent_s,route_s,release_to_reply_s}` (giây), `pending:str\|null` (câu đang chờ lượt sau, vd "Bạn muốn đi đâu?" / "Chỉ đường tới … phải không?") |
| `{"t":"say","turn","text"}` | mỗi câu được đưa vào TTS: lượt thường, `result-*`, outbox live nav, OCR đọc, cue đọc thay clip | `text:str`; `turn` là id lượt đang nói (`result-<id>` cho kết quả hành động) |
| `{"t":"det","w","h","boxes":[{"kind","score","box":[x0,y0,x1,y1],"level"}],"hazard":{"level","dir","kind"}\|null,"sent":bool}` | mỗi khung live nav đã xử lý | `box` chuẩn hoá 0..1 theo `w,h` (ảnh đã giải mã); `level` từng hộp theo `hazard.level_of`; `hazard` null khi khung an toàn; `sent` = cảnh báo đã gửi tới kính sau lọc chống làm phiền |
| `{"t":"ocr","phase":"align"\|"hold","w","h","boxes","target","guidance","cue","capture":false}` | mỗi khung live OCR đã giải mã | `boxes` và `target` đều theo pixel ảnh xám `w,h`, dạng `[x0,y0,x1,y1]`. `target` là vùng trong lề 2% dùng để xét chạm mép. `guidance` là cue hiện tại hoặc `null`. `cue` chỉ có mã ở khung phát tiếng. `hold` báo khung đã đạt và chuẩn bị chụp. |
| `{"t":"ocr","phase":"read","turn","w","h","boxes","cue":null,"capture":false}` | đọc thẳng ảnh lượt | `boxes` theo pixel ảnh xám bộ dò, ghép với JPEG ảnh lượt. Có thể rỗng nếu bộ dò bỏ sót và model vẫn đọc được. |
| `{"t":"ocr","phase":"captured","w","h","boxes":[],"cue":null,"capture":true,"capture_size":str,"capture_ms":int}` | đã chọn được ảnh đọc chữ từ loạt chụp (17/12: không còn căn khung) | `capture_size` là cỡ trong lệnh `capture`. `w,h` là kích thước JPEG nhận được. `capture_ms` tính từ lúc server bắt đầu gửi lệnh đến lúc nhận ảnh. |
| `{"t":"mode","obstacle":bool,"ocr":bool,"navigating":bool,"navigation":null\|object,"music":bool,"call":null}` | sau `hello_ok`, khi đổi chế độ, sau lượt nói và khi VH xử lý GPS | `obstacle` = camera cảnh báo đang chạy, `ocr` = đọc chữ live, `navigating` = phiên dẫn đường còn nhận GPS. `call` cố định `null` cho client cũ |

Ví dụ trạng thái dẫn đường trong khung `mode`:

```json
{"t":"mode","obstacle":true,"ocr":false,"navigating":true,"music":false,"call":null,"navigation":{"status":"guiding","destination":"Chợ Bến Thành","next_instruction":"rẽ trái vào Lê Lợi","distance_m":27}}
```

`navigation` là `null` khi kính chưa mở phiên tự host. `status` có các giá trị
`locating`, `clarifying`, `joining`, `guiding`, `rerouting`, `arrived`, `unavailable`, `stopped`.
`next_instruction` và `distance_m` là `null` khi chưa có bước dẫn đường.
Khoảng cách tính dọc theo tuyến tới thao tác kế tiếp hoặc tới điểm đến.
Khi VH đọc một chỉ dẫn qua hàng đợi live, khung `say` dùng `turn:"navigation"`.
Các trường này chỉ có trên kênh debug/observe. Firmware tiếp tục nhận âm thanh `0x02`.

## 16. Giao thức cuộc gọi internet cũ

VH đã gỡ cầu âm thanh internet. Gọi, nhắn và khẩn cấp dùng SIM qua lượt lệnh ở mục 17.1.

## 17. Kênh SIM, báo tin đến, chỉ đường kèm cảnh báo vật cản (09/12/2026)

### 17.1 Kênh SIM (mặc định hiện tại)

Gọi, nhắn, khẩn cấp đi qua **SIM của điện thoại** (app Android thực hiện) và là kênh duy nhất; tiếng cuộc gọi ở điện thoại, chỉ thoại. Với kính, mọi thứ vẫn là lượt lệnh bình
thường ("gọi cho mẹ", "nhắn cho mẹ là con về muộn", "đọc tin nhắn", "cấp cứu"): kính nghe câu đọc lại, có cửa sổ huỷ (mục 5), rồi nghe kết quả qua `reply result-*`
(mục 4.1). **Không có** `call_state`, `call_answer`, `call_hangup` và không có khung mic cuộc gọi chiều kính → server (`0x05` cũ).
`0x05` chiều server → kính từ 17/12 là clip cảnh báo vật cản (mục 17/12 §3). Kết quả đến từ điện thoại nên cần điện thoại online và đã cấp quyền
(thiếu quyền thì kính nghe câu báo lỗi theo mã, ví dụ `SMS_PERMISSION_DENIED`).
Cần **token riêng** của kính: báo tin/cuộc gọi đến chỉ tới được phiên có token riêng (`per_device`).

### 17.2 Dẫn đường đi bộ và cảnh báo vật cản

Kính dùng `/v2/session` với token riêng. Khi dùng dẫn đường nội bộ có cấu hình Goong, VH hỏi xác nhận
tên và địa chỉ hoặc khu vực. Hai địa điểm thì cần chọn một. VH có thể dùng OSM khi tra từ vị trí điện thoại.
Điện thoại gửi GPS trong nền, VH dùng OSRM cho tuyến đi bộ. Nếu GPS không đủ chính xác ở chỗ rẽ
hoặc cuối tuyến còn xa đích, kính phát lời báo của VH như mọi audio. Không cần khung GPS hoặc xác nhận riêng từ kính.
Sau khi có tuyến đi bộ, kính nhận `{"t":"cam","size":"qvga","fps":15,"quality":15,"mode":"nav"}`
và nghe "Đã bật cảnh báo vật cản." nếu VH vừa bật chế độ.
Các câu chỉ hướng đi qua audio `0x02` và nhường hàng đợi cho cảnh báo vật cản.
Câu hỏi “Phía trước có vật cản không?” trả lời bằng audio của lượt, với `reply.live: null`. VH dùng ảnh
nav mới nhất còn hạn một giây hoặc ảnh của lượt hỏi.
Lệnh nói dừng dẫn đường hoặc tắt cảnh báo dừng cả hai chế độ. VH gửi `{"t":"end"}` nếu camera cảnh báo
đang chạy. Khi đến nơi hoặc mất GPS, VH chỉ tắt cảnh báo do dẫn đường tự bật. Kính xử lý `cam` và `end`
ngay cả lúc rảnh.

### 17.3 Đọc tin nhắn và báo tin/cuộc gọi đến

- **"Đọc tin nhắn"** (kênh SIM): server hỏi điện thoại, đọc tối đa 3 tin chưa đọc trong 48 giờ (SMS + thông báo ứng dụng). Mỗi tin là
  **một `reply result-*` riêng**; server chỉ đọc tin kế khi kính đã báo `played` cho tin trước và VH lưu dấu đã đọc vào `storage/sms-read.sqlite3` khi nhận `played` không có `aborted`. Dấu đọc vẫn còn khi khởi động lại VH. Không có tin thì kính nghe "Không có tin nhắn mới."
- **Báo đến** (điện thoại báo lên server qua `/internal/device-events`): `reply` có `turn` = `result-phone-<hex>`, `intent:"result"`. Cuộc gọi: "Mẹ đang gọi tới điện thoại. Nói nghe máy để nghe.".
  Tin: "Bạn có 2 thông báo mới từ Zalo, 1 tin nhắn SMS mới. Bạn có muốn nghe đọc không?". Người dùng bấm nút nói "đọc đi"/"có" thì nghe "em iu vừa nhắn tin với nội dung: …" (số lạ đọc từng chữ số), nói "không" thì thôi.
  `MSG_ANNOUNCE=ask` (mặc định) hoặc `off`. Báo mọi ứng dụng có thông báo kêu/rung. Chỉ phát khi kính rảnh (không trong lượt, không đang đọc câu khác, không hazard vừa báo, không cuộc gọi SIM); cuộc gọi đến ưu tiên hơn tin.
  Tin tới dồn dập gộp lại, hai lần báo cách nhau ít nhất 20 s. Tin tới lúc kính mất kết nối dưới 5 phút được báo khi nối lại.
- Những `reply` này **không** chứa nội dung riêng tư trong trường gỡ lỗi (`stt`, `reply_end.text` để trống) và không được tee sang trang giám sát.

### 17.4 Cách thử nhanh phía firmware

1. Nạp token riêng (mục 2), mở `/v2/session`, gửi `hello`. 2. Nói "đọc tin nhắn" khi điện thoại có SMS chưa đọc: kính phải phát câu "Đang lấy tin nhắn từ điện thoại.",
   rồi từng tin, và Serial thấy mỗi `reply` có `played` gửi lại. 3. Nói "chỉ đường đến …", xác nhận bằng lượt sau. Khi bắt đầu dẫn đường và camera chưa mở, kính nhận `cam qvga 15` rồi gửi `0x04`. 4. Nói "dừng chỉ đường" và kiểm tra `end` khi camera tự bật được tắt.
5. Gửi ảnh `capture` ngay sau một khung live (<30 ms): server vẫn đọc bằng ảnh nét (xem `tests/test_capture_frame_kept.py`).
