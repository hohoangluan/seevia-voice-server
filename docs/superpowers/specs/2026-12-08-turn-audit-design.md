# Hồ sơ từng lượt (turn audit) — thiết kế

Ngày 2026-12-08. Người dùng duyệt cách 1 ("mỗi lượt một thư mục + lệnh tra cứu").

## Vì sao
Kính/người thử báo lỗi theo mã lượt (`t106f-1`, in trên Serial). Hôm 08/12 không sửa được gốc lượt `no_speech` vì server
không giữ audio/ảnh, log thiếu đoạn VAD/độ tin cậy/câu trả lời thật, `server.log` bị đè khi bật lại, callback AB không nối về
lượt. Mục tiêu: **có mã lượt là biết server nhận gì, nghĩ gì, trả về gì** — đủ để tái hiện và sửa.

## Mục tiêu
- Mỗi lượt (WS `/v2/session`, HTTP `/v2/turn`, `/process`) một thư mục chứa: audio vào, ảnh vào, audio trả về (đúng byte kính
  nhận), diễn biến có cấu trúc, và các dòng log của lượt đó.
- Việc phát sinh SAU lượt (lệnh AB → callback → câu kết quả `result-*`, kính báo `played`) ghi vào thư mục của lượt gốc.
- Lệnh `tools/turn_audit.py` tra theo mã lượt, liệt kê lượt gần đây, chạy lại audio qua VAD/STT hiện tại.
- Giai đoạn demo/phát triển: **mặc định bật, không tự xoá** (người dùng chốt).

## Không làm (lần này)
Trang web xem lượt; tự xoá/hạn lưu; ghi từng lời gọi LLM (đã có `llm_usage`); log phía firmware; `reply.wav` cho đường
HTTP cũ (`/v2/turn`, `/process`: vẫn có audio/ảnh vào, sự kiện, câu trả lời dạng chữ).

## Không được (anti-goal)
- Không thêm độ trễ cho lượt: mọi ghi đĩa đi qua MỘT thread nền (hàng đợi), không ghi trên event loop.
- Ghi lỗi (đĩa đầy, quyền) không làm hỏng/chậm lượt; chỉ log một cảnh báo.
- Không in/lưu token (header, hello) vào hồ sơ.

## Ràng buộc
- `pipeline/device_ctx` đã mang `current` (kính) và `turn` (mã lượt) qua thread; log đã gắn `[kính lượt]`.
- Mã lượt kính `t<boot>-<n>` có thể lặp giữa các lần khởi động → tên thư mục thêm giờ.
- Ổ `storage/` còn 1,9 TB; mỗi lượt ~150 KB.

## Cách làm (đã chọn: 1)
1. **Thư mục mỗi lượt + lệnh tra cứu** — đơn giản, grep được, hợp `turns.jsonl` sẵn có. ← chọn
2. Lưu vào DB (Postgres AB/SQLite) — tra cứu mạnh hơn nhưng VH không có DB, blob audio cồng kềnh, công gấp nhiều lần.
3. Chỉ làm log chi tiết hơn — rẻ nhưng không có audio/ảnh, đúng cái thiếu.

## Thiết kế
`storage/turns/<YYYY-MM-DD>/<kính>/<lượt>-<HHMMSS>/` (gốc đổi bằng `TURN_AUDIT_DIR`, tắt bằng `TURN_AUDIT=0`):
- `input.wav` (PCM16 như STT nhận), `image.jpg`, `reply.wav` (ADPCM kính nhận, có header), `result-<request_id>.wav`.
- `events.jsonl`: một dòng/sự kiện `{t_ms, kind, ...}` — `start` (transport, device_state, fw), khung kính vào (`turn_start`,
  `turn_end`, cỡ ảnh/audio), `partial` (chữ tạm đổi), `early_guess`, `vad` (đoạn, mức dBFS), `stt_final`, `stt_fallback`,
  `stt_filtered`, `decision` (intent/làn/nguồn/backend/điểm/mode), `reply` (intent, làn, cue, live, câu nói đầy đủ, params,
  outcome/error_code, reprompt), khung gửi kính (`reply`, `reply_end` + toàn văn câu đã nói), `timings`, `marks`
  (server_ms), `cancelled`/`error`, `ab_request` (action, request_id, params), `ab_callback` (status, error_code, result),
  `result_spoken` (câu + file), `played`.
- `log.txt`: mọi dòng log (INFO+) có `device_ctx.turn` = lượt này (kể cả `result-<rid>` nối về lượt gốc), do một
  `logging.Handler` gom.
- `storage/turns/index.jsonl`: một dòng/lượt khi xong (ts, kính, lượt, thư mục, chữ nghe, intent, cue, câu trả lời) để liệt kê.
- Nối AB: khi tạo `request_id` gửi AB, ghi registry `request_id → thư mục lượt` (LRU); callback/`result-<rid>`/`played` tra
  registry.
- Thay `TURN_AUDIO_DUMP_DIR` (vừa thêm) bằng `input.wav` của hồ sơ.
- `run.sh`: bật lại thì đổi tên `server.log` cũ thành `server.log.<YYYYmmdd-HHMMSS>` thay vì đè.
- `tools/turn_audit.py <lượt> [--device D]`: in diễn biến dễ đọc + đường dẫn file; `--last N`; `--replay`: chạy `input.wav`
  qua VAD/STT/lọc hiện tại, so với chữ cũ.

## Để người làm tự quyết
Tên hàm/lớp, cách gom sự kiện (ContextVar hay gắn vào `_Turn`), định dạng in của tool.
