# Hồ sơ từng lượt (turn audit) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Có mã lượt kính là biết server nhận gì (audio, ảnh, khung), nghĩ gì (VAD/STT/intent/tham số/AB), trả về gì (khung, câu, audio).

**Architecture:** Module mới `pipeline/turn_audit.py` giữ registry `(kính, lượt) → Audit` + `request_id → Audit`, mọi ghi đĩa qua MỘT thread nền. `turn.run` (mọi transport), `live/device_session.py` (WS), client AB và registry callback gọi vào nó. Một `logging.Handler` chép log của lượt vào thư mục lượt. Tool CLI đọc lại.

**Tech Stack:** Python 3, FastAPI, numpy, `wave`, pytest (`~/.venvs/seevia/bin/python -m pytest`).

**Spec:** `docs/superpowers/specs/2026-12-08-turn-audit-design.md`

## Global Constraints
- Thư mục: `<TURN_AUDIT_DIR>/<YYYY-MM-DD>/<kính>/<lượt>-<HHMMSS>/`; `TURN_AUDIT_DIR` mặc định `os.path.join(STORAGE_DIR, "turns")`; `TURN_AUDIT` mặc định `"1"` (bật), `"0"` tắt.
- File trong thư mục: `input.wav`, `image.jpg`, `reply.wav`, `result-<request_id>.wav`, `events.jsonl`, `log.txt`; chỉ mục `<TURN_AUDIT_DIR>/index.jsonl`.
- Không ghi đĩa trên event loop: mọi ghi đi qua hàng đợi của một thread nền duy nhất.
- Ghi hỏng (đĩa đầy, quyền, gốc là file) không bao giờ ném lỗi ra lượt; chỉ một `logger.warning` mỗi loại lỗi.
- Không lưu token: khoá chứa `token` hoặc `authorization` (không phân biệt hoa thường), ở mọi mức lồng, bị thay bằng `"***"`.
- Không tự xoá (giai đoạn demo). Không thêm phụ thuộc mới.
- Comment tiếng Việt có dấu, giải thích vì sao (theo phong cách repo). Không git commit/stash/reset/checkout (người review sẽ commit). Không bật server nào, không đụng cổng 18888/18001/18080/18443, không `pkill`/`fuser`.
- Toàn bộ test phải xanh: `CUDA_VISIBLE_DEVICES= ~/.venvs/seevia/bin/python -m pytest -q -p no:cacheprovider` (hiện 1.583 pass, 2 skip).

## Review Focus
1. Hai kính cùng mã lượt (`t1-1`) cùng lúc → hai thư mục riêng (khoá registry gồm kính). Test ở Task 1.
2. Cùng kính, cùng mã lượt, cùng giây (kính khởi động lại) → thư mục thứ hai thêm hậu tố `-2`, không ghi đè. Test ở Task 1.
3. Ghi lỗi thì handler log không được tự gọi lại chính nó (vòng lặp vô hạn) → handler bỏ qua bản ghi của logger `turn_audit`. Test ở Task 1.
4. Lượt bị lượt mới cắt giữa lúc đang gửi audio → vẫn có sự kiện `cancelled`, `reply.wav` phần đã gửi, dòng `index.jsonl`. Test ở Task 3.
5. Mã lượt có ký tự lạ/rỗng (`"../x y"`, `""`) → tên thư mục an toàn nằm trong gốc (`[^\w.-]` → `_`, rỗng → `anon-<6 hex>`). Test ở Task 1.

---

### Task 1: Module `pipeline/turn_audit.py` + config + handler log

**Files:**
- Create: `pipeline/turn_audit.py`
- Modify: `config.py` (khối `STT_VAD_FALLBACK`: thay dòng `TURN_AUDIO_DUMP_DIR` bằng `TURN_AUDIT`, `TURN_AUDIT_DIR`)
- Modify: `app.py` (sau `logging.basicConfig(...)`: `turn_audit.install_log_handler()`)
- Test: `tests/test_turn_audit.py`

**Interfaces:**
- Produces:
  - `class Audit`: thuộc tính `device: str`, `turn_id: str`, `dir: pathlib.Path`, `t0: float` (monotonic); `event(kind: str, **data) -> None` (dòng `{"t_ms": int, "kind": kind, **data}` vào `events.jsonl`, `json.dumps(..., ensure_ascii=False, default=str)`, đã che token); `save(name: str, data: bytes) -> None`; `save_pcm16(name: str, pcm: numpy.ndarray, rate: int) -> None` (WAV mono 16-bit); `has(name: str) -> bool` (đã xếp hàng ghi file đó chưa); `index(summary: dict) -> None` (một dòng vào `index.jsonl`: `{"ts", "device", "turn", "dir", **summary}`, chỉ lần đầu).
  - `begin(device: str, turn_id: str, transport: str) -> Audit | None` — `None` khi `config.TURN_AUDIT` tắt; đăng ký vào registry LRU (2000 mục); ghi sự kiện `start` `{transport}`.
  - `find(device: str, turn_id: str) -> Audit | None`
  - `current() -> Audit | None` — theo `device_ctx.current`/`device_ctx.turn`; lượt dạng `result-<rid>` (cả `result-<rid>.<n>`) tra `for_request(rid)`.
  - `event_current(kind: str, **data) -> None` — `current()` rỗng thì bỏ qua.
  - `link_request(request_id: str, audit: Audit | None = None) -> None` (mặc định `current()`); `for_request(request_id: str) -> Audit | None` (LRU 2000).
  - `flush(timeout: float = 5.0) -> None` — chờ hàng đợi ghi rỗng (cho test).
  - `install_log_handler() -> None` — gắn một `AuditLogHandler` (mức INFO, định dạng `metrics.LOG_FORMAT`, kèm `metrics.TurnLogFilter` nếu cần cho trường `turn`) vào root logger, gọi nhiều lần chỉ gắn một.
  - `reset() -> None` — xoá registry (test).

- [ ] **Step 1: Viết test hỏng** trong `tests/test_turn_audit.py` (fixture: `monkeypatch.setattr(config, "TURN_AUDIT", True)`, `TURN_AUDIT_DIR=str(tmp_path)`, `turn_audit.reset()`):
  - `test_begin_writes_events_and_files`: `a = begin("kinh-a", "t1-1", "ws")`; `a.event("vad", span=[0, 100])`; `a.save("image.jpg", b"\xff\xd8x")`; `flush()` → `a.dir.parent.parent.name == date.today().isoformat()`, `a.dir.parent.name == "kinh-a"`, `re.fullmatch(r"t1-1-\d{6}", a.dir.name)`; các dòng `events.jsonl` có `kind` lần lượt `["start", "vad"]`, `t_ms` là `int`; `image.jpg` đúng byte.
  - `test_disabled_returns_none`: `TURN_AUDIT=False` → `begin(...) is None`, `tmp_path` rỗng.
  - `test_same_turn_two_devices_and_restart`: `begin("a","t1-1")`, `begin("b","t1-1")` khác `dir`; `begin("a","t1-1")` lần hai cùng giây → tên kết thúc `-2`; `find("a","t1-1")` trả bản mới nhất.
  - `test_unsafe_turn_ids`: `begin("a", "../x y", "post").dir` nằm trong `tmp_path` và tên bắt đầu `.._x_y-`; `begin("a", "", "post").dir.name` khớp `anon-[0-9a-f]{6}-\d{6}`.
  - `test_redacts_tokens`: `a.event("hello", token="bí-mật", nested={"Authorization": "Bearer x"}, ok=1)` → nội dung file không chứa `bí-mật` lẫn `Bearer x`, có `"***"` và `"ok": 1`.
  - `test_log_handler_routes_by_turn`: `install_log_handler()`; trong `device_ctx.current.set("a")`, `device_ctx.turn.set("t1-1")`: `logging.getLogger("blind_assist").info("xin chào")`; đặt turn khác rồi log `"không phải"`; `flush()` → `log.txt` có `xin chào`, không có `không phải`.
  - `test_request_link_and_result_turn`: trong ngữ cảnh lượt `t1-1`: `link_request("rid-9")`; `for_request("rid-9") is a`; đặt `device_ctx.turn` = `"result-rid-9.1"` → `current() is a`.
  - `test_write_failure_is_silent`: `TURN_AUDIT_DIR` = đường dẫn một FILE có sẵn → `begin`/`event`/`save`/`flush` không ném; handler không đệ quy (gọi `logging.getLogger("turn_audit").warning(...)` trong lượt cũng không làm treo `flush`).
- [ ] **Step 2: Chạy** `CUDA_VISIBLE_DEVICES= ~/.venvs/seevia/bin/python -m pytest -q tests/test_turn_audit.py` → FAIL (`ModuleNotFoundError: pipeline.turn_audit`).
- [ ] **Step 3: Viết `pipeline/turn_audit.py`** theo Interfaces; thread nền `threading.Thread(daemon=True)` đọc `queue.Queue` các callable; thư mục tạo lười ở lần ghi đầu (`mkdir(parents=True, exist_ok=True)`); tên thư mục chọn lúc `begin` (kiểm tồn tại + registry để thêm `-2`, `-3`…). Thêm vào `config.py`:
  `TURN_AUDIT = get("TURN_AUDIT", "1") != "0"` và `TURN_AUDIT_DIR = get("TURN_AUDIT_DIR", os.path.join(STORAGE_DIR, "turns"))` kèm comment (bật mặc định giai đoạn demo; chạy cho người dùng thật thì tắt/thêm hạn lưu), xoá `TURN_AUDIO_DUMP_DIR`.
- [ ] **Step 4: Chạy lại** → PASS.

### Task 2: Ghi lượt trong `pipeline/turn.py` (mọi transport)

**Files:**
- Modify: `pipeline/turn.py` (`run`, `_partial_loop`; xoá `_dump_audio` và nhánh `config.TURN_AUDIO_DUMP_DIR`)
- Modify: `tests/test_stt_noise_filter.py` (`test_turn_dumps_audio_when_enabled` → kiểm `input.wav` của hồ sơ)
- Test: `tests/test_turn_audit.py`

**Interfaces:**
- Consumes: Task 1 (`find`, `begin`, `Audit.event/save/save_pcm16/has/index`).
- Produces: sự kiện trong `events.jsonl`: `partial {text}` (chỉ khi chữ đổi), `early_guess {intent, mode}` (khi đổi), `vad {span: [đầu, cuối] | null, level_dbfs: [rms, đỉnh] | null}`, `stt_final {text}`, `stt_fallback {text, mean_log_prob, accepted}`, `stt_filtered {text}`, `decision {intent, lane, mode, source, backend, confidence, needs_web, followup}`, `reply {intent, lane, cues, live, speech (list[str] khi là danh sách chữ, không thì null), params, outcome, error_code, reprompt}`, `timings {...}`, `error {type, message}` (ngoại lệ), `cancelled {}` (CancelledError). File `input.wav` (từ `transcriber.pcm16()`, `transcriber.rate`), `image.jpg` (từ `image_buffer.get(device, turn_id)` nếu `not audit.has("image.jpg")`). Với `transport != "ws"`: `audit.index({"transport", "transcript", "intent", "lane", "cues", "speech"})` ở cuối.

- [ ] **Step 1: Viết test hỏng** `test_turn_run_writes_full_record` (dựng như `_run_turn` trong `tests/test_stt_noise_filter.py`, `transport="post"`, rec trả `"TẮT CẢNH BÁO VẬT CẢN"`, VAD giả báo tiếng): sau `turn_audit.flush()` thư mục duy nhất dưới `tmp_path` có `input.wav` 16000 khung; tập `kind` chứa `{"start", "vad", "stt_final", "decision", "reply", "timings"}`; sự kiện `stt_final.text == "Tắt cảnh báo vật cản"`; `index.jsonl` có một dòng `turn == "t-loc"`, `transport == "post"`. Thêm `test_turn_run_records_filtered_and_fallback`: rec `"ĐÂY"` → có `stt_filtered {"text": "Đây"}`; VAD im + rec `"VÀ TIẾP TỤC"` log-prob −2,1 → có `stt_fallback` với `accepted: false`.
- [ ] **Step 2: Chạy** test → FAIL.
- [ ] **Step 3: Sửa `turn.run`**: đầu hàm `audit = turn_audit.find(device, turn_id) or turn_audit.begin(device, turn_id, transport)` (có thể `None`: mọi lời gọi phải chịu `None`); truyền `audit` vào `_partial_loop` (tham số mới `audit: turn_audit.Audit | None = None`); ghi các sự kiện ở đúng nhánh hiện có; lưu file và chỉ mục trong `finally`/cuối hàm, KHÔNG chặn trả lời (ghi qua hàng đợi là đủ). Ghi `cancelled`/`error` trong nhánh `except BaseException` có sẵn trước khi `raise`.
- [ ] **Step 4: Sửa** `test_turn_dumps_audio_when_enabled` thành `test_turn_audit_keeps_input_audio` (đặt `TURN_AUDIT_DIR=tmp_path`, kiểm `input.wav` 16000 khung). Chạy `tests/test_turn_audit.py tests/test_stt_noise_filter.py` → PASS.

### Task 3: Phiên WS `live/device_session.py`

**Files:**
- Modify: `live/device_session.py` (`_Turn`, `_turn_start`, `_on_text` nhánh `turn_end`/`played`, `_on_binary` nhánh ảnh, `_send_reply_locked`, `_run_turn`, `_log_marks`)
- Test: `tests/test_turn_audit_ws.py`

**Interfaces:**
- Consumes: Task 1, Task 2 (turn.run dùng lại `find` nên không tạo hồ sơ thứ hai).
- Produces: `_Turn.audit: turn_audit.Audit | None`. Sự kiện: `ws_in {frame}` cho `turn_start`/`turn_end` (khung JSON nguyên, đã che token), `image {bytes}`, `ws_out {frame}` cho `reply` và `reply_end` (khung đúng như gửi), `spoken {text}` (toàn văn, không cắt), `marks {server_ms}` (từ `turn.marks.record()`), `cancelled {where: "send"}` khi bị huỷ lúc gửi, `played {...marks, aborted}`. File `reply.wav` = `adpcm.wav_header(len(data)) + data` các khối 0x02 đã gửi (kể cả khi bị cắt giữa chừng). Lượt `result-<rid>`: `turn_audit.for_request(rid)` nhận `result_spoken {request_id, text}` + `result-<rid>.wav`. Chỉ mục: `audit.index({"transport": "ws", "transcript", "intent", "cues", "spoken"})` trong `_log_marks` (chạy cả khi huỷ/đứt).

- [ ] **Step 1: Viết test hỏng** (dựng fixture `world`, `_hello`, `_send_turn`, `_recv_until_end` như `tests/test_v2_session.py`; `TURN_AUDIT_DIR=tmp_path`):
  - `test_ws_turn_record_has_in_out_and_audio`: một lượt có ảnh + audio, nhận trọn tới `reply_end`, gửi `{"t":"played","turn":<id>,"first_byte_ms":1,"first_audio_ms":2}`, `flush()` → thư mục lượt có `input.wav`, `image.jpg` (đúng byte gửi), `reply.wav` bắt đầu `b"RIFF"`; `kind` gồm `ws_in` (2 lần), `ws_out` (frame `t` = `reply` và `reply_end`), `spoken`, `marks`, `played`; chỉ một thư mục cho lượt (WS và turn.run dùng chung).
  - `test_ws_cancelled_turn_still_indexed`: TTS giả trả nhiều khối chậm; gửi `turn_start` lượt mới khi lượt đầu đang gửi audio → hồ sơ lượt đầu có `cancelled`, `reply.wav` tồn tại, `index.jsonl` có dòng của lượt đầu.
  - `test_hello_token_not_recorded`: không file nào dưới `tmp_path` chứa chuỗi token đã dùng trong `_hello`.
- [ ] **Step 2: Chạy** → FAIL.
- [ ] **Step 3: Sửa** `device_session.py` theo Interfaces: tạo `turn.audit = turn_audit.begin(self.device, turn.id, "ws")` trong `_turn_start` NGAY sau khi tạo `_Turn`; gom khối 0x02 vào `bytearray` của lượt trong `_send_reply_locked` và lưu trong `finally` của hàm đó; lượt `result-*` lấy `rid` bằng cắt tiền tố `result-` và hậu tố `.<n>`.
- [ ] **Step 4: Chạy** `tests/test_turn_audit_ws.py tests/test_v2_session.py` → PASS.

### Task 4: Nối lệnh AB về lượt

**Files:**
- Modify: `services/visioncare_client.py` (`call_service_api`)
- Modify: `services/action_callbacks.py` (`resolve`)
- Modify: `pipeline/final_router.py` (`_fire_after_readback.run`: đặt `device_ctx.turn` = `ctx.turn_id` trước khi chạy hành động, để log/nối AB của thread nền mang mã lượt — hiện log ghi `[glasses-123 -]`)
- Test: `tests/test_turn_audit_ab.py`

**Interfaces:**
- Consumes: Task 1 (`current`, `link_request`, `for_request`, `event_current`).
- Produces: sự kiện `ab_request {path, request_id, payload}` (payload đã che token), `ab_response {path, request_id, status}` hoặc `ab_error {path, request_id, status, details, connection}`, `ab_callback {request_id, data}`.

- [ ] **Step 1: Viết test hỏng:**
  - `test_ab_call_links_to_turn`: trong ngữ cảnh lượt có hồ sơ, `monkeypatch` `visioncare_client._client` trả client giả có `.post(...)` → đối tượng `status_code=202, content=b"{}", json=lambda: {}`; gọi `call_service_api("/api/v1/service/music/play", {"song": "x"})` → `for_request(<request_id trong payload gửi>)` là hồ sơ đó; có `ab_request` (payload có `"song": "x"`) và `ab_response` `status == 202`.
  - `test_ab_callback_recorded`: `link_request("rid-1")` rồi `registry.register("rid-1", ...)` theo API hiện có của `action_callbacks` và `resolve("rid-1", {"status": "succeeded"})` → hồ sơ có `ab_callback` với `data.status == "succeeded"`.
  - `test_background_action_carries_turn`: giống `test_unverified_contact_reprompts_before_scheduling` trong `tests/test_phone_tools.py` nhưng lệnh được tin (`backend="gemma"`, `confidence=1.0`), `pending_action.readback_delay` = 0, `phone.run_background` giả ghi `device_ctx.turn.get()`; gọi `on_audio_start(0)` → giá trị ghi được == `ctx.turn_id`.
- [ ] **Step 2: Chạy** → FAIL.
- [ ] **Step 3: Sửa** ba file theo Interfaces (mọi lời gọi audit bọc an toàn, không đổi hành vi/ngoại lệ hiện có).
- [ ] **Step 4: Chạy** `tests/test_turn_audit_ab.py tests/test_phone_tools.py tests/test_v2_calls_routing.py` → PASS.

### Task 5: Tool tra cứu + giữ log cũ + tài liệu

**Files:**
- Create: `tools/turn_audit.py`
- Modify: `run.sh` (trước `nohup ... uvicorn`: nếu `$LOG` có nội dung thì `mv "$LOG" "$LOG.$(date +%Y%m%d-%H%M%S)"`; giữ nguyên các thay đổi chưa commit đang có trong file)
- Modify: `../CLAUDE.md` (bảng "File → việc": dòng `pipeline/turn_audit.py` + `tools/turn_audit.py`), `../docs/2026-12-08-ban-giao-sua-loi-e2e.md` (mục mới "Hồ sơ từng lượt")
- Test: `tests/test_turn_audit_tool.py`

**Interfaces:**
- Consumes: định dạng thư mục/`events.jsonl`/`index.jsonl` của Task 1–4.
- Produces (trong `tools/turn_audit.py`): `find_dirs(root: Path, turn: str, device: str | None = None) -> list[Path]` (mới nhất trước); `render(d: Path) -> str`; `list_last(root: Path, n: int, device: str | None = None) -> list[dict]`; `replay(d: Path) -> dict` (`input.wav` → `vad.Segmenter` + `stt.decode_scored` trên đoạn VAD hoặc cả đoạn khi VAD im → `{"vad_span", "text", "mean_log_prob", "noise": stt_filter.is_noise(text), "fallback_ok": stt_filter.accept_fallback(...) | None}`); `main(argv: list[str] | None = None) -> int`. CLI: `python -m tools.turn_audit <lượt> [--device D] [--root DIR] [--replay]`, `python -m tools.turn_audit --last N [--device D]`.

- [ ] **Step 1: Viết test hỏng** (dựng thư mục giả tay dưới `tmp_path`, không cần server):
  - `test_find_and_render`: hai thư mục `t1-1-101010`, `t1-1-111111` của `kinh-a` → `find_dirs` trả bản `111111` trước; `render` chứa chữ nghe (`stt_final`), intent (`decision`), câu đã nói (`spoken`), cue, `request_id` của `ab_request` và `ab_callback.status`, và đường dẫn `input.wav`.
  - `test_list_last`: `index.jsonl` 3 dòng hai kính → `list_last(root, 2)` trả 2 dòng mới nhất; `device="kinh-b"` chỉ dòng kính b.
  - `test_replay_uses_current_stt`: `input.wav` 1 s; monkeypatch `stt.decode_scored` → `("ĐÂY", -1.9)`, VAD giả im → `replay(d)["noise"] is True`.
  - `test_cli_exit_codes`: `main(["không-có"])` trả 1 và in "Không thấy"; `main(["--last", "1", "--root", str(tmp_path)])` trả 0.
- [ ] **Step 2: Chạy** → FAIL.
- [ ] **Step 3: Viết tool** theo Interfaces; `render` in theo thứ tự `t_ms`, mỗi sự kiện một dòng ngắn tiếng Việt, cuối cùng liệt kê file trong thư mục và 40 dòng cuối `log.txt`. Sửa `run.sh`, `CLAUDE.md`, file bàn giao.
- [ ] **Step 4: Chạy toàn bộ** `CUDA_VISIBLE_DEVICES= ~/.venvs/seevia/bin/python -m pytest -q -p no:cacheprovider` → tất cả PASS (≥ 1.583 + test mới), `bash -n run.sh` không lỗi.
