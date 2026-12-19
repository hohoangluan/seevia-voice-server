// Kính giả lập trên trình duyệt: có nút bật camera, nút bật micro và nút giữ để nói. Nối `WS /v2/session`
// đúng như firmware (hello KHÔNG khai debug: kính thật cũng không khai) nên server coi đây là một cái kính.
// Trang giám sát của giám khảo (index.html) chỉ xem lại qua `WS /v2/observe`.
//
//   kính -> server  hello | turn_start | 0x01 ảnh lượt | 0x03 ADPCM | turn_end | 0x04 khung live | ping
//   server -> kính  hello_ok | reply | 0x02 ADPCM | 0x05 clip khẩn | reply_end | cam/capture/hazard/end | pong
//
// Logic nặng chỉ có ba chỗ: thu âm đẩy dần lên WS, phát ADPCM liên tục bằng WebAudio, gửi khung live theo lệnh
// `cam`/`capture`. Mọi chữ hiển thị đi qua textContent, không innerHTML.

import { StreamDownsampler, rms } from "./wav.js";
import { hazardText } from "./hazard-ui.js";
import { updateCall, callText } from "./call-ui.js";
import { AdpcmEncoder, decodeBlocks, BLOCK_ALIGN, SAMPLE_RATE } from "./adpcm.js";

const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------------------
// Cấu hình
// ---------------------------------------------------------------------------

const DEFAULTS = { base: "/api", token: "", device: "", facing: "environment" };
// Mã kính hiện tại do serve.py đọc từ .env: trang này đóng vai chính kính đó. Token thì proxy tự gắn, trang không thấy.
let serverDevice = "";
const deviceId = () => settings.device || serverDevice || "demo-client";
const MAX_HOLD_MS = 25000; // server cắt ở 30 s; dừng sớm hơn để lượt vẫn hợp lệ
const PING_MS = 20000;
const FRAME_MAX_BYTES = 290 * 1024; // trần server 300 KB (LIVE_MAX_FRAME_BYTES)
const IMAGE_MAX_W = 1280;
// Server bỏ khung 0x04 tới sát khung trước < 1/LIVE_MAX_FPS (15 fps = 67 ms) và chỉ nhận ảnh `capture` rộng >= 90 % cỡ
// xin. Trình duyệt chụp xong trong ~30 ms nên ảnh nét hay tới ngay sau khung live và bị bỏ -> server chờ 12 s rồi đọc
// ảnh cũ (đo 09/12: căn khung đọc được 0/4, ảnh mờ 1/4). Ngừng khung live khi đang chụp, cách khung live cuối
// >= CAPTURE_GAP_MS, rồi nhường CAPTURE_HOLD_MS cho server lấy ảnh nét trước khi live chạy lại.
const CAPTURE_GAP_MS = 120;
const CAPTURE_HOLD_MS = 300;
const CAPTURE_MIN_RATIO = 0.9;

function loadSettings() {
  try {
    return { ...DEFAULTS, ...JSON.parse(localStorage.getItem("seevia-client") || "{}") };
  } catch {
    return { ...DEFAULTS };
  }
}
function saveSettings() {
  try {
    localStorage.setItem("seevia-client", JSON.stringify(settings));
  } catch {
    /* chế độ riêng tư: dùng được, chỉ không nhớ lần sau */
  }
}
const settings = loadSettings();

const fmtNum = (x, d = 1) => Number(x).toLocaleString("vi-VN", { minimumFractionDigits: d, maximumFractionDigits: d });

let noteTimer;
function setNote(text, timeout) {
  clearTimeout(noteTimer);
  $("note").textContent = text || "";
  $("note").hidden = !text;
  if (text && timeout) noteTimer = setTimeout(() => setNote(""), timeout);
}

function errorText(code) {
  const messages = {
    rate_limited: "Quá nhiều lượt liên tiếp. Bạn thử lại sau giây lát.",
    too_large: "Dữ liệu quá cỡ. Lượt có thể đã bị cắt.",
    bad_frame: "Server nhận khung không hợp lệ.",
  };
  return `${Object.hasOwn(messages, code) ? messages[code] : "Server báo lỗi."} (${code || "không rõ mã"})`;
}
function setStatus(text) {
  $("status").textContent = text;
}

// ---------------------------------------------------------------------------
// Camera và micro: bật/tắt riêng bằng hai nút
// ---------------------------------------------------------------------------

const media = { cam: null, mic: null, ctx: null, node: null, src: null, graphReady: false, rate: 48000 };

// Worklet dựng từ Blob để khỏi cần thêm file; mỗi khối 128 mẫu chuyển nguyên buffer sang luồng chính.
const WORKLET = `
class Capture extends AudioWorkletProcessor {
  process(inputs) {
    const ch = inputs[0][0];
    if (ch) { const copy = ch.slice(0); this.port.postMessage(copy, [copy.buffer]); }
    return true;
  }
}
registerProcessor("capture", Capture);`;

function audioCtx() {
  media.ctx ??= new (window.AudioContext || window.webkitAudioContext)();
  return media.ctx;
}

function renderToggle(kind, on) {
  const label = kind === "cam" ? "camera" : "micro";
  $(`btn-${kind}`).dataset.on = on ? "1" : "0";
  $(`${kind}-text`).textContent = on ? `Tắt ${label}` : `Bật ${label}`;
  $(`${kind}-icon`).setAttribute("href", `#i-${kind === "cam" ? "camera" : "mic"}${on ? "" : "-off"}`);
}

const NO_HTTPS =
  "Trình duyệt chặn camera/micro vì trang không chạy trên https. Chạy serve.py với --lan trên máy đặt server rồi mở địa chỉ https nó in ra.";

async function enableCam() {
  if (!navigator.mediaDevices?.getUserMedia) return setNote(NO_HTTPS);
  try {
    // 4:3 như camera kính; xin lớn để lệnh `capture` có ảnh ≥ 1000 px rộng.
    media.cam = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: settings.facing }, width: { ideal: 1600 }, height: { ideal: 1200 } },
    });
  } catch (err) {
    return setNote(err.name === "NotAllowedError"
      ? "Bạn đã từ chối quyền camera. Cấp quyền trong thanh địa chỉ rồi bấm lại."
      : "Không tìm thấy camera.");
  }
  setNote("");
  const v = $("video");
  v.srcObject = media.cam;
  v.play().catch(() => {});
  renderToggle("cam", true);
}

function disableCam() {
  media.cam?.getTracks().forEach((t) => t.stop());
  media.cam = null;
  liveTx.interruptCapture("Camera đã tắt.");
  $("video").srcObject = null;
  $("stage").dataset.video = "0";
  renderToggle("cam", false);
}
$("video").addEventListener("loadeddata", () => ($("stage").dataset.video = "1"));

async function enableMic() {
  if (!navigator.mediaDevices?.getUserMedia) return setNote(NO_HTTPS);
  try {
    media.mic = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } });
  } catch (err) {
    return setNote(err.name === "NotAllowedError"
      ? "Bạn đã từ chối quyền micro. Cấp quyền trong thanh địa chỉ rồi bấm lại."
      : "Không tìm thấy micro. Cắm micro rồi bấm lại.");
  }
  setNote("");
  try {
    await buildAudioGraph();
  } catch {
    disableMic();
    return setNote("Chưa khởi tạo được micro. Tải lại trang rồi thử lại.");
  }
  renderToggle("mic", true);
  uiRecording(false);
}

function disableMic() {
  rec.abort();
  callMic = null;
  media.src?.disconnect();
  media.src = null;
  media.mic?.getTracks().forEach((t) => t.stop());
  media.mic = null;
  renderToggle("mic", false);
  uiRecording(false);
}

async function buildAudioGraph() {
  const ctx = audioCtx();
  await ctx.resume().catch(() => {});
  if (!media.node) {
    const url = URL.createObjectURL(new Blob([WORKLET], { type: "application/javascript" }));
    await ctx.audioWorklet.addModule(url);
    URL.revokeObjectURL(url);
    media.node = new AudioWorkletNode(ctx, "capture");
    media.node.port.onmessage = (e) => routeMic(e.data);
    const mute = ctx.createGain();
    mute.gain.value = 0; // worklet chỉ chạy khi nối vào đồ thị; gain 0 để khỏi nghe lại tiếng mình
    media.node.connect(mute).connect(ctx.destination);
    media.rate = ctx.sampleRate;
  }
  media.src?.disconnect();
  media.src = ctx.createMediaStreamSource(media.mic);
  media.src.connect(media.node);
  media.graphReady = true;
}

// Crop 4:3 như kính. Giữ kích thước thật, không phóng to ảnh camera thiếu cỡ.
function cameraCrop() {
  const { videoWidth: w, videoHeight: h } = $("video");
  if (!media.cam || !w || !h) return null;
  const sw = Math.min(w, Math.round(h * 4 / 3));
  const sh = Math.min(h, Math.round(w * 3 / 4));
  return { sw, sh, sx: Math.round((w - sw) / 2), sy: Math.round((h - sh) / 2) };
}

// `upscale`: camera thiếu cỡ thì vẫn ra đúng bề rộng xin (ảnh `capture`), để server nhận ngay thay vì chờ hết hạn
// rồi đọc ảnh lượt cũ — thông tin không hơn ảnh gốc nhưng là khung MỚI, đã căn. `canvas`: dùng lại canvas cho vòng live
// (vòng live không chồng lần gọi nhờ cờ `busy`), đỡ cấp phát mỗi khung.
async function grabJpeg(w, quality, maxBytes = Infinity, crop = cameraCrop(), { upscale = false, canvas = null } = {}) {
  if (!crop) return null;
  const { sw, sh, sx, sy } = crop;
  const outW = upscale ? w : Math.min(w, sw), outH = Math.round(outW * 3 / 4);
  const c = canvas || document.createElement("canvas"); // mã hoá bên dưới bất đồng bộ: lần gọi song song cần canvas riêng
  c.width = outW;
  c.height = outH;
  c.getContext("2d").drawImage($("video"), sx, sy, sw, sh, 0, 0, outW, outH);
  const encode = (q) => new Promise((resolve) => c.toBlob(resolve, "image/jpeg", q));
  let q = quality, blob = await encode(q);
  // Ảnh lớn có thể vượt trần khung: giảm chất lượng dần cho tới khi vừa.
  while (blob && blob.size > maxBytes && q > 0.3) blob = await encode((q -= 0.12));
  return blob?.size ? { blob, w: outW, h: outH } : null;
}

// ---------------------------------------------------------------------------
// Phát âm thanh server trả về: ADPCM 0x02 -> WebAudio, nối liên tục không khe hở
// ---------------------------------------------------------------------------

const speaker = (() => {
  let next = 0; // thời điểm (đồng hồ ctx) mà khối kế tiếp được bắt đầu
  let leftover = new Uint8Array(0);
  const live = new Set();
  const replies = new Map();
  let current = null;
  let discardTurn = null;

  function played(reply, aborted = false) {
    if (!replies.delete(reply.turn)) return;
    if (current === reply) current = null;
    session.sendJson({ t: "played", turn: reply.turn, ...reply.marks, ...(aborted ? { aborted } : {}) });
  }

  const PREROLL = 0.2; // như firmware: dựng đệm 0,2 s trước khi phát khối đầu
  return {
    begin(turn, releaseAt = 0) {
      if (!turn) return;
      if (current) played(current, true);
      discardTurn = null;
      current = { turn, releaseAt, marks: {}, pending: 0, ended: false };
      replies.set(turn, current);
    },
    end(turn) {
      if (turn === discardTurn) discardTurn = null;
      const reply = replies.get(turn);
      if (!reply) return;
      reply.ended = true;
      if (current === reply) current = null;
      if (!reply.pending) played(reply);
    },
    push(bytes, inCall = false, urgent = false) {
      if (discardTurn && !urgent) return;
      const ctx = audioCtx();
      if (ctx.state === "suspended") ctx.resume().catch(() => {});
      let data = bytes;
      if (leftover.length) { data = new Uint8Array(leftover.length + bytes.length); data.set(leftover); data.set(bytes, leftover.length); }
      const usable = data.length - (data.length % BLOCK_ALIGN);
      leftover = data.slice(usable);
      if (!usable) return;
      const pcm = decodeBlocks(data.subarray(0, usable));
      const buf = ctx.createBuffer(1, pcm.length, SAMPLE_RATE);
      buf.copyToChannel(pcm, 0);
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.connect(ctx.destination);
      const now = ctx.currentTime;
      if (urgent) next = now;
      else if (next < now) next = now + (inCall ? 0.02 : PREROLL); // hết hàng đợi: câu mới, dựng lại đệm
      const reply = inCall || urgent ? null : current;
      if (reply) {
        reply.pending++;
        if (reply.releaseAt && reply.marks.first_byte_ms === undefined) {
          const received = performance.now() - reply.releaseAt;
          reply.marks.first_byte_ms = Math.round(received);
          reply.marks.first_audio_ms = Math.round(received + (next - now) * 1000);
        }
      }
      src.start(next);
      next += buf.duration;
      live.add(src);
      src.onended = () => {
        live.delete(src);
        if (reply && --reply.pending === 0 && reply.ended) played(reply);
      };
    },
    urgent(bytes) {
      const interrupted = current?.turn ?? discardTurn;
      this.stop();
      discardTurn = interrupted; // bỏ các khối còn tới của câu vừa bị cắt
      this.push(bytes, false, true);
    },
    /** Bấm nút = dừng mọi thứ đang phát. */
    stop() {
      for (const reply of replies.values()) played(reply, true);
      for (const s of live) { try { s.stop(); } catch { /* đã dừng */ } }
      live.clear();
      leftover = new Uint8Array(0);
      next = 0;
      discardTurn = null;
    },
    /** Bíp cảnh báo thay cho clip cục bộ trên kính: số tiếng bíp = mức, nghiêng theo hướng. */
    beep(level, dir) {
      const ctx = audioCtx();
      if (ctx.state === "suspended") return;
      const pan = ctx.createStereoPanner?.();
      if (pan) { pan.pan.value = dir === "left" ? -0.8 : dir === "right" ? 0.8 : 0; pan.connect(ctx.destination); }
      const freq = [0, 660, 880, 1100][Math.min(3, Math.max(1, level))];
      for (let i = 0; i < Math.min(3, level); i++) {
        const osc = ctx.createOscillator(), g = ctx.createGain();
        osc.frequency.value = freq;
        const t = ctx.currentTime + i * 0.16;
        g.gain.setValueAtTime(0.0001, t);
        g.gain.exponentialRampToValueAtTime(0.18, t + 0.01);
        g.gain.exponentialRampToValueAtTime(0.0001, t + 0.11);
        osc.connect(g).connect(pan || ctx.destination);
        osc.start(t);
        osc.stop(t + 0.13);
      }
    },
  };
})();

// ---------------------------------------------------------------------------
// Khung live gửi lên theo lệnh `cam` / `capture`
// ---------------------------------------------------------------------------

const SIZES = { qqvga: 160, qvga: 320, hqvga: 240, vga: 640, svga: 800, xga: 1024, sxga: 1280, uxga: 1600, qxga: 2048 };
const sizeW = (name, fallback) => SIZES[String(name).toLowerCase()] || fallback;

// Nhịp khung live đếm trong Worker: tab bị ẩn (vd. mở trang giám sát ở tab khác) thì setInterval của luồng chính bị
// trình duyệt bóp còn ~1 lần/giây -> cảnh báo vật cản chỉ còn 1 fps. Timer trong Worker không bị bóp như vậy.
// Không tạo được Worker thì lùi về setInterval.
const ticker = (() => {
  let worker = null, fallback = null, fn = null;
  try {
    const src = "let id=0;onmessage=(e)=>{clearInterval(id);if(e.data>0)id=setInterval(()=>postMessage(0),e.data);};";
    worker = new Worker(URL.createObjectURL(new Blob([src], { type: "application/javascript" })));
    worker.onmessage = () => fn?.();
  } catch {
    worker = null;
  }
  return {
    start(ms, cb) {
      this.stop();
      fn = cb;
      if (worker) worker.postMessage(ms);
      else fallback = setInterval(cb, ms);
    },
    stop() {
      fn = null;
      worker?.postMessage(0);
      clearInterval(fallback);
      fallback = null;
    },
  };
})();

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

const liveTx = {
  timer: null, busy: false, generation: 0, request: 0, capturePending: false, w: 320, fps: 5, q: 0.7, sent: [], mode: null,
  lastSentAt: -Infinity, pausedUntil: 0, pauseOwner: 0, canvas: null,
  adaptiveNav: false, reducedUntil: 0,
  start({ size, fps, quality, mode }) {
    this.interruptCapture("Yêu cầu ảnh đã đổi.");
    ticker.stop();
    this.sent = [];
    this.w = sizeW(size, 320);
    // Camera trình duyệt có thể gửi VGA cho nav mà không đổi hợp đồng với kính.
    // Chỉ thử khi đúng luồng cảnh báo và máy không yêu cầu tiết kiệm dữ liệu.
    this.adaptiveNav = mode === "nav" && size === "qvga" && !navigator.connection?.saveData;
    this.reducedUntil = 0;
    this.fps = Math.max(1, Math.min(15, Number(fps) || 5));
    // `quality` của firmware là thang JPEG ESP32 (nhỏ = nét hơn, 10–63); đổi sang 0..1 của canvas.
    this.q = Math.max(0.4, Math.min(0.9, 1 - (Number(quality) || 12) / 40));
    this.label = `${String(size || "?").toUpperCase()} · ${this.fps} fps${quality == null ? "" : ` · JPEG ${quality}`}`;
    this.timer = true;
    ticker.start(1000 / this.fps, () => this.tick());
    this.render();
  },
  paused() {
    return performance.now() < this.pausedUntil;
  },
  interruptCapture(message) {
    this.generation++;
    if (this.capturePending) this.captureStatus(message);
    this.capturePending = false;
  },
  stop() {
    this.interruptCapture("Đã dừng yêu cầu ảnh.");
    ticker.stop();
    this.timer = null;
    this.pausedUntil = 0;
    this.mode = null;
    this.sent = [];
    this.render();
  },
  render() {
    const el = $("live-badge");
    el.hidden = !this.timer;
    if (!this.timer) return;
    const now = performance.now();
    this.sent = this.sent.filter((t) => now - t < 3000);
    const n = this.sent.length;
    const fps = n > 1 ? (n - 1) / ((this.sent[n - 1] - this.sent[0]) / 1000) : 0;
    const state = inCall() ? "Tạm dừng camera khi gọi" : !media.cam ? "camera đang tắt"
      : n ? `đang gửi ${fmtNum(fps)} fps` : "chờ khung camera";
    const text = `${this.label} · ${state}`;
    if (el.textContent !== text) el.textContent = text;
  },
  async tick() {
    if (inCall() || this.busy || this.paused() || !session.open) return;
    const queued = session.ws.bufferedAmount;
    const now = performance.now();
    if (this.adaptiveNav && queued > 0) this.reducedUntil = now + 5000;
    // Không để ảnh cũ dồn sau một khung đã nghẽn. Giữ ưu tiên cho âm thanh.
    if (queued > (this.adaptiveNav ? 24 : 256) * 1024) return;
    this.busy = true;
    const valid = this.frameGuard();
    try {
      this.canvas ??= document.createElement("canvas");
      const crop = cameraCrop();
      const hd = this.adaptiveNav && now >= this.reducedUntil && crop?.sw >= 640;
      const img = await grabJpeg(hd ? 640 : this.w, hd ? 0.7 : this.q, FRAME_MAX_BYTES, crop, { canvas: this.canvas });
      if (hd && valid() && (!img || img.blob.size > FRAME_MAX_BYTES || performance.now() - now > 1000 / this.fps)) {
        this.reducedUntil = performance.now() + 5000;
      }
      if (!img || img.blob.size > FRAME_MAX_BYTES || !valid()) return;
      const bytes = await img.blob.arrayBuffer();
      // Lệnh `capture` tới trong lúc khung này đang mã hoá: bỏ khung, để ảnh nét không tới sát sau nó.
      if (!this.timer || !valid() || this.paused() || bytes.byteLength > FRAME_MAX_BYTES) return;
      if (this.adaptiveNav) {
        if (performance.now() - now > 200 || session.ws.bufferedAmount > 24 * 1024) return;
        this.label = `${img.w}×${img.h} · ${this.fps} fps`;
      }
      session.sendFrame(0x04, bytes);
      this.lastSentAt = performance.now();
      this.sent.push(this.lastSentAt);
    } catch {
      // Bỏ nhịp nếu camera vừa tắt hoặc trình duyệt không mã hoá được.
    } finally {
      this.busy = false;
    }
  },
  frameGuard() {
    const ws = session.ws, generation = this.generation, cam = media.cam;
    return () => ws === session.ws && session.open && this.generation === generation && cam === media.cam && !inCall();
  },
  captureStatus(text) {
    $("capture-client").hidden = !text;
    $("capture-client").textContent = text;
  },
  clearCapture() {
    ++this.request;
    this.capturePending = false;
    this.captureStatus("");
  },
  async capture(size) {
    const w = sizeW(size, 1600);
    const label = `${String(size || "uxga").toUpperCase()} · ${w}×${w * 3 / 4}`;
    const request = ++this.request;
    const sameFrame = this.frameGuard();
    const valid = () => request === this.request && sameFrame();
    this.capturePending = false;
    const crop = cameraCrop();
    if (!crop) return this.captureStatus(`${label} · ${media.cam ? "camera chưa có hình" : "camera đang tắt"}`);
    if (!valid()) return;
    const realW = Math.min(w, crop.sw);
    // Webcam thiếu cỡ (vd. 720p chỉ còn 960×720 sau khi cắt 4:3): phóng lên đúng cỡ xin để server nhận ngay.
    const upscale = realW < Math.floor(w * CAPTURE_MIN_RATIO);
    const outW = upscale ? w : realW;
    const dims = `${outW}×${Math.round(outW * 3 / 4)}`;
    const note = upscale ? ` (camera chỉ có ${realW}×${Math.round(realW * 3 / 4)}, đã phóng lên)` : "";
    this.capturePending = true;
    // Ngừng khung live tới khi ảnh nét đi xong: khung live tới sát trước ảnh nét làm server bỏ ảnh nét.
    this.pausedUntil = Infinity;
    this.pauseOwner = request;
    this.captureStatus(`${label} · đang mã hoá ${dims}${note}`);
    const tooLarge = `${label} · JPEG ${dims} vượt ${FRAME_MAX_BYTES / 1024} KiB`;
    try {
      const img = await grabJpeg(w, 0.8, FRAME_MAX_BYTES, crop, { upscale });
      if (!valid()) return;
      if (!img) return this.captureStatus(`${label} · không tạo được JPEG`);
      if (img.blob.size > FRAME_MAX_BYTES) return this.captureStatus(tooLarge);
      this.captureStatus(`${label} · đang gửi ${dims}${note}`);
      const bytes = await img.blob.arrayBuffer();
      if (!valid()) return;
      if (bytes.byteLength > FRAME_MAX_BYTES) return this.captureStatus(tooLarge);
      for (let wait; (wait = this.lastSentAt + CAPTURE_GAP_MS - performance.now()) > 0;) {
        await sleep(wait);
        if (!valid()) return;
      }
      session.sendFrame(0x04, bytes);
      this.lastSentAt = performance.now();
      this.pausedUntil = this.lastSentAt + CAPTURE_HOLD_MS;
      this.captureStatus(`${label} · đã gửi ${dims} · ${Math.ceil(bytes.byteLength / 1024)} KiB${note}`);
    } catch {
      if (valid()) this.captureStatus(`${label} · không gửi được JPEG`);
    } finally {
      if (request === this.request) this.capturePending = false;
      // Chụp hỏng/bị thay: mở lại khung live (chỉ khi chưa có lần chụp mới giữ khoá).
      if (this.pauseOwner === request && this.pausedUntil === Infinity) this.pausedUntil = 0;
    }
  },
};
setInterval(() => liveTx.render(), 500);

// ---------------------------------------------------------------------------
// Phiên WebSocket
// ---------------------------------------------------------------------------

function wsUrl() {
  const b = settings.base.trim();
  const tail = "/v2/session";
  if (/^wss?:\/\//i.test(b)) return b.replace(/\/+$/, "") + tail;
  if (/^https?:\/\//i.test(b)) return b.replace(/^http/i, "ws").replace(/\/+$/, "") + tail;
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  return `${scheme}://${location.host}${b.startsWith("/") ? b : `/${b}`}${tail}`;
}

function setConn(state, text) {
  $("conn-dot").dataset.state = state;
  $("conn-text").textContent = text;
  $("banner").hidden = state !== "down";
  $("banner-text").textContent = state === "down" ? text : "";
  if (state !== "ok") setStatus(text);
}

let currentCall = null;
let callMic = null;
const inCall = () => currentCall?.state === "active";
let hazardTimer;
let pendingUrgent = null;

function showHazard(f) {
  if (![1, 2, 3].includes(f.level)) return;
  const el = $("hazard-status");
  el.hidden = false;
  el.replaceChildren(hazardText(f));
  speaker.beep(f.level, f.dir);
  clearTimeout(hazardTimer);
  hazardTimer = setTimeout(() => { el.hidden = true; }, 1800);
}

function routeMic(samples) {
  if (inCall() && session.ready && media.mic && media.graphReady) {
    callMic ??= { ds: new StreamDownsampler(media.rate), encoder: new AdpcmEncoder() };
    const blocks = callMic.encoder.push(callMic.ds.push(samples));
    if (blocks.length) session.sendFrame(0x05, blocks);
  } else if (rec.active) {
    rec.onSamples(samples);
  }
}

function renderCall() {
  const label = currentCall && callText(currentCall);
  const detail = label && inCall() && (!media.mic || !media.graphReady) ? `${label} · Micro đang tắt` : label;
  if ($("call-status").textContent !== (detail || "")) $("call-status").textContent = detail || "";
  $("call-status").hidden = !label;
}

function showCall(frame) {
  const next = updateCall(currentCall, frame);
  if (next === currentCall) return;
  if (next.state !== currentCall?.state) {
    callMic = null;
    resetTurn();
    if (next.state === "active") liveTx.interruptCapture("Tạm dừng camera khi gọi.");
  }
  currentCall = next;
  uiRecording(false);
  if (next.state === "ended") setStatus("Sẵn sàng.");
  else setStatus(inCall() ? "Âm thanh đang ở kênh cuộc gọi." : "Đang chờ kết nối cuộc gọi.");
}

function resetCall() {
  currentCall = null;
  callMic = null;
  uiRecording(false);
}

function idleStatus() {
  if (currentCall && currentCall.state !== "ended") return;
  const text = liveTx.mode === "ocr" ? "Đang đọc chữ trực tiếp. Đưa chữ vào giữa khung."
    : liveTx.mode === "nav" ? "Đang cảnh báo vật cản." : liveTx.timer ? "Đang gửi hình trực tiếp." : "Sẵn sàng.";
  setStatus(text);
}

const cur = { id: null, releaseAt: 0, audioTurn: null };
let turnSeq = 0;

const session = {
  ws: null, ready: false, retry: 0, retryTimer: null, pingTimer: null, stopped: false,
  get open() { return this.ws?.readyState === WebSocket.OPEN; },

  connect() {
    clearTimeout(this.retryTimer);
    this.stopped = false;
    this.ready = false;
    setConn("wait", "Đang kết nối…");
    let ws;
    try {
      ws = new WebSocket(wsUrl());
    } catch {
      return setConn("down", "Địa chỉ server không hợp lệ");
    }
    ws.binaryType = "arraybuffer";
    this.ws = ws;
    ws.onopen = () => {
      ws.send(JSON.stringify({
        t: "hello", device: deviceId(), token: settings.token, // token rỗng: proxy gắn token cấu hình sẵn
        // Trang không có clip cục bộ: khai 0 để server đọc cue thành lời.
        cue_version: 0, fw: "demo-client/1", accept: "ima_adpcm", urgent_audio: true,
      }));
    };
    ws.onmessage = (e) => {
      if (this.ws !== ws) return;
      if (typeof e.data === "string") this.onText(e.data);
      else this.onBinary(new Uint8Array(e.data));
    };
    ws.onclose = (e) => {
      if (this.ws !== ws) return;
      this.onClose(e.code);
    };
  },

  close() {
    this.stopped = true;
    clearTimeout(this.retryTimer);
    clearInterval(this.pingTimer);
    const ws = this.ws;
    this.ws = null;
    this.ready = false;
    resetSession();
    try { ws?.close(1000); } catch { /* đã đóng */ }
  },

  onClose(code) {
    clearInterval(this.pingTimer);
    this.ready = false;
    this.ws = null;
    resetSession();
    if (this.stopped) return;
    if (code === 4401) return setConn("down", "Token sai hoặc thiếu (4401). Mở Cài đặt để nhập token");
    if (code === 4400) return setConn("down", "Server từ chối khung hello (4400)");
    if (code === 4000) return setConn("down", "Một thiết bị khác cùng mã kính đã thay phiên này (4000)");
    // Lùi dần 0,5 -> 8 s, nhiễu ±20% như firmware.
    const wait = Math.min(8000, 500 * 2 ** this.retry++) * (0.8 + Math.random() * 0.4);
    const reason = code === 1009 ? "Gói dữ liệu quá cỡ (1009)" : `Mất kết nối (${code})`;
    setConn("down", `${reason}. Thử lại sau ${fmtNum(wait / 1000)} s`);
    this.retryTimer = setTimeout(() => this.connect(), wait);
  },

  sendJson(obj) {
    if (this.open) this.ws.send(JSON.stringify(obj));
  },
  /** Khung nhị phân = 1 byte loại + dữ liệu. */
  sendFrame(kind, payload) {
    if (!this.open) return;
    const body = payload instanceof Uint8Array ? payload : new Uint8Array(payload);
    const out = new Uint8Array(1 + body.length);
    out[0] = kind;
    out.set(body, 1);
    this.ws.send(out);
  },

  onBinary(buf) {
    if (buf[0] === 0x05) {
      const clip = buf.subarray(1);
      if (!clip.length || clip.length > 24576 || clip.length % BLOCK_ALIGN) return;
      if (held || rec.active) pendingUrgent = clip;
      else speaker.urgent(clip);
      return;
    }
    if (buf[0] !== 0x02 || buf.length < 2) return;
    if (cur.audioTurn && cur.releaseAt) {
      cur.audioTurn = null;
      setStatus("Kính đang trả lời, bạn nghe được qua loa của thiết bị này…");
    }
    speaker.push(buf.subarray(1), inCall());
    if ($("note").hidden && media.ctx?.state === "suspended") setNote("Chạm vào trang một lần để bật âm thanh.");
  },

  onText(raw) {
    let f;
    try { f = JSON.parse(raw); } catch { return; }
    switch (f.t) {
      case "hello_ok":
        this.ready = true;
        this.retry = 0;
        setConn("ok", `Đã kết nối · phiên ${f.session || ""}`.trim());
        setStatus("Sẵn sàng. Bật camera và micro rồi giữ nút để nói.");
        clearInterval(this.pingTimer);
        this.pingTimer = setInterval(() => this.sendJson({ t: "ping" }), PING_MS);
        break;
      case "reply":
        speaker.begin(f.turn, f.turn === cur.id ? cur.releaseAt : 0);
        cur.audioTurn = f.audio && f.turn === cur.id ? f.turn : null;
        if (f.live === "ocr" || f.live === "nav") {
          liveTx.mode = f.live;
          idleStatus();
        }
        break;
      case "reply_end":
        speaker.end(f.turn);
        if (f.turn === cur.id) { cur.releaseAt = 0; cur.audioTurn = null; idleStatus(); }
        break;
      case "call_state": showCall(f); break;
      case "hazard": showHazard(f); break;
      case "cam": liveTx.start(f); if (!rec.active && !cur.releaseAt) idleStatus(); break;
      case "capture": liveTx.capture(f.size); break;
      case "end": liveTx.stop(); if (!rec.active && !cur.releaseAt) idleStatus(); break;
      case "error": {
        const note = errorText(f.code);
        setNote(note, 4000);
        if (!currentCall || currentCall.state === "ended") {
          if (cur.id && (rec.active || cur.releaseAt) && f.code !== "rate_limited") session.sendJson({ t: "cancel", turn: cur.id });
          resetTurn();
          setStatus(note);
        }
        break;
      }
      default: break;
    }
  },
};

// ---------------------------------------------------------------------------
// Giữ nút để nói
// ---------------------------------------------------------------------------

const rec = {
  active: false, ds: null, encoder: null, out: [], outLen: 0, t0: 0, level: 0, raf: 0, timeout: 0,
  onSamples(f32) {
    this.level = rms(f32);
    this.queue(this.encoder.push(this.ds.push(f32)));
    if (this.outLen >= BLOCK_ALIGN * 3) this.flush(); // 3 khối gần 95 ms, giữ nhịp gửi như trước.
  },
  queue(blocks) {
    if (!blocks.length) return;
    this.out.push(blocks);
    this.outLen += blocks.length;
  },
  flush() {
    if (!this.outLen) return;
    const bytes = new Uint8Array(this.outLen);
    let offset = 0;
    for (const block of this.out) { bytes.set(block, offset); offset += block.length; }
    this.out = [];
    this.outLen = 0;
    session.sendFrame(0x03, bytes);
  },
  abort() {
    if (!this.active) return;
    this.active = false;
    this.out = [];
    this.outLen = 0;
    this.ds = this.encoder = null;
    clearTimeout(this.timeout);
    cancelAnimationFrame(this.raf);
    uiRecording(false);
  },
};

function uiRecording(on) {
  const b = $("ptt");
  const phase = currentCall?.state;
  const answer = phase === "ringing_in";
  const hangup = phase === "ringing_out" || phase === "active";
  $("ptt-text").textContent = answer ? "Nghe máy" : hangup ? "Cúp máy" : on ? "Đang nghe, thả để gửi" : "Giữ để nói";
  $("ptt-icon").setAttribute("href", answer || hangup ? "#i-phone" : "#i-mic");
  if (answer || hangup) b.removeAttribute("aria-pressed");
  else b.setAttribute("aria-pressed", String(on));
  $("ptt-hold-hint").hidden = answer || hangup;
  $("ptt-call-hint").hidden = !(answer || hangup);
  renderCall();
  $("stage").dataset.rec = on ? "1" : "0";
  $("rec-badge").hidden = !on;
  $("meter-box").dataset.active = on ? "1" : "0";
  if (!on) {
    b.style.setProperty("--lvl", "0");
    $("meter-fill").style.width = "0%";
    $("meter").setAttribute("aria-valuenow", "0");
    $("meter").setAttribute("aria-valuetext", "Micro đang nghỉ");
    const micState = inCall() ? (media.mic ? "Micro cuộc gọi đang bật." : "Micro cuộc gọi đang tắt.")
      : media.mic ? "Micro sẵn sàng. Giữ nút Nói hoặc phím Space để nói." : "Micro đang tắt. Bấm “Bật micro” trước.";
    $("meter-state").textContent = micState;
    if (inCall()) $("meter").setAttribute("aria-valuetext", micState);
  }
}

/** Mức âm micro 0..100 (căn theo RMS: tiếng nói bình thường ~0,05-0,15). */
function renderLevel(level) {
  const pct = Math.round(Math.min(1, level * 6) * 100);
  $("meter-fill").style.width = `${pct}%`;
  $("meter").setAttribute("aria-valuenow", String(pct));
  const text = pct < 4 ? "Đang nghe… chưa thấy tiếng nói, hãy nói to hơn hoặc lại gần micro."
    : pct > 92 ? "Tiếng quá to, có thể bị méo." : "Đang nghe bạn nói.";
  $("meter").setAttribute("aria-valuetext", `${pct}% · ${text}`);
  if ($("meter-state").textContent !== text) $("meter-state").textContent = text;
}

function tickRecording() {
  if (!rec.active) return;
  $("rec-time").textContent = `${fmtNum((performance.now() - rec.t0) / 1000)} s`;
  $("ptt").style.setProperty("--lvl", String(Math.min(1, rec.level * 6)));
  renderLevel(rec.level);
  rec.raf = requestAnimationFrame(tickRecording);
}

// Người dùng có thể nhả nút trong lúc `pressStart` còn đang chờ: `held` cho biết nút còn giữ hay không để
// khỏi bắt đầu ghi một lượt không bao giờ kết thúc.
let held = false;
let pressVersion = 0;

function resetTurn() {
  pressVersion++;
  held = false;
  rec.abort();
  pendingUrgent = null;
  speaker.stop();
  Object.assign(cur, { id: null, releaseAt: 0, audioTurn: null });
}

function resetSession() {
  resetTurn();
  resetCall();
  liveTx.stop();
  liveTx.clearCapture();
  clearTimeout(hazardTimer);
  $("hazard-status").hidden = true;
  setNote("");
}

async function pressStart() {
  if (held || rec.active) return;
  held = true;
  const version = ++pressVersion;
  setNote("");
  audioCtx().resume().catch(() => {});
  if (!session.ready) return setNote("Chưa kết nối server. Kiểm tra Cài đặt."), (held = false);
  const phase = currentCall?.state;
  if (phase === "ringing_in" || phase === "ringing_out" || phase === "active") {
    session.sendJson({ t: phase === "ringing_in" ? "call_answer" : "call_hangup", call: currentCall.call });
    return;
  }
  if (!media.mic || !media.graphReady) return setNote("Bật micro trước khi nói."), (held = false);
  await audioCtx().resume().catch(() => {});
  if (version !== pressVersion || !held || !session.ready || !media.mic) return; // đã nhả nút hoặc đổi phiên trong lúc chờ

  speaker.stop(); // bấm = dừng mọi thứ đang phát
  liveTx.clearCapture();
  const id = `w${Date.now().toString(36)}${(turnSeq++).toString(36)}`;
  Object.assign(cur, { id, releaseAt: 0, audioTurn: null });
  session.sendJson({ t: "turn_start", turn: id, t_press_ms: Math.round(performance.now()) });

  rec.ds = new StreamDownsampler(media.rate);
  rec.encoder = new AdpcmEncoder();
  rec.out = [];
  rec.outLen = 0;
  rec.level = 0;
  rec.t0 = performance.now();
  rec.active = true;
  rec.timeout = setTimeout(pressEnd, MAX_HOLD_MS);
  uiRecording(true);
  tickRecording();
  setStatus("Đang nghe bạn…");

  // Ảnh lượt chụp ngay lúc bấm, như nút chụp trên kính; gửi song song với audio. Camera tắt thì lượt không có ảnh.
  const ws = session.ws, camera = media.cam;
  grabJpeg(IMAGE_MAX_W, 0.85).then(async (img) => {
    if (!img || cur.id !== id || ws !== session.ws || !session.open || camera !== media.cam) return;
    const bytes = await img.blob.arrayBuffer();
    if (cur.id === id && ws === session.ws && session.open && camera === media.cam) session.sendFrame(0x01, bytes);
  }).catch(() => {}); // Lượt nói vẫn dùng được nếu camera lỗi.
}

function pressEnd() {
  pressVersion++;
  held = false;
  if (pendingUrgent) {
    speaker.urgent(pendingUrgent);
    pendingUrgent = null;
  }
  if (!rec.active) return;
  rec.active = false;
  clearTimeout(rec.timeout);
  cancelAnimationFrame(rec.raf);
  rec.queue(rec.encoder.push(rec.ds.push(null, true), true));
  rec.flush();
  cur.releaseAt = performance.now();
  session.sendJson({ t: "turn_end", turn: cur.id, t_release_ms: Math.round(cur.releaseAt) });
  uiRecording(false);
  setStatus("Đã gửi, server đang xử lý…");
}

// ---------------------------------------------------------------------------
// Gắn sự kiện
// ---------------------------------------------------------------------------

const ptt = $("ptt");
ptt.addEventListener("pointerdown", (e) => {
  if (e.button > 0 || ptt.disabled) return;
  e.preventDefault();
  try { ptt.setPointerCapture(e.pointerId); } catch { /* một số trình duyệt không cho */ }
  pressStart();
});
for (const ev of ["pointerup", "pointercancel", "lostpointercapture"]) ptt.addEventListener(ev, pressEnd);
ptt.addEventListener("click", (e) => {
  // Click tổng hợp của trình đọc màn hình có thể không có pointerdown/keydown.
  if (e.detail === 0 && currentCall && currentCall.state !== "ended") {
    pressStart();
    pressEnd();
  }
});
ptt.addEventListener("contextmenu", (e) => e.preventDefault());
window.addEventListener("blur", pressEnd);

// Space = giữ để nói (bất kỳ đâu trừ ô nhập); Enter cũng dùng được khi nút đang focus.
const typing = (t) => t.closest?.("input, select, textarea, a, dialog[open], button:not(#ptt)");
document.addEventListener("keydown", (e) => {
  const hold = e.code === "Space" || (e.code === "Enter" && e.target === ptt);
  if (!hold || typing(e.target)) return;
  e.preventDefault();
  if (!e.repeat) pressStart();
});
document.addEventListener("keyup", (e) => {
  if (e.code === "Space" || (e.code === "Enter" && e.target === ptt)) pressEnd();
});
// Chạm lần đầu mở khoá âm thanh (trình duyệt chặn phát tự động trước cử chỉ).
document.addEventListener("pointerdown", () => {
  audioCtx().resume().then(() => $("note").textContent.startsWith("Chạm vào trang") && setNote("")).catch(() => {});
}, { passive: true });

// Bấm bằng chuột xong thì bỏ tiêu điểm khỏi nút, để phím Space ngay sau đó là "giữ để nói" chứ không bật/tắt lại nút.
const afterPointer = (e) => { if (e.detail > 0) e.currentTarget.blur(); };
$("btn-cam").addEventListener("click", (e) => { afterPointer(e); return media.cam ? disableCam() : enableCam(); });
$("btn-mic").addEventListener("click", (e) => { afterPointer(e); return media.mic ? disableMic() : enableMic(); });

const dlg = $("dlg-settings");
document.querySelectorAll("[data-close]").forEach((b) => b.addEventListener("click", () => b.closest("dialog").close()));
$("btn-settings").addEventListener("click", () => {
  $("set-base").value = settings.base;
  $("set-token").value = settings.token;
  $("set-device").value = settings.device;
  $("set-device").placeholder = `để trống = ${serverDevice || "demo-client"}`;
  $("set-facing").value = settings.facing;
  dlg.showModal();
});
$("set-save").addEventListener("click", () => {
  const facingChanged = $("set-facing").value !== settings.facing;
  settings.base = $("set-base").value.trim().replace(/\/+$/, "") || DEFAULTS.base;
  settings.token = $("set-token").value.trim();
  settings.device = $("set-device").value.trim();
  settings.facing = $("set-facing").value;
  saveSettings();
  session.close();
  session.connect();
  if (facingChanged && media.cam) { disableCam(); enableCam(); }
});

// ---------------------------------------------------------------------------
// Khởi động
// ---------------------------------------------------------------------------

fetch("config.json", { cache: "no-store" })
  .then((r) => (r.ok ? r.json() : {}))
  .then((c) => { serverDevice = typeof c.device === "string" ? c.device : ""; })
  .catch(() => {}) // mở bằng file:// hoặc server cũ: dùng giá trị nhập ở Cài đặt
  .finally(() => session.connect());
