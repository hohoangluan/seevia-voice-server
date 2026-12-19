// Trang demo cho ban giám khảo: CHỈ HIỂN THỊ. Không bật camera/micro, không gửi lượt nào.
// Nó nối `WS /v2/observe` của server kính và vẽ lại những gì kính gửi lên và server làm.
//
//   server -> trang  hello_ok | glasses | turn_start | turn_end | 0x01 ảnh lúc bấm nút
//                    trace | say | mode | reply | reply_end | 0x02 ADPCM tiếng trả lời
//                    cam | capture | end | hazard         (lệnh server gửi kính)
//                    0x04 JPEG + det | ocr                 (khung server vừa xử lý + box của chính nó)
//   trang -> server  hello | ping
//
// Hợp đồng ở docs/reference/GLASSES_PROTOCOL.md (mục "Xem"). Khung `det`/`ocr` luôn đi ngay sau JPEG nó được tính trên,
// nên box vẽ đúng lên đúng khung dù server xử lý chậm hơn kính gửi.

import { hazardText, hazardName } from "./hazard-ui.js";
import { CALL_PHASE, updateCall, callText } from "./call-ui.js";
import { decodeBlocks, BLOCK_ALIGN, SAMPLE_RATE } from "./adpcm.js";

const $ = (id) => document.getElementById(id);

/** Dựng phần tử nhanh. Mọi chữ từ server đi qua `append`/textContent, không innerHTML. */
function h(tag, cls, ...kids) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  for (const k of kids) if (k != null && k !== "") el.append(k);
  return el;
}

// ---------------------------------------------------------------------------
// Cấu hình
// ---------------------------------------------------------------------------

const DEFAULTS = { base: "/api", token: "", device: "", sound: true };
const PING_MS = 20000;
const STALE_MS = 3000; // Không có khung mới đã xử lý trong cửa sổ này.

function loadSettings() {
  try {
    return { ...DEFAULTS, ...JSON.parse(localStorage.getItem("seevia-demo") || "{}") };
  } catch {
    return { ...DEFAULTS };
  }
}
function saveSettings() {
  try {
    localStorage.setItem("seevia-demo", JSON.stringify(settings));
  } catch {
    /* chế độ riêng tư: dùng được, chỉ không nhớ lần sau */
  }
}
const settings = loadSettings();
// Mã kính hiện tại do serve.py đọc từ .env (không bí mật). Token thì proxy tự gắn, trang không bao giờ thấy.
let serverDevice = "";

const fmtNum = (x, d = 1) => Number(x).toLocaleString("vi-VN", { minimumFractionDigits: d, maximumFractionDigits: d });
const fmtMs = (ms) => (ms < 1000 ? `${Math.round(ms)} ms` : `${fmtNum(ms / 1000)} s`);
const fmtSec = (s) => fmtMs(s * 1000);
const clock = () => new Date().toLocaleTimeString("vi-VN", { hour12: false });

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

// ---------------------------------------------------------------------------
// Phát âm thanh server trả về kính: ADPCM 0x02 -> WebAudio, nối liên tục không khe hở
// ---------------------------------------------------------------------------

const media = { ctx: null };
function audioCtx() {
  media.ctx ??= new (window.AudioContext || window.webkitAudioContext)();
  return media.ctx;
}

const speaker = (() => {
  let next = 0; // thời điểm (đồng hồ ctx) mà khối kế tiếp được bắt đầu
  let leftover = new Uint8Array(0);
  const live = new Set();
  const PREROLL = 0.2; // như firmware: dựng đệm 0,2 s trước khi phát khối đầu
  return {
    push(bytes) {
      if (!settings.sound) return;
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
      if (next < now + 0.02) next = now + PREROLL; // hết hàng đợi: câu mới, dựng lại đệm
      src.start(next);
      next += buf.duration;
      live.add(src);
      src.onended = () => live.delete(src);
    },
    /** Kính bấm nút = dừng mọi thứ đang phát. */
    stop() {
      for (const s of live) { try { s.stop(); } catch { /* đã dừng */ } }
      live.clear();
      leftover = new Uint8Array(0);
      next = 0;
    },
    /** Bíp cảnh báo thay cho clip cục bộ trên kính: số tiếng bíp = mức, nghiêng theo hướng. */
    beep(level, dir) {
      if (!settings.sound) return;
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

function renderSound() {
  const on = settings.sound;
  $("btn-sound").setAttribute("aria-pressed", String(on));
  $("sound-text").textContent = on ? "Âm thanh kính: bật" : "Âm thanh kính: tắt";
  $("sound-icon").setAttribute("href", on ? "#i-volume" : "#i-volume-off");
}

// ---------------------------------------------------------------------------
// Dòng thời gian "server xử lý lượt hiện tại"
// ---------------------------------------------------------------------------

const STEP_HINT = { listen: "Chờ kính bấm nút", stt: "Chờ giọng nói", intent: "", action: "", reply: "" };

const timeline = {
  el: (n) => document.querySelector(`.step[data-step="${n}"]`),
  set(n, state, detail, ms) {
    const el = this.el(n);
    el.dataset.state = state;
    el.querySelector(".ms").textContent = ms == null ? "" : ms;
    const d = el.querySelector(".step-detail");
    d.replaceChildren();
    if (detail != null && detail !== "") d.append(detail);
  },
  reset() {
    for (const n of Object.keys(STEP_HINT)) this.set(n, "wait", STEP_HINT[n]);
  },
};
timeline.reset();

const pill = (text, hl) => h("span", `pill${hl ? " pill-hl" : ""}`, text);
const quote = (text) => (text ? h("span", "quote", `“${text}”`) : h("span", "quote dim", "Không nhận ra lời nói"));

function showTrace(f) {
  const t = f.timings || {};
  const ms = (k) => (typeof t[k] === "number" ? fmtSec(t[k]) : "");

  timeline.set("listen", "done", `Đã nghe${typeof t.audio_s === "number" ? ` ${fmtSec(t.audio_s)} âm thanh` : ""}`, ms("upload_s") && `tải lên ${ms("upload_s")}`);

  timeline.set("stt", "done", quote(f.transcript), ms("final_stt_s"));

  const intent = h("span", "kv");
  if (f.intent) intent.append(pill(f.intent, true));
  else intent.append(h("span", "quote dim", "Chưa xác định ý định"));
  if (f.lane) intent.append(pill(`lane ${f.lane}`));
  if (f.source) intent.append(pill(f.source));
  if (typeof f.confidence === "number") intent.append(pill(`${fmtNum(f.confidence * 100, 1)}%`));
  timeline.set("intent", "done", intent, ms("intent_s"));

  const act = h("span", "kv");
  const params = f.params && typeof f.params === "object" ? Object.entries(f.params) : [];
  for (const [k, v] of params) act.append(pill(`${k}: ${typeof v === "object" ? JSON.stringify(v) : v}`));
  for (const c of f.cues || []) act.append(pill(`cue ${c}`));
  if (f.live) act.append(pill(`live ${f.live}`, true));
  if (!act.childNodes.length) act.append(h("span", "quote dim", "Không có hành động"));
  timeline.set("action", "done", act, ms("route_s"));

  timeline.set("reply", "active", "Đang tạo giọng nói…", ms("release_to_reply_s") && `${ms("release_to_reply_s")} từ lúc nhả`);
}

// ---------------------------------------------------------------------------
// Lệnh gửi điện thoại (làn D): mô hình dùng chung cho thẻ lượt và ô "Điện thoại"
// ---------------------------------------------------------------------------

const SVGNS = "http://www.w3.org/2000/svg";
function icon(id, cls = "i") {
  const s = document.createElementNS(SVGNS, "svg");
  s.setAttribute("class", cls);
  s.setAttribute("aria-hidden", "true");
  const u = document.createElementNS(SVGNS, "use");
  u.setAttribute("href", `#${id}`);
  s.append(u);
  return s;
}

const CMD_STATE = {
  wait: ["i-help", "Chờ bạn trả lời"],
  received: ["i-send", "Đã nhận ý định"],
  result: ["i-msg", "Có lời đáp"],
  doing: ["i-loader", "Đang làm"],
  done: ["i-check", "Xong"],
  error: ["i-warn", "Lỗi"],
  late: ["i-clock", "Chưa có kết quả"],
  cancelled: ["i-x", "Đã huỷ"],
};
function stateChip(state) {
  const [ic, text] = CMD_STATE[state] || CMD_STATE.received;
  const c = h("span", "chip", icon(ic), text);
  c.dataset.state = state;
  return c;
}

// intent làn D -> [tên hiển thị, icon, hàm lấy tham số chính]
const PHONE_INTENTS = {
  nav_start: ["Chỉ đường", "i-route", (p) => p.destination],
  nav_stop: ["Dừng chỉ đường", "i-route"],
  contact_call: ["Gọi điện", "i-phone", (p) => p.contact_name],
  call: ["Gọi điện", "i-phone", (p) => p.contact_name || p.contact],
  call_answer: ["Nghe máy", "i-phone"],
  call_reject: ["Từ chối cuộc gọi", "i-phone"],
  emergency_call: ["Gọi khẩn cấp", "i-siren"],
  message_send: ["Nhắn tin", "i-msg", (p) => [p.contact_name, p.text].filter(Boolean).join(": ")],
  message_read: ["Đọc tin nhắn", "i-msg"],
  music_play: ["Phát nhạc", "i-music", (p) => p.song || p.query],
  music_stop: ["Dừng nhạc", "i-music"],
  music_volume: ["Chỉnh âm lượng", "i-music", (p) => p.level ?? p.volume ?? p.direction],
};
const GENERIC_ANSWER = new Set(["confirm", "yes", "no", "cancel", "deny", "reject"]);
const NEGATIVE_ANSWER = new Set(["no", "cancel", "deny", "reject"]);
const resultTurn = (turn) => /^result-(?!msg-|call-)(.+?)(?:\.\d+)?$/.exec(turn || "")?.[1];

// Câu cố định từ handlers/result_speech.py. Bản VH cũ chỉ gửi câu nói;
// câu mở đầu, lời nhắc, hoặc câu chưa biết không đủ để đánh dấu thành công.
// `fromPhone`: câu thuộc lượt `result-*`. "Đang gọi cho X." cũng là câu đọc lại lúc mới gửi lệnh nên chỉ
// tính là xong khi nó đến từ kết quả của điện thoại.
function spokenState(text, fromPhone = false) {
  if (fromPhone && /^Đang gọi (?:cho|khẩn cấp tới) /i.test(text)) return "done";
  if (/^Đã h(?:uỷ|ủy)[.!]?$/i.test(text)) return "cancelled";
  if (/^(Điện thoại vẫn đang làm|Vẫn đang chờ điện thoại trả lời|Sắp xong rồi, bạn chờ thêm chút nữa|Điện thoại chưa trả lời, mình vẫn đang chờ)/i.test(text)) return "doing";
  if (/^Điện thoại chưa trả lời[.!]/i.test(text)) return "late";
  if (/^(Không (?:kết nối được với điện thoại|tìm thấy|còn cuộc gọi|lấy được vị trí|có chỉ đường nào)|Chưa (?:gọi|gửi|nhắn|đọc|nghe máy|từ chối|nối|dừng|chỉnh|chỉ đường|mở|làm) được|Chưa (?:cài người thân|liên kết tài khoản)|Đã mở ứng dụng nhạc nhưng chưa phát được|Có nhiều người trùng tên|Tài khoản nhạc đang dùng|(?:Ứng dụng|Điện thoại) chưa (?:được )?cấp quyền|Điện thoại (?:cần cập nhật|nhận lệnh quá muộn)|Kính chưa ghép)/i.test(text)) return "error";
  if (/^(Đã gửi\.$|Đã nghe máy\.|Đã từ chối cuộc gọi\.|Âm lượng (?:đã|vẫn) ở mức |Đã dừng phát nhạc\.|Đã dừng chỉ đường\.|(?:Đã )?Bắt đầu dẫn đường\b|Đã thay đổi âm lượng\.|Âm lượng hiện ở mức \d+ phần trăm\.|Đã tìm được bài .+, đang phát\.)/i.test(text)) return "done";
  return null;
}
const LATE_MS = 25000;

function mainArg(intent, params) {
  const spec = PHONE_INTENTS[intent];
  const v = spec?.[2]?.(params);
  if (v != null && v !== "") return String(v);
  for (const k of ["contact_name", "contact", "destination", "song", "query", "text", "name"]) if (params[k]) return String(params[k]);
  const first = Object.values(params)[0];
  return first == null || typeof first === "object" ? "" : String(first);
}

const tasks = (() => {
  const list = []; // mới nhất ở cuối
  const open = (t) => t.state === "received" || t.state === "doing";
  const findTurn = (id) => id && list.find((t) => t.turn === id && !t.detached);
  const findRequest = (id) => id && list.find((t) => t.request === id && !t.detached);
  const emit = (t) => {
    for (const id of t.turns) history.cmd(id, t);
    renderPhone(t);
  };
  const add = (t) => {
    list.push(t);
    if (list.length <= 8) return;
    const old = list.shift();
    clearTimeout(old.timer);
    old.card?.remove();
  };
  const setState = (t, state) => {
    t.state = state;
    clearTimeout(t.timer);
    if (open(t)) t.timer = setTimeout(() => setState(t, "late"), LATE_MS);
    emit(t);
  };
  return {
    list,
    trace(f) {
      if (f.lane !== "D" || !f.intent) return;
      const params = f.params && typeof f.params === "object" ? f.params : {};
      const waiting = list.findLast((t) => t.state === "wait");
      let t = findTurn(f.turn);
      if (!t && waiting && (GENERIC_ANSWER.has(f.intent) || waiting.intent === f.intent)) {
        t = waiting;
        t.turns.push(f.turn);
        t.turn = f.turn;
        if (NEGATIVE_ANSWER.has(f.intent)) return setState(t, "cancelled");
        t.params = { ...t.params, ...params };
        t.args = mainArg(t.intent, t.params) || t.args;
      } else if (!t) {
        if (waiting) setState(waiting, "cancelled");
        const spec = PHONE_INTENTS[f.intent];
        t = { turn: f.turn, turns: [f.turn], intent: f.intent, name: spec?.[0] || f.intent, icon: spec?.[1] || "i-smartphone", params, args: mainArg(f.intent, params), result: "", at: Date.now() };
        add(t);
      }
      this.link(f);
      setState(t, f.pending ? "wait" : "received");
    },
    link(f) {
      const t = findTurn(f.turn);
      if (t && typeof f.request_id === "string" && f.request_id) t.request = f.request_id;
    },
    say(turn, text) {
      if (!text || !turn) return;
      const request = resultTurn(turn);
      let t = request ? findRequest(request) : findTurn(turn);
      if (request && !t) {
        const notice = request.startsWith("sms-") ? "Nội dung tin nhắn" : request.startsWith("phone-") ? "Thông báo từ điện thoại" : "";
        t = { request, turns: [], name: notice || "Kết quả từ điện thoại", icon: notice ? "i-msg" : "i-smartphone", state: "result", result: "", at: Date.now() };
        add(t);
      }
      if (!t) return;
      if (t.speechTurn !== turn) {
        t.speechTurn = turn;
        t.speech = [];
      }
      t.speech.push(text);
      const state = spokenState(text, !!request);
      if (request || state) {
        t.result = t.speech.join(" ");
        // Câu chờ có thể là cả lượt result riêng; hiện ngay, kể cả chưa có reply_end.
        if (state === "doing") setState(t, state);
        else emit(t);
      }
    },
    replyEnd(turn) {
      const request = resultTurn(turn);
      const t = request ? findRequest(request) : findTurn(turn);
      if (!t || t.speechTurn !== turn || !t.speech.length) return;
      const state = t.speech.map((s) => spokenState(s, !!request)).filter(Boolean).at(-1);
      if (state && state !== t.state) setState(t, state);
      t.speech = [];
    },
    detach() {
      for (const t of list) {
        t.detached = true;
        if (open(t) || t.state === "wait") setState(t, "late");
      }
    },

  };
})();

// ---------------------------------------------------------------------------
// Ảnh thu nhỏ của đúng khung hình (cảnh báo vật cản / chữ vừa đọc / ảnh lượt)
// ---------------------------------------------------------------------------

const THUMB_W = 240, THUMB_H = 180;
/** JPEG nhỏ của khung `bmp`; `paint(ctx, rect)` vẽ thêm box trong hệ toạ độ của thumb. */
function makeThumb(bmp, paint) {
  if (!bmp) return "";
  try {
    const c = document.createElement("canvas");
    c.width = THUMB_W;
    c.height = THUMB_H;
    const x = c.getContext("2d");
    x.fillStyle = STAGE_BG;
    x.fillRect(0, 0, THUMB_W, THUMB_H);
    const R = fitRect(THUMB_W, THUMB_H, bmp.width, bmp.height);
    x.drawImage(bmp, R.x, R.y, R.w, R.h);
    x.lineJoin = "round";
    paint?.(x, R);
    return c.toDataURL("image/jpeg", 0.72);
  } catch {
    return "";
  }
}
function paintDet(boxes) {
  return (x, R) => {
    const strong = boxes.filter((b) => (b.level || 0) >= 2);
    for (const b of strong.length ? strong : boxes) {
      const [x0, y0, x1, y1] = b.box.map((v, i) => (i % 2 ? R.y + v * R.h : R.x + v * R.w));
      const st = lvStyle(b.level || 0);
      x.strokeStyle = "rgba(2,10,59,.7)"; x.lineWidth = 5; x.strokeRect(x0, y0, x1 - x0, y1 - y0);
      x.strokeStyle = st.color; x.lineWidth = 2.5; x.strokeRect(x0, y0, x1 - x0, y1 - y0);
    }
  };
}
function paintOcr(ctx, R, o, scale = 1) {
  const rect = ([x0, y0, x1, y1]) => [
    R.x + x0 / o.w * R.w, R.y + y0 / o.h * R.h,
    (x1 - x0) / o.w * R.w, (y1 - y0) / o.h * R.h,
  ];
  const outline = (box, ink) => {
    ctx.strokeStyle = STAGE_BG;
    ctx.lineWidth = 5 * scale;
    ctx.strokeRect(...box);
    ctx.strokeStyle = ink;
    ctx.lineWidth = 2.5 * scale;
    ctx.strokeRect(...box);
  };
  if (o.target) {
    ctx.setLineDash([8 * scale, 5 * scale]);
    outline(rect(o.target), "#fff");
    ctx.setLineDash([]);
  }
  for (const box of o.boxes) {
    const area = rect(box);
    ctx.fillStyle = "rgba(9,187,200,.18)";
    ctx.fillRect(...area);
    outline(area, OCR_INK);
  }
}
// Bằng chứng gần nhất: thumbnail khung vừa cảnh báo / vừa chụp để đọc chữ.
const evidence = { hazard: null, ocr: null };
const EVIDENCE_TTL = 12000;
function freshEvidence() {
  const now = performance.now();
  return [evidence.hazard, evidence.ocr].filter((e) => e && now - e.at < EVIDENCE_TTL).sort((a, b) => b.at - a.at)[0] || null;
}

// ---------------------------------------------------------------------------
// Dòng hội thoại: mỗi lượt là một thẻ (người dùng nói, ý định, kính trả lời, độ trễ, lệnh điện thoại)
// ---------------------------------------------------------------------------

const history = (() => {
  const root = $("history");
  const jump = $("jump");
  const entries = [];
  const groups = new Map(); // id -> nhóm của lượt (hoặc kết quả)
  let pendingGroup = null; // lượt đang chờ trả lời ở lượt sau
  let liveGroup = null;
  let seq = 0;

  // Bám đáy khi người xem chưa cuộn lên; cuộn lên đọc lượt cũ thì không giật về, hiện nút "Lượt mới nhất".
  // Sự kiện scroll tới trễ một nhịp: chỉ cuộn LÊN mới bỏ bám.
  let pinned = true;
  let unseen = false;
  let prevTop = 0;
  const syncJump = () => { jump.hidden = pinned || !unseen; };
  root.addEventListener("scroll", () => {
    const atBottom = root.scrollHeight - root.scrollTop - root.clientHeight < 40;
    if (root.scrollTop < prevTop) pinned = atBottom;
    else if (atBottom) pinned = true;
    if (pinned) unseen = false;
    prevTop = root.scrollTop;
    syncJump();
  });
  new ResizeObserver(() => { if (pinned) root.scrollTop = root.scrollHeight; }).observe(root);
  jump.addEventListener("click", () => { pinned = true; unseen = false; root.scrollTop = root.scrollHeight; syncJump(); root.focus({ preventScroll: true }); });
  const stick = (fn) => {
    fn();
    if (pinned) root.scrollTop = root.scrollHeight;
    else { unseen = true; syncJump(); }
  };
  const add = (g) => {
    $("history-empty")?.remove();
    root.append(g.el);
    entries.push(g);
    if (entries.length > 160) {
      const old = entries.shift();
      old.el.remove();
      old.link?.remove();
      if (groups.get(old.key) === old) groups.delete(old.key);
      if (pendingGroup === old) pendingGroup = null;
      if (liveGroup === old) liveGroup = null;
    }
    $("turn-count").hidden = false;
    $("turn-count").textContent = `${entries.length} mục`;
  };

  const row = (cls, label, body) => {
    const r = h("div", `row row-${cls}`, h("span", "row-label", label), body);
    return r;
  };

  function newGroup(kind, title) {
    const badges = h("span", "grow");
    const head = h("div", "turn-head", h("span", "turn-no", title), h("span", "turn-time mono", clock()), badges);
    const el = h("article", `turn is-new${kind === "live" ? " is-live" : kind === "result" ? " is-result" : ""}`, head);
    el.addEventListener("animationend", () => el.classList.remove("is-new"), { once: true });
    return { el, head, badges, kind, thumbs: null, thumbCount: 0, thumbAt: 0, sv: null, svBody: null, user: null, intentRow: null, cmdRow: null, pending: null, ended: false };
  }
  function ensureSv(g, label) {
    if (g.sv) return;
    g.svBody = h("div", "row-body");
    g.sv = row("sv", label, g.svBody);
    // đặt trước ảnh thu nhỏ / lệnh / câu chờ nếu đã có
    const after = g.cmdRow || g.thumbs || g.pending;
    after ? g.el.insertBefore(g.sv, after) : g.el.append(g.sv);
  }
  function addThumb(g, url, caption) {
    if (!url) return;
    if (!g.thumbs) {
      g.thumbs = h("div", "thumbs");
      g.pending ? g.el.insertBefore(g.thumbs, g.pending) : g.el.append(g.thumbs);
    }
    const img = h("img");
    img.src = url;
    img.alt = `Khung hình lúc đó: ${caption}`;
    img.width = THUMB_W;
    img.height = THUMB_H;
    g.thumbs.append(h("figure", "thumb", img, h("figcaption", "", caption)));
    g.thumbAt = performance.now();
    if (++g.thumbCount > 3) { g.thumbs.firstElementChild.remove(); g.thumbCount--; }
  }

  return {
    has(id) { return groups.has(id); },
    detach() {
      if (pendingGroup) {
        pendingGroup.pending.dataset.answered = "1";
        pendingGroup.pending.append(" · Phiên kính đã ngắt");
      }
      for (const g of groups.values()) {
        if (!g.ended && g.userBody?.textContent === "Đang nghe…") g.userBody.textContent = "Lượt đã ngắt";
      }
      pendingGroup = liveGroup = null;
      groups.clear();
    },
    startTurn(id, midway = false) {
      if (!id || groups.has(id)) return;
      stick(() => {
        const title = midway ? "Bắt đầu xem giữa lượt" : `Lượt ${++seq}`;
        const g = newGroup("turn", title);
        if (pendingGroup && !midway) {
          // Lượt trước còn câu hỏi treo: nối bằng đường kẻ để thấy đây là một cuộc hội thoại nhiều lượt.
          g.link = h("div", "link", h("span", "", "Trả lời câu hỏi trên"));
          root.append(g.link);
          pendingGroup.pending.dataset.answered = "1";
          pendingGroup = null;
        }
        g.key = id;
        g.userBody = h("p", "", midway ? "Thiếu phần lời người dùng" : "Đang nghe…");
        g.userBodyWrap = h("div", "row-body dim", g.userBody);
        g.user = row("user", "Người dùng nói", g.userBodyWrap);
        g.el.append(g.user);
        add(g);
        groups.set(id, g);
        liveGroup = null;
      });
    },
    /** Khung `trace`: transcript + ý định/làn + câu đang chờ. */
    trace(f) {
      const g = groups.get(f.turn);
      if (!g || !g.user) return;
      stick(() => {
        g.userBodyWrap.classList.toggle("dim", !f.transcript);
        g.userBody.textContent = f.transcript || "(không nhận ra lời nói)";
        const pills = h("div", "row-body");
        if (f.intent) pills.append(pill(f.intent, true));
        if (f.lane) pills.append(pill(`làn ${f.lane}`));
        if (f.source) pills.append(pill(f.source));
        if (typeof f.confidence === "number") pills.append(pill(`${fmtNum(f.confidence * 100, 1)}%`));
        if (!pills.childNodes.length) pills.append(h("span", "quote dim", "Chưa xác định ý định"));
        const r = row("intent", "Ý định", pills);
        g.intentRow ? g.intentRow.replaceWith(r) : g.user.after(r);
        g.intentRow = r;
        g.intent = f.intent || "";
        g.lane = f.lane || "";
        if (f.pending) {
          g.pending = h("p", "pending", `Đang chờ trả lời: ${f.pending}`);
          g.el.append(g.pending);
          pendingGroup = g;
        }
        if (g.photo && wantsPhoto(g)) { addThumb(g, g.photo, "Ảnh lúc bấm nút"); g.photo = null; }
      });
    },
    /** Ảnh kính chụp lúc bấm nút: chỉ gắn vào thẻ của lượt cần nhìn (hỏi cảnh, đọc chữ...). */
    photo(id, url) {
      const g = groups.get(id);
      if (!g || !url) return;
      g.photo = url;
      if (g.intent !== undefined && wantsPhoto(g)) stick(() => { addThumb(g, url, "Ảnh lúc bấm nút"); g.photo = null; });
    },
    latency(id, label) {
      const g = groups.get(id);
      if (!g || g.latChip) return;
      g.latChip = h("span", "chip lat", icon("i-clock"), label);
      g.latChip.title = "Từ lúc kính nhả nút tới khi trang xem nhận lệnh clip hoặc gói âm đầu";
      g.badges.append(g.latChip);
    },
    /** Trạng thái lệnh gửi điện thoại của lượt (khung `trace` làn D, `reply_end`, kết quả `result-*`). */
    cmd(id, t) {
      const g = groups.get(id);
      if (!g || !g.user) return;
      stick(() => {
        const body = h("div", "row-body", stateChip(t.state), h("span", "cmd-text", [t.name, t.args].filter(Boolean).join(" · ")));
        if (t.result) body.append(h("span", "cmd-text quote", `“${t.result}”`));
        const r = row("cmd", "Điện thoại", body);
        if (g.cmdRow) g.cmdRow.replaceWith(r);
        else (g.sv || g.intentRow || g.user).after(r);
        g.cmdRow = r;
      });
    },
    /** `reply_end` của lượt: câu nói sau đó mang cùng `turn` là của live (nav/OCR), không phải của lượt này. */
    endTurn(id) {
      const g = groups.get(id);
      if (g) g.ended = true;
    },
    say(turn, text) {
      if (!text) return;
      stick(() => {
        const id = String(turn || "");
        const result = id.startsWith("result-");
        const base = result ? id.replace(/\.\d+$/, "") : id;
        const resultTitle = base.startsWith("result-msg-") ? "Tin nhắn đến"
          : base.startsWith("result-sms-") ? "Nội dung tin nhắn"
          : base.startsWith("result-phone-") ? "Thông báo từ điện thoại"
          : base.startsWith("result-call-") ? "Thông báo cuộc gọi" : "Kết quả từ điện thoại";
        let g = groups.get(base);
        // Live mang id lượt đã mở nó: sau reply_end phải sang thẻ riêng, nếu không
        // nó chui lên thẻ cũ (sai thứ tự thời gian) và phình mãi.
        if (g && g.ended && !result) g = null;
        if (!g) {
          if (!result && liveGroup && liveGroup.turn === base) g = liveGroup;
          else {
            g = newGroup(result ? "result" : "live", result ? resultTitle : "Kính nói · trực tiếp");
            g.turn = base;
            g.key = result ? base : null;
            add(g);
            if (result) groups.set(base, g); else liveGroup = g;
          }
        }
        ensureSv(g, g.kind === "turn" ? "Kính trả lời" : g.kind === "live" ? "Kính nói" : "Kết quả");
        // Cue lặp liền nhau ("Quay sang trái." mỗi khung) gộp thành một dòng có số lần.
        const last = g.svBody.lastElementChild;
        if (last && last.dataset.text === text) {
          const n = (Number(last.dataset.n) || 1) + 1;
          last.dataset.n = String(n);
          last.textContent = `${text} ×${n}`;
        } else {
          const p = h("p", "", text);
          p.dataset.text = text;
          g.svBody.append(p);
          if (g.kind === "live") {
            if (g.svBody.children.length > 40) g.svBody.firstElementChild.remove();
            const ev = freshEvidence();
            if (ev && ev.at > g.thumbAt) addThumb(g, ev.url, ev.label);
          }
        }
      });
    },
  };
})();

const wantsPhoto = (g) => g.lane === "B" || /ocr|read|describe|find|money|scene|space/i.test(g.intent || "");

// ---------------------------------------------------------------------------
// Tác vụ điện thoại và màn hình thật nếu có luồng adb
// ---------------------------------------------------------------------------

function taskCard(t) {
  const card = h("article", "task",
    h("div", "task-head", icon(t.icon), h("span", "task-name", t.name), stateChip(t.state)));
  card.dataset.state = t.state;
  if (t.args) card.append(h("p", "task-arg", t.args));
  if (t.result) card.append(h("p", "task-res", `“${t.result}”`));
  const when = new Date(t.at).toLocaleTimeString("vi-VN", { hour12: false });
  card.append(h("p", "task-meta mono", `${when} · ${CMD_STATE[t.state]?.[1] || ""}`));
  return card;
}

function renderPhone(t) {
  const box = $("ph-tasks");
  if (!t) {
    if (!tasks.list.length && !box.firstChild) box.append(h("p", "ph-empty", "Chưa có tác vụ điện thoại."));
    return;
  }
  box.querySelector(".ph-empty")?.remove();
  const card = taskCard(t);
  if (t.card) t.card.replaceWith(card);
  else box.prepend(card);
  t.card = card;
}
/** Luồng màn hình thật: bật khi serve.py chạy với --phone-mirror và điện thoại nối adb. */
const phoneMirror = (() => {
  const img = $("phone-img"), root = $("phone");
  let retry = 0, active = false, enabled = false;
  const place = (real) => {
    root.dataset.mirror = real ? "on" : "off";
    $("ph-sub").textContent = real ? "Màn hình thật (adb)" : "Mô phỏng";
  };
  const off = () => {
    active = false;
    img.hidden = true;
    img.removeAttribute("src");
    place(false);
  };
  const schedule = () => { clearTimeout(retry); if (enabled && !document.hidden) retry = setTimeout(probe, 20000); };
  img.addEventListener("load", () => { if (!active) { active = true; img.hidden = false; place(true); } });
  img.addEventListener("error", () => { off(); schedule(); });
  document.addEventListener("visibilitychange", () => {
    if (!enabled) return;
    if (document.hidden) { clearTimeout(retry); off(); } else probe(); // tab ẩn: ngắt luồng để điện thoại khỏi quay vô ích
  });
  async function probe() {
    try {
      const c = await (await fetch("config.json", { cache: "no-store" })).json();
      enabled = !!c.phone_mirror;
    } catch { enabled = false; }
    if (!enabled) return off();
    img.src = `phone/stream.mjpg?ts=${Date.now()}`;
    schedule();
  }
  return { probe };
})();
renderPhone();

// ---------------------------------------------------------------------------
// Chế độ hiện tại + thống kê khung live
// ---------------------------------------------------------------------------

let lastModes = null;
let modeFrame = {};
let currentCall = null;
let navDestination = "";
let navInstruction = "";
const NAV_STATUS = {
  locating: "Đang lấy vị trí", rerouting: "Đang tìm lại đường", arrived: "Đã tới nơi",
  clarifying: "Đang xác nhận điểm đến", unavailable: "Chưa dẫn đường được", stopped: "Đã dừng dẫn đường",
};

function renderNavigation() {
  const nav = modeFrame.navigation;
  const destination = nav?.destination || navDestination;
  const distance = Number.isFinite(nav?.distance_m) ? ` · ${fmtNum(nav.distance_m, 0)} m` : "";
  const next = nav?.next_instruction ? nav.next_instruction + distance : "";
  const status = nav ? NAV_STATUS[nav.status] || next || navInstruction : navInstruction;
  $("nav-status").hidden = !(nav || modeFrame.navigating && (destination || status));
  for (const [id, text] of [["nav-destination", destination && `Đến ${destination}`], ["nav-instruction", status]]) {
    const el = $(id);
    if (el.textContent !== text) el.textContent = text;
    el.hidden = !text;
  }
}

function navigationSpeech(text) {
  if (!modeFrame.navigating && !navDestination) return;
  const instruction = /^(?:(?:khoảng|còn|sau)\s+|[\d,.]+\s+(?:mét|m)(?=\s)|(?:rẽ|đi thẳng|đi tiếp|tiếp tục đi|quay đầu|đi lệch|bạn đang đi lệch|(?:bạn )?đã (?:tới|đến) nơi)(?=\s|[,.!?]|$))/iu;
  if (!instruction.test(text) ||
      !/(?:^|\s)(?:rẽ|đi thẳng|đi tiếp|tiếp tục đi|quay đầu|đi lệch|(?:tới|đến) nơi)(?=\s|[,.!?]|$)/iu.test(text)) return;
  navInstruction = text;
  renderNavigation();
}

function displaySpeech(text) {
  return text
    .replace(/^Đã gửi chỉ đường đi bộ sang .+ trên điện thoại\.$/i, "Đã bắt đầu dẫn đường.")
    .replace(/^Đã dừng chỉ đường\..+ trên điện thoại có thể vẫn đang chạy\.$/i, "Đã dừng chỉ đường.")
    .replace(/\bGoogle\s+Maps\b/gi, "ứng dụng bản đồ");
}

function showCall(f) {
  const next = updateCall(currentCall, f);
  if (next === currentCall) return;
  currentCall = next;
  $("ph-call").hidden = false;
  $("ph-call-text").textContent = callText(next);
  showMode({ ...modeFrame, call: next.state });
}

function showMode(f) {
  if (modeFrame.navigating && !f.navigating) navDestination = navInstruction = "";
  if (modeFrame.ocr && !f.ocr) ocrChip(null);
  modeFrame = f;
  renderNavigation();
  const on = { obstacle: !!f.obstacle, ocr: !!f.ocr, find: !!f.find, nav: !!f.navigating, music: !!f.music, call: Object.hasOwn(CALL_PHASE, f.call) };
  for (const li of document.querySelectorAll("#modes .mode")) {
    const k = li.dataset.mode;
    li.dataset.on = on[k] ? "1" : "0";
    const label = on[k] ? "Bật" : "Tắt";
    const state = li.querySelector(".mode-state");
    if (state.textContent !== label) state.textContent = label;
    if (k === "call") {
      li.hidden = !on.call; // gọi qua SIM: server không báo trạng thái cuộc gọi, đừng để một ô luôn "Tắt"
      $("call-who").textContent = on.call ? ` · ${CALL_PHASE[f.call]}` : "";
    }
  }
  const names = [...document.querySelectorAll('#modes .mode[data-on="1"] .mode-name')].map((e) => e.textContent.trim());
  const sig = names.join("|");
  if (sig !== lastModes) {
    lastModes = sig;
    $("modes-live").textContent = names.length ? `Chế độ đang bật: ${names.join(", ")}` : "Không có chế độ nào đang bật";
  }
}
function resetMode() {
  currentCall = null;
  navDestination = navInstruction = "";
  $("ph-call").hidden = true;
  $("ph-call-text").textContent = "";
  showMode({});
}

// ---------------------------------------------------------------------------
// Thống kê khung live: tốc độ server xử lý + lệnh server đang yêu cầu kính
// ---------------------------------------------------------------------------

const stats = {
  recv: [], // thời điểm nhận kết quả det/ocr (mỗi kết quả là một khung server vừa xử lý)
  cmd: "", // lệnh `cam` server đang yêu cầu kính, vd. "qvga · 8 fps"
  trim(now) {
    while (this.recv.length && now - this.recv[0] > 3000) this.recv.shift();
  },
  onResult() {
    const now = performance.now();
    this.trim(now);
    this.recv.push(now);
    if (this.recv.length === 1) this.render();
  },
  start({ size, fps, quality }) {
    this.recv = [];
    this.cmd = [`${String(size || "?").toUpperCase()} · ${fps || "?"} fps`, quality == null ? "" : `JPEG ${quality}`].filter(Boolean).join(" · ");
    this.render();
  },
  clear() {
    this.recv = [];
    this.cmd = "";
  },
  render() {
    const now = performance.now();
    if (capture.since !== null) $("capture-time").textContent = fmtSec((now - capture.since) / 1000);
    this.trim(now);
    const fpsEl = $("stat-fps");
    const span = this.recv.at(-1) - this.recv[0];
    const fps = span > 0 ? (this.recv.length - 1) * 1000 / span : 0;
    const active = this.cmd !== "" || this.recv.length > 0;
    fpsEl.dataset.stale = active ? "0" : "1";
    const text = !active ? "live: tắt" : `live${this.cmd ? ` ${this.cmd}` : ""} · ${this.recv.length ? `server xử lý ${fmtNum(fps)} fps` : "Chờ khung từ server"}`;
    if (fpsEl.textContent !== text) fpsEl.textContent = text;
    renderSource();
  },
};
setInterval(() => stats.render(), 500);

// ---------------------------------------------------------------------------
// POV: khung kính gửi lên + box server trả về, vẽ chung một canvas
// ---------------------------------------------------------------------------

// `det`/`ocr` đi cùng khung JPEG nó được tính trên nên box gắn với khung chứ không có hạn dùng riêng.
const pov = { bmp: null, src: "", at: 0, det: null, ocr: null, missing: false };
const overlay = $("overlay");
let dpr = 1;

async function decodeJpeg(bytes) {
  try { return await createImageBitmap(new Blob([bytes], { type: "image/jpeg" })); }
  catch { return null; }
}

function sizeOverlay() {
  dpr = window.devicePixelRatio || 1;
  const r = overlay.getBoundingClientRect();
  overlay.width = Math.max(1, Math.round(r.width * dpr));
  overlay.height = Math.max(1, Math.round(r.height * dpr));
  drawOverlay();
}
new ResizeObserver(sizeOverlay).observe($("stage"));

// Màu vẽ box lấy từ token CSS (styles.css :root) để canvas và giao diện luôn cùng một bảng màu.
const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const LV = {
  low: { color: cssVar("--lv-low"), width: 2, dash: [], alpha: 0.75 },
  2: { color: cssVar("--lv-2"), width: 3, dash: [10, 6], alpha: 1 },
  3: { color: cssVar("--lv-3"), width: 5, dash: [], alpha: 1 },
};
const INK = cssVar("--on-warn"), OCR_INK = cssVar("--cyan"), STAGE_BG = cssVar("--stage-bg");
const lvStyle = (level) => (level >= 3 ? LV[3] : level === 2 ? LV[2] : LV.low);

/** Vùng ảnh trong canvas: vừa khung (không cắt) để box khớp từng pixel ảnh kính đã gửi. */
function fitRect(W, H, iw, ih) {
  const s = Math.min(W / iw, H / ih);
  const w = iw * s, h2 = ih * s;
  return { x: (W - w) / 2, y: (H - h2) / 2, w, h: h2 };
}

function drawOverlay() {
  const ctx = overlay.getContext("2d");
  const W = overlay.width, H = overlay.height, d = dpr;
  ctx.fillStyle = STAGE_BG;
  ctx.fillRect(0, 0, W, H);
  ctx.lineJoin = "round";
  if (!pov.bmp) return;
  const R = fitRect(W, H, pov.bmp.width, pov.bmp.height);
  ctx.drawImage(pov.bmp, R.x, R.y, R.w, R.h);

  if (pov.det) {
    // Vẽ box mức thấp trước để box cảnh báo nằm trên cùng.
    const boxes = [...pov.det.boxes].sort((a, b) => (a.level || 0) - (b.level || 0));
    for (const b of boxes) {
      const [x0, y0, x1, y1] = b.box.map((v, i) => (i % 2 ? R.y + v * R.h : R.x + v * R.w));
      const st = lvStyle(b.level || 0);
      ctx.globalAlpha = st.alpha;
      ctx.setLineDash(st.dash.map((v) => v * d));
      ctx.strokeStyle = "rgba(2,10,59,.7)"; // viền tối dưới nét màu: đọc được trên mọi nền
      ctx.lineWidth = (st.width + 3) * d;
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      ctx.strokeStyle = st.color;
      ctx.lineWidth = st.width * d;
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      ctx.setLineDash([]);

      const label = `${b.level >= 2 ? `L${b.level} ` : ""}${hazardName(b.kind)}${b.kind === "object" ? "" : ` ${fmtNum(b.score, 2)}`}`;
      ctx.font = `600 ${12 * d}px "JetBrains Mono", monospace`;
      const tw = ctx.measureText(label).width + 12 * d, th = 20 * d;
      const ly = y0 - th >= R.y ? y0 - th : y0;
      ctx.fillStyle = st.color;
      ctx.fillRect(x0, ly, tw, th);
      ctx.fillStyle = INK;
      ctx.textBaseline = "middle";
      ctx.fillText(label, x0 + 6 * d, ly + th / 2 + d);
    }
    ctx.globalAlpha = 1;
  }

  if (pov.ocr) paintOcr(ctx, R, pov.ocr, d);
}

/** Đặt khung mới (kèm box của nó nếu có). `src`: "turn" = ảnh lúc bấm nút, "live" = khung server vừa xử lý. */
function setPov(bmp, src, extra = {}) {
  if (bmp) {
    pov.bmp?.close?.();
    pov.bmp = bmp;
    pov.src = src;
    pov.at = performance.now();
    pov.det = pov.ocr = null;
    pov.missing = false;
    $("stage").dataset.frame = "1";
    $("stat-size").textContent = `${bmp.width}×${bmp.height}`;
  }
  Object.assign(pov, extra);
  $("ocr-target-key").hidden = !pov.ocr?.target;
  drawOverlay();
  renderSource();
}

function renderSource() {
  const stale = pov.missing || !!pov.bmp && pov.src === "live" && performance.now() - pov.at > STALE_MS;
  $("stage").dataset.stale = stale ? "1" : "0";
  $("stat-size").hidden = !pov.bmp;
  const el = $("stat-src");
  el.hidden = !pov.bmp && !pov.missing;
  const label = stale ? "Chưa có khung live mới từ server"
    : pov.src === "turn" ? "Ảnh kính gửi lúc bấm nút"
    : pov.src === "capture" ? "Ảnh độ phân giải cao server đã nhận" : "Khung live server vừa xử lý";
  if (el.textContent !== label) el.textContent = label;
}

function clearPov() {
  pov.bmp?.close?.();
  Object.assign(pov, { bmp: null, src: "", at: 0, det: null, ocr: null, missing: false });
  $("stage").dataset.frame = "0";
  $("stat-size").textContent = "--";
  $("ocr-target-key").hidden = true;
  drawOverlay();
  renderSource();
}

const CUE_VI = {
  look_left: ["Quay sang trái", "i-arrow-left"],
  look_right: ["Quay sang phải", "i-arrow-right"],
  look_up: ["Ngẩng lên", "i-arrow-up"],
  look_down: ["Cúi xuống", "i-arrow-down"],
  look_around: ["Chưa thấy chữ · Quay đầu chậm", "i-eye"],
  move_closer: ["Lại gần hơn", "i-zoom-in"],
  move_away: ["Lùi ra xa", "i-zoom-out"],
  hold_still: ["Giữ yên", "i-hand"],
  ocr_start: ["Đưa chữ vào giữa khung", "i-text"],
  ocr_hold: ["Giữ yên → chụp", "i-hand"],
  ocr_captured: ["Đã chụp ảnh để đọc", "i-camera"],
  ocr_read: ["Đọc từ ảnh lúc bấm nút", "i-text"],
  received: ["Tín hiệu đã nhận lệnh", "i-check"],
  nav_alert_on: ["Bật cảnh báo vật cản", "i-shield"],
  nav_alert_off: ["Tắt cảnh báo vật cản", "i-shield"],
  ocr_no_text: ["Không thấy chữ", "i-eye"],
  ocr_nothing_to_reread: ["Chưa có gì để đọc lại", "i-eye"],
  shutter: ["Tiếng chụp ảnh", "i-camera"],
  no_image: ["Chưa nhận được ảnh", "i-camera"],
  no_speech: ["Không nghe thấy tiếng nói", "i-help"],
  system_busy: ["Hệ thống đang bận", "i-warn"],
  phone_pending: ["Đang chờ điện thoại", "i-clock"],
  ask_contact_name: ["Hỏi tên người nhận", "i-help"],
  ask_destination: ["Hỏi nơi muốn đến", "i-help"],
  ask_song: ["Hỏi tên bài hát", "i-help"],
  stop_now: ["Dừng lại ngay", "i-warn"],
  emergency_started: ["Bắt đầu gọi khẩn cấp", "i-siren"],
};

const CAPTURE_WIDTHS = { qqvga: 160, qvga: 320, hqvga: 240, vga: 640, svga: 800, xga: 1024, sxga: 1280, uxga: 1600 };
const capture = {
  since: null,
  start(size) {
    const width = CAPTURE_WIDTHS[size];
    const label = size ? ` ${size.toUpperCase()}${width ? ` · ${width}×${width * 3 / 4}` : ""}` : "";
    this.since ??= performance.now();
    $("capture-status").hidden = false;
    $("capture-text").textContent = `Đang chờ ảnh nét${label}`;
    $("capture-time").textContent = fmtSec((performance.now() - this.since) / 1000);
  },
  received(f) {
    this.since = null;
    $("capture-status").hidden = false;
    $("capture-text").textContent = Number.isFinite(f.score)
      ? `Server đã chọn ảnh ${f.w}×${f.h}`
      : `Server đã nhận ảnh ${f.capture_size.toUpperCase()} · ${f.w}×${f.h}`;
    $("capture-time").textContent = fmtMs(f.capture_ms);
  },
  end() {
    if (this.since === null) return;
    this.since = null;
    $("capture-text").textContent = "Đã kết thúc yêu cầu ảnh";
  },
  clear() {
    this.since = null;
    $("capture-status").hidden = true;
    $("capture-text").textContent = "";
    $("capture-time").textContent = "";
  },
};

const DIR_VI = { left: "bên trái", center: "phía trước", right: "bên phải" };
const DIR_ICON = { left: "i-arrow-left", center: "i-arrow-up", right: "i-arrow-right" };

const timers = {};
function showFor(key, el, ms, fn) {
  fn?.();
  el.hidden = false;
  clearTimeout(timers[key]);
  timers[key] = setTimeout(() => (el.hidden = true), ms);
}
function retrigger(el, cls, ms) {
  el.className = el.className.replace(/\bgo\d?\b/g, "").trim();
  void el.offsetWidth; // khởi động lại animation
  el.classList.add(cls);
  clearTimeout(timers[`rt-${el.id}`]);
  timers[`rt-${el.id}`] = setTimeout(() => el.classList.remove(cls), ms);
}

function ocrChip(cue) {
  const chip = $("ocr-chip");
  if (!cue) { chip.hidden = true; return; }
  const [text, icon] = CUE_VI[cue];
  if ($("ocr-text").textContent !== text) {
    $("ocr-text").textContent = text;
    $("ocr-icon").setAttribute("href", `#${icon}`);
  }
  chip.hidden = false;
}

let pendingHazard = null;
function renderHazard(f) {
  const { level, dir } = f;
  if (![1, 2, 3].includes(level)) return null;
  const label = hazardText(f);
  retrigger($("ring"), `go${level}`, 1500);
  showFor("hz", $("hz"), 1800, () => {
    const hz = $("hz");
    hz.dataset.dir = DIR_VI[dir] ? dir : "center";
    hz.dataset.level = String(level);
    $("hz-icon").setAttribute("href", `#${DIR_ICON[dir] || "i-arrow-up"}`);
    $("hz-text").textContent = label;
    $("hz-live").replaceChildren(label);
  });
  speaker.beep(level, dir);
  const list = $("hlog");
  list.querySelector(".empty")?.remove();
  const pic = h("span", "hthumb none");
  const item = h("li", "", pic, h("span", "t", clock()), h("span", `lv lv-${level}`, `L${level}`),
    h("span", "what", label.replace(/^Mức \d+ · /, "")));
  list.prepend(item);
  while (list.children.length > 30) list.lastChild.remove();
  return { frame: f, label, pic, item, at: performance.now() };
}

function detHazard(f) {
  const pending = pendingHazard;
  pendingHazard = null;
  if (!f.sent || !f.hazard) return null;
  // VH gửi hazard trước det của cảnh báo ấy. det cũ vẫn chạy nếu không có hazard riêng.
  const same = pending && ["level", "dir", "kind"].every((k) => pending.frame[k] === f.hazard[k]);
  return same ? pending : renderHazard(f.hazard);
}

function onDet(f, bmp, alert) {
  const det = bmp ? { boxes: Array.isArray(f.boxes) ? f.boxes : [] } : null;
  paintFrame(bmp, { det });
  if (!alert || !bmp) return;
  const url = makeThumb(bmp, paintDet(det.boxes));
  if (!url) return;
  const pic = h("img", "hthumb");
  pic.src = url;
  pic.alt = alert.label;
  if (alert.item.isConnected) alert.pic.replaceWith(pic);
  if (!evidence.hazard || evidence.hazard.at <= alert.at) evidence.hazard = { url, at: alert.at, label: alert.label };
}

function isCapturedFrame(f) {
  // Trước L6, capture:true là vừa yêu cầu chụp, kể cả khi có JPEG VGA đi kèm.
  return f.capture === true && Object.hasOwn(CAPTURE_WIDTHS, f.capture_size) &&
    Number.isFinite(f.capture_ms) && f.capture_ms >= 0 && f.w > 0 && f.h > 0;
}

function onOcr(f, bmp) {
  const ocr = bmp && f.w > 0 && f.h > 0 ? {
    w: f.w, h: f.h, boxes: Array.isArray(f.boxes) ? f.boxes : [],
    target: Array.isArray(f.target) ? f.target : null,
  } : null;
  const received = isCapturedFrame(f);
  paintFrame(bmp, { ocr }, received ? "capture" : f.phase === "read" ? "turn" : "live");
  if (f.capture) {
    const url = makeThumb(bmp, ocr ? (ctx, R) => paintOcr(ctx, R, ocr) : undefined);
    if (url) evidence.ocr = { url, at: performance.now(), label: received ? "Ảnh OCR server đã nhận" : "Khung dùng để căn chữ" };
  }
}

// ---------------------------------------------------------------------------
// Trạng thái kết nối + kính
// ---------------------------------------------------------------------------

function setConn(state, text) {
  $("conn-dot").dataset.state = state;
  $("conn-text").textContent = text;
  $("banner").hidden = state !== "down";
  $("banner-text").textContent = state === "down" ? text : "";
  renderEmpty();
}

const glasses = { online: false, device: "", session: "" };

function setGlasses(online, device = "", sessionId = "") {
  const changed = glasses.online && online &&
    ((device && glasses.device && device !== glasses.device) ||
     (sessionId && glasses.session && sessionId !== glasses.session));
  if (changed) resetGlassesState();
  if (!online || changed) glasses.session = "";
  if (sessionId && online) glasses.session = sessionId;
  glasses.online = online;
  if (device) glasses.device = device;
  const el = $("glasses");
  el.dataset.state = online ? "on" : "off";
  el.querySelector(".dot").dataset.state = online ? "ok" : "off";
  $("glasses-text").textContent = online ? `Kính đã kết nối${device ? ` · ${device}` : ""}` : "Kính chưa kết nối";
  renderEmpty();
}

/** Chữ hướng dẫn khi chưa có hình: nói rõ đang thiếu mắt xích nào (server hay kính). */
function renderEmpty() {
  const msg = !session.ready
    ? "Chưa nối server. Kiểm tra Cài đặt."
    : !glasses.online
      ? "Kính chưa kết nối. Bật kính để bắt đầu."
      : "Kính đã kết nối. Bấm nút trên kính để gửi hình.";
  $("stage-empty-msg").textContent = msg;
  const hmsg = $("history-empty-msg");
  if (hmsg) {
    hmsg.textContent = !session.ready
      ? "Chưa nối server nên chưa có hội thoại. Kiểm tra Cài đặt."
      : !glasses.online
        ? "Kính chưa kết nối. Khi kính bật và bấm nút, từng lượt hội thoại hiện ở đây."
        : "Chưa có lượt nào. Bấm nút trên kính và nói.";
  }
}

// Trạng thái lượt hiện tại: id do KÍNH sinh (turn_start), trang chỉ quan sát.
const cur = { id: null, pressAt: 0, releaseAt: 0, firstAudio: false, said: 0, listening: false, tick: 0 };

let replyAudioTurn = null;
const replyDetail = () => timeline.el("reply").querySelector(".step-detail");

function clearReplyHint(detail) {
  if (detail.firstChild?.nodeType === 3) detail.firstChild.remove();
}

function firstAudio(turn, source) {
  if (turn !== cur.id || cur.firstAudio || !cur.releaseAt) return;
  cur.firstAudio = true;
  const label = `${source} · ${fmtMs(performance.now() - cur.releaseAt)}`;
  const detail = replyDetail();
  clearReplyHint(detail);
  const item = pill(label, true);
  item.title = "Từ lúc kính nhả nút tới lúc trang xem nhận khung";
  detail.append(item);
  history.latency(turn, label);
}

function observeMidTurn(id) {
  if (!id || id.startsWith("result-") || history.has(id)) return;
  history.startTurn(id, true);
  if (!cur.id) {
    Object.assign(cur, { id, pressAt: 0, releaseAt: 0, firstAudio: false, said: 0 });
    timeline.reset();
  }
}

function listening(on) {
  cur.listening = on;
  clearInterval(cur.tick);
  $("rec-badge").hidden = !on;
  $("stage").dataset.rec = on ? "1" : "0";
  if (!on) return;
  const update = () => {
    const secs = (performance.now() - cur.pressAt) / 1000;
    $("rec-time").textContent = `${fmtNum(secs)} s`;
    timeline.el("listen").querySelector(".ms").textContent = `${fmtNum(secs)} s`;
  };
  update();
  cur.tick = setInterval(update, 100);
}

function resetGlassesState() {
  pictureSession++;
  replyAudioTurn = null;
  resetLiveFrames();
  clearPov();
  evidence.ocr = evidence.hazard = null;
  listening(false);
  capture.clear();
  tasks.detach();
  history.detach();
  Object.assign(cur, { id: null, pressAt: 0, releaseAt: 0, firstAudio: false, said: 0 });
  timeline.reset();
  stats.clear();
  stats.render();
  for (const id of ["ocr-chip", "hz"]) $(id).hidden = true;
  $("hz-live").textContent = "";
  resetMode();
  speaker.stop();
}

// ---------------------------------------------------------------------------
// Phiên WebSocket xem
// ---------------------------------------------------------------------------

function wsUrl() {
  const b = settings.base.trim();
  const tail = "/v2/observe";
  if (/^wss?:\/\//i.test(b)) return b.replace(/\/+$/, "") + tail;
  if (/^https?:\/\//i.test(b)) return b.replace(/^http/i, "ws").replace(/\/+$/, "") + tail;
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  return `${scheme}://${location.host}${b.startsWith("/") ? b : `/${b}`}${tail}`;
}

let pendingFrame = null; // JPEG và det/ocr đi liền nhau trong một gói observer.
let pictureSeq = 0, pictureSession = 0, newestPov = 0;
let liveFrames = { busy: false, latest: null, evidence: null };

function resetLiveFrames() {
  pendingFrame = null;
  pendingHazard = null;
  liveFrames = { busy: false, latest: null, evidence: null };
}

function paintFrame(bmp, overlays, source = "live") {
  if (bmp) setPov(bmp, source, overlays);
  else setPov(null, "live", { det: null, ocr: null, missing: true });
}

async function drainFrames(queue) {
  queue.busy = true;
  try {
    while (queue === liveFrames && (queue.latest || queue.evidence)) {
      const frame = queue.evidence || queue.latest;
      if (queue.latest === frame) queue.latest = null;
      if (queue.evidence === frame) queue.evidence = null;
      const bmp = frame.bytes ? await decodeJpeg(frame.bytes) : null;
      if (queue !== liveFrames || frame.seq < newestPov || (frame.f.t === "ocr" && frame.turn !== cur.id)) {
        bmp?.close?.();
        continue;
      }
      newestPov = frame.seq;
      try {
        if (frame.f.t === "det") onDet(frame.f, bmp, frame.alert);
        else onOcr(frame.f, bmp);
      } catch (err) {
        if (bmp && pov.bmp !== bmp) bmp.close();
        console.warn("Không thể vẽ khung live", err);
      }
    }
  } finally {
    queue.busy = false;
  }
}

function enqueueFrame(f, bytes) {
  const frame = { f, bytes, turn: f.turn ?? cur.id, seq: ++pictureSeq, alert: f.t === "det" ? detHazard(f) : null };
  liveFrames.latest = frame;
  // Giữ thêm một khung có sự kiện nếu hình thường mới hơn tới lúc decoder bận.
  if (f.capture || f.sent) liveFrames.evidence = frame;
  if (!liveFrames.busy) void drainFrames(liveFrames);
}

const session = {
  ws: null, ready: false, retry: 0, retryTimer: null, pingTimer: null, stopped: false, watch: "",
  get open() { return this.ws?.readyState === WebSocket.OPEN; },

  connect() {
    clearTimeout(this.retryTimer);
    this.stopped = false;
    this.watch = "";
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
      const hello = { t: "hello", token: settings.token }; // token rỗng: proxy gắn token cấu hình sẵn
      const device = settings.device || serverDevice;
      if (device) hello.device = device;
      ws.send(JSON.stringify(hello));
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
    setGlasses(false);
    resetGlassesState();
    try { ws?.close(1000); } catch { /* đã đóng */ }
  },

  onClose(code) {
    clearInterval(this.pingTimer);
    this.ready = false;
    this.ws = null;
    setGlasses(false);
    resetGlassesState();
    if (this.stopped || this.watch === "*") return;
    if (code === 4401) return setConn("down", "Token sai hoặc thiếu (4401). Mở Cài đặt để nhập token");
    if (code === 4400) return setConn("down", "Server từ chối khung hello (4400)");
    // Lùi dần 0,5 -> 8 s, nhiễu ±20%.
    const wait = Math.min(8000, 500 * 2 ** this.retry++) * (0.8 + Math.random() * 0.4);
    const reason = code === 1009 ? "Gói dữ liệu quá cỡ (1009)" : `Mất kết nối (${code})`;
    setConn("down", `${reason}. Thử lại sau ${fmtNum(wait / 1000)} s`);
    this.retryTimer = setTimeout(() => this.connect(), wait);
  },

  sendJson(obj) {
    if (this.open) this.ws.send(JSON.stringify(obj));
  },

  onBinary(buf) {
    if (this.watch === "*") return;
    pendingFrame = null;
    if (buf.length < 2) return;
    switch (buf[0]) {
      case 0x01: { // Giữ id ngay lúc nhận vì giải mã có thể kéo dài qua lượt sau.
        const id = cur.id, deviceSession = pictureSession, seq = ++pictureSeq;
        decodeJpeg(buf.subarray(1)).then((bmp) => {
          if (!bmp) return;
          if (deviceSession !== pictureSession) { bmp.close(); return; }
          try {
            history.photo(id, makeThumb(bmp));
            if (seq >= newestPov && id === cur.id) {
              newestPov = seq;
              setPov(bmp, "turn");
            }
          } finally {
            if (pov.bmp !== bmp) bmp.close();
          }
        }).catch((err) => console.warn("Không thể vẽ ảnh lượt", err));
        break;
      }
      case 0x04:
        pendingFrame = buf.subarray(1);
        break;
      case 0x02: // tiếng server trả về kính
        if (replyAudioTurn) firstAudio(replyAudioTurn, "Gói âm đầu");
        speaker.push(buf.subarray(1));
        if (settings.sound && $("note").hidden && media.ctx?.state === "suspended") setNote("Chạm vào trang một lần để bật âm thanh.");
        break;
      default: break;
    }
  },

  onText(raw) {
    let f;
    try { f = JSON.parse(raw); } catch { pendingFrame = null; return; }
    if (this.watch === "*" && f.t !== "hello_ok") return;
    const frame = pendingFrame;
    pendingFrame = null;
    switch (f.t) {
      case "hello_ok":
        this.watch = f.watch || "";
        if (this.watch === "*") {
          this.ready = false;
          setConn("down", "Chọn mã kính trong Cài đặt để bắt đầu xem");
          this.ws?.close(1000);
          break;
        }
        this.ready = true;
        this.retry = 0;
        setConn("ok", "Đã nối server · đang xem");
        setGlasses(!!f.glasses, this.watch);
        clearInterval(this.pingTimer);
        this.pingTimer = setInterval(() => this.sendJson({ t: "ping" }), PING_MS);
        break;
      case "glasses":
        // Khung offline của phiên đã bị thay không được ngắt phiên mới.
        if (!f.online && f.session && glasses.session && f.session !== glasses.session) break;
        setGlasses(!!f.online, f.device, f.session);
        if (!f.online) { resetGlassesState(); renderSource(); }
        break;
      case "turn_start": { // kính vừa bấm nút
        speaker.stop();
        ocrChip(null);
        if (pov.ocr) setPov(null, pov.src, { ocr: null });
        replyAudioTurn = null;
        capture.clear();
        Object.assign(cur, { id: f.turn, pressAt: performance.now(), releaseAt: 0, firstAudio: false, said: 0 });
        timeline.reset();
        timeline.set("listen", "active", "Kính đang nghe người dùng…");
        history.startTurn(f.turn);
        listening(true);
        break;
      }
      case "turn_end":
        if (f.turn !== cur.id) break;
        listening(false);
        cur.releaseAt = performance.now();
        timeline.set("listen", "done", `Đã nghe ${fmtNum((cur.releaseAt - cur.pressAt) / 1000)} s`, "");
        timeline.set("stt", "active", "Server đang nhận dạng…");
        break;
      case "trace":
        observeMidTurn(f.turn);
        if (f.intent === "nav_start" && typeof f.params?.destination === "string") {
          navDestination = f.params.destination;
          navInstruction = "";
          renderNavigation();
        }
        history.trace(f);
        tasks.trace(f);
        if (f.turn === cur.id) showTrace(f);
        break;
      case "say":
        f.text = displaySpeech(f.text || "");
        navigationSpeech(f.text);
        history.say(f.turn, f.text);
        tasks.say(f.turn, f.text);
        // Chỉ câu của chính lượt này (trước reply_end); câu live sau đó chỉ vào lịch sử.
        if (f.turn === cur.id && f.text && timeline.el("reply").dataset.state !== "done") {
          const d = replyDetail();
          clearReplyHint(d);
          cur.said += 1;
          if (cur.said <= 2) d.append(h("span", "quote", `“${f.text}” `));
          else { // câu đọc dài (OCR): timeline chỉ giữ 2 câu đầu, phần còn lại xem ở lịch sử
            let more = d.querySelector(".more");
            if (!more) d.append((more = h("span", "pill more", "")));
            more.textContent = `+${cur.said - 2} câu nữa (xem lịch sử)`;
          }
        }
        break;
      case "reply_end":
        history.endTurn(f.turn);
        tasks.replyEnd(f.turn);
        if (f.turn === replyAudioTurn) replyAudioTurn = null;
        if (f.turn === cur.id) {
          const detail = replyDetail();
          clearReplyHint(detail);
          if (!detail.firstChild) detail.textContent = "Đã kết thúc phần trả lời";
          timeline.el("reply").dataset.state = "done";
        }
        break;
      case "det":
      case "ocr": {
        if (f.t === "det") ocrChip(null); // hình đã sang khung đi đường / tìm đồ: chip đọc chữ không còn đúng
        if (f.t === "ocr") {
          if (f.turn && f.turn !== cur.id) break;
          if (isCapturedFrame(f)) {
            capture.received(f);
            ocrChip("ocr_captured");
          } else if (f.phase === "hold" || f.capture || capture.since !== null) {
            if (f.capture && capture.since === null) capture.start();
            ocrChip("ocr_hold");
          } else if (f.phase === "read") {
            ocrChip("ocr_read");
          } else {
            const guidance = f.guidance || f.cue;
            if (Object.hasOwn(CUE_VI, guidance)) ocrChip(guidance);
            else if (f.phase === "align") ocrChip("ocr_start");
          }
        }
        if (frame && f.phase !== "read" && !isCapturedFrame(f)) stats.onResult();
        enqueueFrame(f, frame);
        break;
      }
      case "mode": showMode(f); break;
      case "cam": stats.start(f); break;
      case "end":
        ocrChip(null);
        resetLiveFrames();
        if (pov.src === "live") paintFrame(null, {});
        capture.end();
        stats.clear();
        stats.render();
        showMode({ ...modeFrame, obstacle: false, ocr: false, find: false });
        break;
      case "call_state":
        if (f.state === "active") replyAudioTurn = null;
        showCall(f);
        break;
      case "capture":
        ocrChip("ocr_hold");
        capture.start(typeof f.size === "string" ? f.size : "");
        break;
      case "cue":
        if (f.id === "hold_still" && $("ocr-text").textContent === CUE_VI.ocr_hold[0]) break;
        if (/^(?:look_|move_|hold_still$|ocr_start$)/.test(f.id) && Object.hasOwn(CUE_VI, f.id)) ocrChip(f.id);
        break;
      case "reply": {
        observeMidTurn(f.turn);
        if (f.live === "ocr" && f.intent === "ocr") {
          ocrChip(f.audio || f.cues?.includes("ocr_start") ? "ocr_start" : "ocr_hold");
        }
        tasks.link(f);
        if (f.turn === cur.id && timeline.el("reply").dataset.state === "wait") {
          timeline.set("reply", "active", "Kính đang nhận lời đáp…");
        }
        replyAudioTurn = f.audio && f.turn === cur.id ? f.turn : null;
        const cueIds = Array.isArray(f.cues) ? f.cues : [];
        if (f.turn === cur.id && cueIds.length) {
          firstAudio(f.turn, "Clip");
          replyDetail().append(pill(cueIds.map((id) => CUE_VI[id]?.[0] || id).join(" · ")));
        }
        break;
      }
      case "hazard": pendingHazard = renderHazard(f); break;
      case "pong": break;
      case "error": {
        const note = errorText(f.code);
        setNote(note, 4000);
        if (cur.id && timeline.el("reply").dataset.state !== "done") {
          history.endTurn(cur.id);
          listening(false);
          replyAudioTurn = null;
          cur.id = null;
          timeline.set("reply", "done", note);
        }
        break;
      }
      default: break;
    }
  },
};

// ---------------------------------------------------------------------------
// Gắn sự kiện
// ---------------------------------------------------------------------------

// Chạm lần đầu mở khoá âm thanh (trình duyệt chặn phát tự động trước cử chỉ).
document.addEventListener("pointerdown", () => {
  if (!settings.sound) return;
  audioCtx().resume().then(() => $("note").textContent.startsWith("Chạm vào trang") && setNote("")).catch(() => {});
}, { passive: true });

$("btn-sound").addEventListener("click", () => {
  settings.sound = !settings.sound;
  saveSettings();
  if (!settings.sound) speaker.stop();
  renderSound();
});

const dlg = $("dlg-settings");
document.querySelectorAll("[data-close]").forEach((b) => b.addEventListener("click", () => b.closest("dialog").close()));
$("btn-settings").addEventListener("click", () => {
  $("set-base").value = settings.base;
  $("set-token").value = settings.token;
  $("set-device").value = settings.device;
  $("set-device").placeholder = serverDevice ? `để trống = ${serverDevice}` : "nhập mã kính cần xem";
  dlg.showModal();
});
$("set-save").addEventListener("click", () => {
  settings.base = $("set-base").value.trim().replace(/\/+$/, "") || DEFAULTS.base;
  settings.token = $("set-token").value.trim();
  settings.device = $("set-device").value.trim();
  saveSettings();
  session.close();
  clearPov();
  session.connect();
});

// ---------------------------------------------------------------------------
// Khởi động
// ---------------------------------------------------------------------------

renderSound();
renderSource();
renderEmpty();
fetch("config.json", { cache: "no-store" })
  .then((r) => (r.ok ? r.json() : {}))
  .then((c) => { serverDevice = typeof c.device === "string" ? c.device : ""; })
  .catch(() => {}) // mở bằng file:// hoặc server cũ: dùng giá trị nhập ở Cài đặt
  .finally(() => { session.connect(); phoneMirror.probe(); });
