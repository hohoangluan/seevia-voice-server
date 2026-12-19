const assert = require("node:assert/strict");
const { test } = require("node:test");
const { boot } = require("./dom.cjs");

function text(b, id) { return b.$(id).textContent.trim(); }
function jpeg(b, type, id, extra) { b.bin({ binary: type, sha: id, size: [640, 480] }, extra); }

test("U1/L6: hiện lệnh chụp và cue kể cả khi thiếu khung căn chữ", async () => {
  const b = boot("app");
  jpeg(b, 4, "preview");
  b.json({ t: "ocr", w: 320, h: 240, boxes: [[2, 4, 10, 12]], capture: true, cue: "hold_still" });
  await b.flush();
  assert.match(text(b, "capture-text"), /Đang chờ ảnh nét/);
  assert.equal(text(b, "ocr-text"), "Giữ yên → chụp");
  const cue = b.$("ocr-text").firstChild;
  b.json({ t: "cue", id: "hold_still" });
  assert.equal(b.$("ocr-text").firstChild, cue);
  assert.match(b.run("evidence.ocr.label"), /Khung dùng để căn chữ/);
  assert.equal(text(b, "stat-size"), "640×480");
  b.json({ t: "end" });
  assert.match(text(b, "capture-text"), /Đã kết thúc yêu cầu ảnh/);
  for (const [size, dims] of [["svga", "800×600"], ["xga", "1024×768"], ["sxga", "1280×960"], ["uxga", "1600×1200"]]) {
    const oneshot = boot("app");
    oneshot.json({ t: "capture", size });
    oneshot.json({ t: "cue", id: "hold_still" });
    assert.match(text(oneshot, "capture-text"), new RegExp(`Đang chờ ảnh nét.*${size.toUpperCase()}.*${dims}`));
    assert.equal(text(oneshot, "ocr-text"), "Giữ yên → chụp");
    await oneshot.advance(1510);
    assert.match(text(oneshot, "capture-time"), /1,5 s/);
  }
});

test("U4/L7: ghép kết quả theo mã yêu cầu và giữ nguyên các câu cùng lượt", () => {
  const b = boot("app");
  function trace(turn, intent, request_id, pending) {
    b.json({ t: "turn_start", turn });
    b.json({ t: "trace", turn, lane: "D", intent, request_id, pending });
  }
  function say(turn, content) { b.json({ t: "say", turn, text: content }); }
  function end(turn) { b.json({ t: "reply_end", turn }); }
  const task = (id) => b.$("ph-tasks").querySelectorAll(".task").find((x) => x.textContent.includes(id));

  trace("one", "music_stop", "m1");
  end("one");
  assert.match(task("Dừng nhạc").textContent, /Đã nhận ý định/);
  const musicCard = task("Dừng nhạc");
  trace("two", "nav_start", "n1");
  assert.equal(task("Dừng nhạc"), musicCard);
  end("two");
  say("result-n1", "Điện thoại vẫn đang làm, có kết quả mình sẽ báo.");
  end("result-n1");
  assert.match(task("Chỉ đường").textContent, /Đang làm/);
  assert.doesNotMatch(task("Dừng nhạc").textContent, /Điện thoại vẫn đang làm|Xong/);
  say("result-n1.1", "Đã gửi chỉ đường đi bộ sang Google Maps trên điện thoại.");
  say("result-n1.1", "Điện thoại sẽ đọc hướng dẫn.");
  end("result-n1.1");
  assert.match(task("Chỉ đường").textContent, /Xong.*Đã bắt đầu dẫn đường.*Điện thoại sẽ đọc/s);
  assert.doesNotMatch(task("Chỉ đường").textContent, /Google Maps/);
  say("result-msg-7", "Mẹ nhắn: Đã dừng phát nhạc.");
  end("result-msg-7");
  assert.doesNotMatch(task("Dừng nhạc").textContent, /Đã dừng phát nhạc|Xong/);
  assert.equal(task("Tin nhắn đến"), undefined);
  assert.match(b.$("history").textContent, /Tin nhắn đến.*Mẹ nhắn/s);
  say("result-unknown", "Âm lượng hiện ở mức 40 phần trăm.");
  say("result-unknown", "Đã chỉnh trên điện thoại.");
  end("result-unknown");
  assert.match(task("Kết quả từ điện thoại").textContent, /Âm lượng hiện ở mức 40 phần trăm.*Đã chỉnh/s);
  assert.doesNotMatch(task("Dừng nhạc").textContent, /Âm lượng hiện|Xong/);
  say("one", "Đã dừng phát nhạc.");
  end("one");
  assert.match(task("Dừng nhạc").textContent, /Xong.*Đã dừng phát nhạc/s);

  trace("ask", "contact_call", null, "Gọi Mẹ phải không?");
  trace("cancel", "contact_call");
  say("cancel", "Đã huỷ.");
  end("cancel");
  assert.match(task("Gọi điện").textContent, /Đã huỷ/);
});

test("OCR ghép khung đích và giữ lời hướng dẫn giữa các cue, đọc thẳng thì giữ ảnh lượt", async () => {
  const b = boot("app");
  b.json({ t: "turn_start", turn: "live" });
  const box = [0, 115, 184, 142], target = [12.8, 9.6, 627.2, 470.4];
  const frame = { t: "ocr", phase: "align", w: 640, h: 480, boxes: [box], target };
  jpeg(b, 4, "align");
  b.json({ ...frame, guidance: "look_left", cue: null });
  await b.flush();
  assert.equal(text(b, "ocr-text"), "Quay sang trái");
  assert.equal(b.$("ocr-target-key").hidden, false);
  assert.deepEqual(JSON.parse(b.run("JSON.stringify(pov.ocr.target)")), target);

  jpeg(b, 4, "hold");
  b.json({ ...frame, phase: "hold", guidance: null, cue: null });
  await b.flush();
  assert.equal(text(b, "ocr-text"), "Giữ yên → chụp");
  b.json({ t: "end" });
  assert.ok(b.$("ocr-chip").hidden);

  b.json({ t: "turn_start", turn: "read" });
  jpeg(b, 4, "direct");
  b.json({ t: "ocr", phase: "read", turn: "read", w: 640, h: 480, boxes: [box] });
  await b.flush();
  assert.equal(b.run("pov.src"), "turn");
  assert.deepEqual(JSON.parse(b.run("JSON.stringify(pov.ocr.boxes)")), [box]);
  assert.equal(text(b, "ocr-text"), "Đọc từ ảnh lúc bấm nút");
  assert.ok(b.$("ocr-target-key").hidden);
});

test("Dẫn đường hiện bước kế tiếp và khoảng cách, có dự phòng từ lời nói", () => {
  const b = boot("app");
  b.json({ t: "mode", navigating: true, navigation: { status: "guiding", destination: "Bưu điện",
    next_instruction: "Rẽ phải", distance_m: 18 } });
  assert.equal(text(b, "nav-destination"), "Đến Bưu điện");
  assert.equal(text(b, "nav-instruction"), "Rẽ phải · 18 m");
  b.json({ t: "mode", navigating: false, navigation: { status: "arrived", destination: "Bưu điện" } });
  assert.equal(text(b, "nav-instruction"), "Đã tới nơi");
  b.json({ t: "mode", navigating: false, navigation: null });
  assert.ok(b.$("nav-status").hidden);

  b.json({ t: "trace", turn: "walk", lane: "D", intent: "nav_start", params: { destination: "Chợ Bến Thành" } });
  b.json({ t: "mode", navigating: true });
  b.json({ t: "say", turn: "navigation", text: "Khoảng 20 mét nữa rẽ trái vào Lê Lợi." });
  assert.equal(text(b, "nav-destination"), "Đến Chợ Bến Thành");
  assert.equal(text(b, "nav-instruction"), "Khoảng 20 mét nữa rẽ trái vào Lê Lợi.");
});

test("U3/L8: nghe, cúp và gửi mic cuộc gọi theo id mới nhất", async () => {
  const b = boot("client");
  b.json({ t: "hello_ok", session: "s" });
  b.json({ t: "call_state", call: "in", peer: "Mẹ", state: "ringing_in" });
  assert.equal(text(b, "ptt-text"), "Nghe máy");
  await b.run("pressStart(); pressEnd()");
  assert.deepEqual(b.sent.at(-1), { t: "call_answer", call: "in" });
  b.json({ t: "call_state", call: "in", state: "ended", reason: "missed" });
  assert.match(text(b, "call-status"), /Mẹ.*Cuộc gọi nhỡ/);

  b.json({ t: "call_state", call: "local-1", peer: "Bố", state: "ringing_out" });
  await b.run("pressStart(); pressEnd()");
  assert.deepEqual(b.sent.at(-1), { t: "call_hangup", call: "local-1" });
  b.bin({ binary: 2, bytes: 256 });
  b.json({ t: "call_state", call: "ab-2", peer: "Bố", state: "active" });
  assert.equal(b.sounds.stops, 1);
  b.json({ t: "call_state", call: "local-1", state: "ended", reason: "app_hangup" });
  assert.equal(text(b, "ptt-text"), "Cúp máy");
  b.run("media.mic = {}; media.graphReady = true; routeMic(new Float32Array(1515).fill(0.25))");
  assert.equal(b.sent.at(-1).type, 5);
  assert.equal(b.sent.at(-1).bytes, 256);
  b.bin({ binary: 2, bytes: 256 });
  assert.ok(b.sounds.starts.at(-1) - b.now.ms / 1000 <= 0.025);
  await b.run("pressStart(); pressEnd()");
  assert.deepEqual(b.sent.at(-1), { t: "call_hangup", call: "ab-2" });
  b.json({ t: "call_state", call: "ab-2", state: "ended", reason: "glasses_hangup" });
  assert.equal(text(b, "ptt-text"), "Giữ để nói");
  const n = b.sent.length;
  b.run("routeMic(new Float32Array(1515))");
  assert.equal(b.sent.length, n);
  assert.equal(b.sent.some((f) => f.t === "turn_start" || f.type === 3), false);
});

test("U3: cuộc gọi đứng riêng và cuộc gọi nhỡ không biến thành Xong", () => {
  const b = boot("app");
  b.json({ t: "turn_start", turn: "other" });
  b.json({ t: "trace", turn: "other", lane: "D", intent: "contact_call" });
  const task = b.$("ph-tasks").firstElementChild;
  b.json({ t: "call_state", call: "local-xyz", peer: "Mẹ", state: "ringing_in" });
  assert.match(text(b, "ph-call"), /Mẹ.*Cuộc gọi đến/);
  assert.match(text(b, "call-who"), /Cuộc gọi đến/);
  b.json({ t: "call_state", call: "local-xyz", state: "ended", reason: "missed" });
  assert.match(text(b, "ph-call"), /Mẹ.*Cuộc gọi nhỡ/);
  b.json({ t: "call_state", call: "local-2", peer: "Bố", state: "ringing_out" });
  b.json({ t: "call_state", call: "real", state: "active" });
  b.json({ t: "call_state", call: "local-xyz", state: "ended", reason: "missed" });
  assert.match(text(b, "ph-call"), /Bố.*Đang gọi/);
  assert.equal(b.$("ph-tasks").firstElementChild, task);
  assert.doesNotMatch(text(b, "ph-call"), /Xong/);
});

test("U11: 25 giây mic dùng các khối ADPCM trọn vẹn trong ngân sách firmware", async () => {
  const b = boot("client");
  b.json({ t: "hello_ok", session: "s" });
  b.run("media.mic = {}; media.graphReady = true;");
  await b.run("pressStart()");
  b.run(`for (let i = 0; i < 250; i++) {
    const pcm = Float32Array.from({ length: 4800 }, (_, j) => 0.35 * Math.sin(2 * Math.PI * 440 * (i * 4800 + j) / 48000));
    routeMic(pcm);
  }`);
  b.run("pressEnd()");
  const frames = b.sent.filter((f) => f.type === 3);
  assert.ok(frames.length > 200);
  assert.ok(frames.every((f) => f.bytes % 256 === 0));
  const bytes = frames.reduce((n, f) => n + f.bytes, 0);
  assert.equal(bytes, Math.ceil(25 * 16000 / 505) * 256);
  assert.ok(bytes < Math.floor(30 * 16000 / 505 * 256));
  b.run(`const encFixture = new AdpcmEncoder();
    const pcmFixture = Int16Array.from({ length: 810 }, (_, i) => 11000 * Math.sin(2 * Math.PI * 440 * i / 16000));
    const encA = encFixture.push(pcmFixture.subarray(0, 501));
    const encB = encFixture.push(pcmFixture.subarray(501), true);
    const decFixture = decodeBlocks(encB);
  `);
  assert.equal(b.run("encA.length"), 0);
  assert.equal(b.run("encB.length"), 512);
  assert.equal(b.run("decFixture[505]"), b.run("pcmFixture[505] / 32768"));
  assert.ok(b.run("Math.sqrt(pcmFixture.reduce((sum, v, i) => sum + (v / 32768 - decFixture[i]) ** 2, 0) / pcmFixture.length)") < 0.04);
  const n = b.sent.length;
  await b.run("pressStart()");
  b.run("pressEnd()");
  assert.deepEqual(b.sent.slice(n).map((f) => f.t), ["turn_start", "turn_end"]);
});

test("U5: ảnh lượt giải mã ngược thứ tự chỉ về đúng lượt và không kéo lùi POV", async () => {
  const b = boot("app");
  for (const [id, defer] of [["a", true], ["b", false]]) {
    b.json({ t: "turn_start", turn: id });
    jpeg(b, 1, id, { defer });
    b.json({ t: "trace", turn: id, transcript: id, intent: "describe", lane: "A" });
  }
  await b.flush();
  b.decode.deferred.shift()();
  await b.flush();
  assert.equal(b.$("overlay").ctx.drawn, "b");
  const thumbs = b.$("history").querySelectorAll(".thumb img");
  assert.deepEqual(thumbs.map((el) => el.src.split(",").at(-1)), ["a", "b"]);
  assert.equal(b.decode.closed, 1);
});

test("U5/V4: backlog live có giới hạn, khung thiếu/hỏng không ghép box và phiên cũ không vẽ", async () => {
  const b = boot("app");
  b.json({ t: "hello_ok", glasses: true });
  const det = { t: "det", w: 640, h: 480, boxes: [{ box: [0.2, 0.3, 0.4, 0.5] }] };
  jpeg(b, 4, "blocked", { defer: true });
  b.json(det);
  for (let i = 0; i < 1000; i++) {
    jpeg(b, 4, "image-" + i);
    b.json(det);
  }
  await b.flush();
  assert.equal(b.decode.started, 1);
  b.decode.deferred.shift()();
  await b.flush();
  assert.equal(b.decode.started, 2);
  assert.equal(b.decode.closed, 1);
  assert.equal(b.$("overlay").ctx.drawn, "image-999");

  const ocr = { t: "ocr", w: 320, h: 240, boxes: [[2, 4, 10, 12]] };
  jpeg(b, 4, "broken", { fail: true });
  b.json(ocr);
  await b.flush();
  assert.ok(b.run("!pov.det && !pov.ocr"));
  assert.match(text(b, "stat-src"), /khung live mới/);
  jpeg(b, 4, "unpaired");
  b.json({ t: "pong" });
  b.json(ocr);
  await b.flush();
  assert.ok(b.run("!pov.ocr"));
  const n = b.decode.closed;
  jpeg(b, 4, "old-session", { defer: true });
  b.json(det);
  b.json({ t: "glasses", online: false, device: "demo", session: "gone" });
  b.decode.deferred.shift()();
  await b.flush();
  assert.ok(b.decode.closed > n);
  assert.notEqual(b.$("overlay").ctx.drawn, "old-session");
  assert.ok(b.run("!pov.det && !pov.ocr"));
});

test("U6/V2: hazard đứng riêng, det bổ sung ảnh và không bíp hai lần", async () => {
  const b = boot("app");
  const alarm = { level: 3, dir: "right", kind: "car" };
  b.json({ t: "hazard", ...alarm });
  assert.equal(b.sounds.beeps, 3);
  assert.match(text(b, "hz-live"), /Mức 3.*bên phải/);
  assert.equal(b.$("hlog").children.length, 1);
  jpeg(b, 4, "hit");
  b.json({ t: "det", sent: true, hazard: alarm, boxes: [] });
  await b.flush();
  assert.equal(b.sounds.beeps, 3);
  assert.equal(b.$("hlog").children.length, 1);
  assert.match(b.$("hlog").querySelector("img").src, /hit/);
  b.json({ t: "det", sent: false, hazard: alarm });
  assert.equal(b.sounds.beeps, 3);
  b.json({ t: "det", sent: true, hazard: alarm });
  assert.equal(b.sounds.beeps, 6);

  const client = boot("client");
  client.json({ t: "hazard", ...alarm });
  assert.equal(client.sounds.beeps, 3);
  assert.match(text(client, "hazard-status"), /Mức 3.*ô tô.*bên phải/);
});

test("Cảnh báo 0x05 cắt lời, thay clip cũ và đợi nhả nút", async () => {
  const client = boot("client");
  const audio = (kind) => client.run(`session.onBinary(Uint8Array.of(${kind}, ...new Uint8Array(256)))`);
  client.json({ t: "reply", turn: "r1", audio: {} });
  audio(2);
  assert.equal(client.sounds.starts.length, 1);
  audio(5);
  assert.equal(client.sounds.stops, 1);
  assert.equal(client.sounds.starts[1], client.now.ms / 1000);
  audio(2); // Khối còn tới của câu vừa bị ngắt.
  assert.equal(client.sounds.starts.length, 2);
  audio(5);
  assert.equal(client.sounds.stops, 2);
  client.json({ t: "reply_end", turn: "r1" });
  client.run("held = true");
  audio(5);
  audio(5);
  assert.equal(client.sounds.starts.length, 3);
  client.run("pressEnd()");
  assert.equal(client.sounds.starts.length, 4);
  await client.advance(100);
  assert.deepEqual(client.sent.filter((f) => f.t === "played"), [{ t: "played", turn: "r1", aborted: true }]);

  const observer = boot("app");
  observer.run("session.onBinary(Uint8Array.of(5, ...new Uint8Array(256)))");
  jpeg(observer, 4, "alert");
  observer.json({ t: "det", sent: true, hazard: { level: 3, dir: "center", kind: "car" }, boxes: [] });
  await observer.flush();
  assert.equal(observer.$("hlog").children.length, 1);
  assert.match(observer.$("hlog").querySelector("img").src, /alert/);
});

test("U7: cam, mode và end giữ vòng đời live cùng các cờ điện thoại", async () => {
  const b = boot("app");
  b.json({ t: "mode", obstacle: true, music: true, navigating: true });
  b.json({ t: "cam", size: "qvga", fps: 8, quality: 15 });
  assert.match(text(b, "stat-fps"), /QVGA.*8 fps.*15.*Chờ khung/);
  jpeg(b, 4, "live");
  b.json({ t: "det", boxes: [] });
  await b.flush();
  assert.match(text(b, "stat-fps"), /server xử lý/);
  b.json({ t: "end" });
  const on = (name) => b.document.querySelector(`.mode[data-mode="${name}"]`).dataset.on;
  assert.equal(on("obstacle"), "0");
  assert.equal(on("music"), "1");
  assert.equal(on("nav"), "1");
  assert.equal(text(b, "stat-fps"), "live: tắt");
  assert.ok(b.run("!pov.det && !pov.ocr"));

  const c = boot("client");
  c.run('cur.id = "ocr"');
  c.json({ t: "reply", turn: "ocr", live: "ocr" });
  c.json({ t: "reply_end", turn: "ocr" });
  c.json({ t: "cam", size: "vga", fps: 5, quality: 12 });
  assert.match(text(c, "status"), /Đọc chữ trực tiếp/i);
  assert.match(text(c, "live-badge"), /camera đang tắt/);
  c.json({ t: "end" });
  assert.equal(c.$("live-badge").hidden, true);
  assert.equal(text(c, "status"), "Sẵn sàng.");
});

test("U8/L10: đầu âm có clip và gói ADPCM chỉ đo trong phạm vi reply", async () => {
  const b = boot("app");
  const start = (turn) => {
    b.json({ t: "turn_start", turn });
    b.json({ t: "turn_end", turn });
    b.json({ t: "trace", turn, lane: "A", transcript: "chào" });
  };
  const count = () => b.$("history").querySelectorAll(".lat").length;
  const timeline = () => b.document.querySelector('.step[data-step="reply"]').textContent;
  const audio = () => b.bin({ binary: 2, bytes: 256 });
  start("clip");
  audio();
  assert.equal(count(), 0);
  await b.advance(250);
  b.json({ t: "reply", turn: "clip", audio: null, cues: ["nav_alert_on"] });
  assert.equal(count(), 1);
  assert.match(timeline(), /Clip.*249 ms/);
  b.json({ t: "reply_end", turn: "clip" });
  audio();
  assert.equal(count(), 1);
  assert.doesNotMatch(timeline(), /Đang tạo giọng nói/);
  assert.match(timeline(), /Clip/);
  start("voice");
  b.json({ t: "reply", turn: "result-other", audio: { sample_rate: 16000 } });
  audio();
  b.json({ t: "reply_end", turn: "result-other" });
  assert.equal(count(), 1);
  b.json({ t: "reply", turn: "voice", audio: { sample_rate: 16000 } });
  audio();
  b.json({ t: "say", turn: "voice", text: "Chào." });
  b.json({ t: "reply_end", turn: "voice" });
  assert.match(timeline(), /Gói âm đầu.*Chào|Chào.*Gói âm đầu/);
  assert.equal(count(), 2);
  start("empty");
  b.json({ t: "reply", turn: "empty", audio: null, cues: [] });
  b.json({ t: "reply_end", turn: "empty" });
  audio();
  assert.doesNotMatch(timeline(), /Đang tạo giọng nói/);
  assert.equal(count(), 2);

  const c = boot("client");
  c.json({ t: "hello_ok", session: "s" });
  c.run('Object.assign(cur, {id: "my", releaseAt: 1}); setStatus("Đã gửi")');
  c.bin({ binary: 2, bytes: 256 });
  assert.equal(text(c, "status"), "Đã gửi");
  c.json({ t: "reply", turn: "other", audio: { sample_rate: 16000 } });
  c.bin({ binary: 2, bytes: 256 });
  assert.equal(text(c, "status"), "Đã gửi");
  c.json({ t: "reply", turn: "my", audio: { sample_rate: 16000 } });
  c.bin({ binary: 2, bytes: 256 });
  assert.match(text(c, "status"), /Kính đang trả lời/);
});

test("U9: quá cỡ và lỗi liên tiếp giải phóng nút, hiện thông báo đúng hạn", async () => {
  const b = boot("client");
  b.json({ t: "hello_ok", session: "demo" });
  b.run("media.mic = {}; media.graphReady = true;");
  await b.run("pressStart()");
  const turn = b.sent.findLast((f) => f.t === "turn_start").turn;
  b.json({ t: "error", code: "too_large" });
  assert.equal(b.run("rec.active"), false);
  assert.match(text(b, "status"), /quá cỡ.*too_large/i);
  assert.equal(b.sent.findLast((f) => f.t === "cancel")?.turn, turn);
  await b.advance(2001);
  b.json({ t: "error", code: "rate_limited" });
  await b.advance(4501);
  assert.equal(b.$("note").hidden, false);
  assert.match(text(b, "note"), /rate_limited/);
  b.bin({ binary: 2, bytes: 256 });
  b.run("session.ws.onclose({ code: 1009 })");
  assert.match(text(b, "conn-text"), /1009.*quá cỡ|quá cỡ.*1009/i);
  assert.ok(b.sounds.stops > 0);
  assert.equal(b.run("cur.id"), null);
  assert.equal(b.$("live-badge").hidden, true);
});

test("U2: kiểm cỡ crop và byte trước khi gửi capture, kể cả khi chưa có cam", async () => {
  const b = boot("client");
  b.json({ t: "hello_ok", session: "s" });
  async function capture(size) {
    await b.advance(b.now.ms + b.run("CAPTURE_GAP_MS"));
    return b.run(`liveTx.capture("${size}")`);
  }
  const drawn = [];
  let jpegBytes = 4096;
  const make = b.document.createElement;
  b.document.createElement = (tag) => {
    const el = make(tag);
    if (tag === "canvas") el.toBlob = (cb) => {
      drawn.push([el.width, el.height]);
      cb(new Blob([Buffer.alloc(jpegBytes)]));
    };
    return el;
  };
  await capture("xga");
  assert.match(text(b, "capture-client"), /XGA.*1024×768.*camera đang tắt/i);
  b.run('media.cam = {}; $("video").videoWidth = 1920; $("video").videoHeight = 720');
  await capture("uxga");
  assert.match(text(b, "capture-client"), /UXGA.*đã gửi 1600×1200.*camera chỉ có 960×720, đã phóng lên/i);
  assert.deepEqual(drawn, [[1600, 1200]]);
  assert.equal(b.sent.at(-1).type, 4);
  await capture("xga");
  assert.equal(b.sent.at(-1).type, 4);
  assert.match(text(b, "capture-client"), /XGA.*đã gửi.*960×720/i);

  b.run('$("video").videoWidth = 1600; $("video").videoHeight = 1200');
  jpegBytes = 310 * 1024;
  await capture("uxga");
  assert.match(text(b, "capture-client"), /UXGA.*vượt.*290 KiB/i);
  assert.equal(b.sent.filter((f) => f.type === 4).length, 2);
  jpegBytes = 4096;
  for (const size of ["xga", "sxga", "uxga"]) await capture(size);
  assert.deepEqual(drawn.slice(-3), [[1024, 768], [1280, 960], [1600, 1200]]);
  assert.equal(b.sent.filter((f) => f.type === 4).length, 5);
});

test("U2: encode/đọc JPEG trễ sau end hoặc đổi socket không gửi tiếp", async () => {
  const b = boot("client");
  b.json({ t: "hello_ok", session: "s" });
  b.run('media.cam = {}; $("video").videoWidth = 1600; $("video").videoHeight = 1200');
  const make = b.document.createElement;
  let resolveEncode, resolveBytes;
  b.document.createElement = (tag) => {
    const el = make(tag);
    if (tag === "canvas") el.toBlob = (cb) => { resolveEncode = cb; };
    return el;
  };
  const old = b.run('liveTx.capture("uxga")');
  b.json({ t: "end" });
  const blob = new Blob([Buffer.alloc(4096)]);
  resolveEncode(blob);
  await old;
  assert.equal(b.sent.some((f) => f.type === 4), false);

  blob.arrayBuffer = () => new Promise((resolve) => { resolveBytes = resolve; });
  const replaced = b.run('liveTx.capture("xga")');
  resolveEncode(blob);
  await b.flush();
  assert.match(text(b, "capture-client"), /đang gửi/i);
  b.run("session.close(); session.connect(); session.ws.onopen()");
  resolveBytes(new ArrayBuffer(4096));
  await replaced;
  assert.equal(b.sent.some((f) => f.type === 4), false);
});

test("U10: quan sát giữa lượt và đổi phiên giữ ngữ cảnh đúng kính", () => {
  const b = boot("app");
  b.json({ t: "hello_ok", watch: "single", glasses: true });
  b.json({ t: "glasses", device: "single", session: "old", online: true });
  b.json({ t: "trace", turn: "mid", lane: "D", intent: "music_play", transcript: "Phát nhạc", pending: "Bài gì?" });
  b.json({ t: "say", turn: "mid", text: "Bạn muốn nghe bài gì?" });
  assert.match(b.$("history").textContent, /Bắt đầu xem giữa lượt.*Phát nhạc.*Bạn muốn nghe bài gì/s);
  assert.match(b.document.querySelector('.step[data-step="stt"]').textContent, /Phát nhạc/);
  b.json({ t: "glasses", device: "single", session: "new", online: true });
  b.json({ t: "turn_start", turn: "mid" });
  b.json({ t: "trace", turn: "mid", lane: "D", intent: "music_play", transcript: "Bài mới" });
  assert.equal(b.$("history").querySelectorAll(".link").length, 0);
  assert.match(b.$("history").textContent, /Phát nhạc.*Bài mới/s);
  assert.equal(b.$("ph-tasks").querySelectorAll(".task").length, 2);

  const wildcard = boot("app");
  wildcard.json({ t: "hello_ok", watch: "*", glasses: true });
  wildcard.json({ t: "turn_start", turn: "wrong" });
  assert.match(text(wildcard, "conn-text"), /chọn mã kính/i);
  assert.equal(wildcard.$("history").querySelectorAll(".turn").length, 0);
});

test("V4: lịch sử dài giữ tối đa 160 thẻ và 40 câu liên tiếp của live", () => {
  const b = boot("app");
  for (let i = 0; i < 165; i++) b.json({ t: "turn_start", turn: "turn-" + i });
  assert.equal(b.$("history").querySelectorAll(".turn").length, 160);
  assert.match(b.$("history").querySelector(".turn").textContent, /Lượt 6/);
  b.json({ t: "reply_end", turn: "turn-164" });
  for (let i = 0; i < 100; i++) b.json({ t: "say", turn: "turn-164", text: "Chỉ dẫn " + i });
  const last = b.$("history").lastElementChild;
  assert.equal(last.querySelectorAll(".row-sv p").length, 40);
  assert.match(last.textContent, /Chỉ dẫn 99/);
});

test("V1–V3: giao diện có nhãn chế độ, tên nút và mô tả mức mic", () => {
  const b = boot("client");
  assert.equal(b.$("btn-settings").getAttribute("aria-label"), "Cài đặt");
  b.run("uiRecording(true); renderLevel(0.1)");
  assert.equal(b.$("meter").getAttribute("aria-valuenow"), "60");
  assert.match(b.$("meter").getAttribute("aria-valuetext"), /60%.*đang nghe/i);
  b.run("uiRecording(false)");
  assert.equal(b.$("meter").getAttribute("aria-valuetext"), "Micro đang nghỉ");

  const app = boot("app");
  app.json({ t: "mode", obstacle: true });
  assert.equal(app.document.querySelector('.mode[data-mode="obstacle"] .mode-state').textContent, "Bật");
  assert.equal(app.document.querySelector('.mode[data-mode="ocr"] .mode-state').textContent, "Tắt");
  assert.equal(app.$("hz-live").getAttribute("role"), "status");
  assert.equal(app.$("capture-text").getAttribute("role"), "status");
});

test("U2: camera tắt trong lúc mã hoá làm hết trạng thái đang chụp", async () => {
  const b = boot("client");
  b.json({ t: "hello_ok", session: "s" });
  b.run('media.cam = { getTracks: () => [] }; $("video").videoWidth = 1600; $("video").videoHeight = 1200');
  const make = b.document.createElement;
  let finish;
  b.document.createElement = (tag) => {
    const el = make(tag);
    if (tag === "canvas") el.toBlob = (cb) => { finish = cb; };
    return el;
  };
  const pic = b.run('liveTx.capture("xga")');
  assert.match(text(b, "capture-client"), /đang mã hoá/);
  b.run("disableCam()");
  finish(new Blob([Buffer.alloc(1500)]));
  await pic;
  assert.match(text(b, "capture-client"), /Camera đã tắt/);
  assert.equal(b.sent.some((f) => f.type === 4), false);
});

test("L6 mới: chỉ xác nhận ảnh nét khi VH gửi capture_size và capture_ms", async () => {
  const b = boot("app");
  b.json({ t: "capture", size: "xga" });
  jpeg(b, 4, "can-chu");
  b.json({ t: "ocr", w: 640, h: 480, boxes: [], capture: true });
  await b.flush();
  assert.match(text(b, "capture-text"), /Đang chờ ảnh nét XGA/);

  jpeg(b, 4, "anh-moi", { w: 960, h: 720 });
  b.json({ t: "ocr", w: 960, h: 720, boxes: [], capture: true, capture_size: "xga", capture_ms: 1170 });
  await b.flush();
  assert.match(text(b, "capture-text"), /Server đã nhận ảnh XGA.*960×720/);
  assert.equal(text(b, "capture-time"), "1,2 s");
  assert.match(text(b, "stat-src"), /Ảnh độ phân giải cao/);
  assert.equal(text(b, "stat-size"), "960×720");
  assert.match(b.run("evidence.ocr.label"), /Ảnh OCR server đã nhận/);
  b.json({ t: "end" });
  assert.match(text(b, "capture-text"), /đã nhận ảnh/);

  const mid = boot("app");
  mid.json({ t: "ocr", w: 1600, h: 1200, capture: true, capture_size: "uxga", capture_ms: 0 });
  assert.match(text(mid, "capture-text"), /đã nhận ảnh UXGA.*1600×1200/);
  assert.equal(text(mid, "stat-size"), "--");
});

test("U10: reply dựng được ngữ cảnh khi trace đã qua trước lúc mở bảng", () => {
  const b = boot("app");
  b.json({ t: "hello_ok", watch: "single", glasses: true });
  b.json({ t: "reply", turn: "mid.1", audio: { sample_rate: 16000 } });
  b.json({ t: "say", turn: "mid.1", text: "Câu trả lời đang phát." });
  b.json({ t: "reply_end", turn: "mid.1" });
  assert.match(b.$("history").textContent, /Bắt đầu xem giữa lượt.*Câu trả lời đang phát/s);
  assert.equal(b.$("history").querySelectorAll(".lat").length, 0);
});

test("Chip đọc ảnh lượt mất khi khung đi đường thay hình", async () => {
  const b = boot("app");
  b.json({ t: "turn_start", turn: "read" });
  jpeg(b, 4, "direct");
  b.json({ t: "ocr", phase: "read", turn: "read", w: 640, h: 480, boxes: [] });
  await b.flush();
  assert.ok(!b.$("ocr-chip").hidden);
  jpeg(b, 4, "walk");
  b.json({ t: "det", w: 320, h: 240, boxes: [], sent: false });
  await b.flush();
  assert.ok(b.$("ocr-chip").hidden);
});

test("Kết quả gọi, nhắn qua SIM đổi trạng thái; câu đọc lại chưa phải là xong", () => {
  const cases = [
    ["contact_call", "Đang gọi cho Mẹ.", /Xong/],
    ["message_send", "Đã gửi.", /Xong/],
    ["call_answer", "Đã nghe máy.", /Xong/],
    ["call_reject", "Đã từ chối cuộc gọi.", /Xong/],
    ["emergency_call", "Đang gọi khẩn cấp tới Mẹ, đã gửi tin nhắn vị trí.", /Xong/],
    ["music_volume", "Âm lượng đã ở mức cao nhất.", /Xong/],
    ["contact_call", "Có nhiều người trùng tên. Bạn nói rõ cả họ và tên nhé.", /Lỗi/],
    ["message_send", "Chưa nhắn được vì ứng dụng chưa có quyền gửi tin nhắn.", /Lỗi/],
    ["call_answer", "Không còn cuộc gọi nào đang đổ chuông.", /Lỗi/],
    ["message_read", "Điện thoại chưa cấp quyền đọc tin nhắn.", /Lỗi/],
    ["contact_call", "Chưa nối được với điện thoại. Bạn thử lại sau ít phút nhé.", /Lỗi/],
  ];
  for (const [intent, said, state] of cases) {
    const b = boot("app");
    b.json({ t: "turn_start", turn: "a" });
    b.json({ t: "trace", turn: "a", lane: "D", intent, request_id: "r1" });
    b.json({ t: "reply_end", turn: "a" });
    b.json({ t: "say", turn: "result-r1", text: said });
    b.json({ t: "reply_end", turn: "result-r1" });
    assert.match(b.$("ph-tasks").textContent, state, said);
  }
  const b = boot("app");
  b.json({ t: "turn_start", turn: "a" });
  b.json({ t: "trace", turn: "a", lane: "D", intent: "contact_call", request_id: "r1" });
  b.json({ t: "say", turn: "a", text: "Đang gọi cho Mẹ." });
  b.json({ t: "reply_end", turn: "a" });
  assert.doesNotMatch(b.$("ph-tasks").textContent, /Xong/);
  assert.match(b.$("ph-tasks").textContent, /Gọi điện/);
});

test("Thanh chế độ có Tìm đồ, ô cuộc gọi chỉ hiện khi có cuộc gọi", () => {
  const b = boot("app");
  const chip = (name) => b.$("modes").querySelectorAll(".mode").find((li) => li.dataset.mode === name);
  b.json({ t: "mode", ocr: false, find: true });
  assert.equal(chip("find").dataset.on, "1");
  assert.equal(chip("ocr").dataset.on, "0");
  assert.ok(chip("call").hidden);
  b.json({ t: "end" });
  assert.equal(chip("find").dataset.on, "0");
});

test("Cue trong lượt hiện chữ tiếng Việt, tên lệnh điện thoại không để mã", () => {
  const b = boot("app");
  b.json({ t: "turn_start", turn: "a" });
  b.json({ t: "reply", turn: "a", cues: ["system_busy", "no_speech", "phone_pending"] });
  assert.doesNotMatch(b.$("timeline").textContent, /system_busy|no_speech|phone_pending/);
  b.json({ t: "trace", turn: "a", lane: "D", intent: "call_answer" });
  assert.match(b.$("ph-tasks").textContent, /Nghe máy/);
});

test("Camera cảnh báo thử VGA, giảm khi nghẽn và giữ cỡ ảnh OCR", async () => {
  const b = boot("client");
  b.json({ t: "hello_ok", session: "s" });
  b.run('globalThis.navigator = { connection: {} }; media.cam = {}; $("video").videoWidth = 1280; $("video").videoHeight = 720');
  const widths = [];
  const make = b.document.createElement;
  b.document.createElement = (tag) => {
    const el = make(tag);
    if (tag === "canvas") el.toBlob = (cb) => {
      widths.push(el.width);
      cb(new Blob([Buffer.alloc(12000)]));
    };
    return el;
  };
  const start = (mode) => b.json({ t: "cam", mode, size: "qvga", fps: 15, quality: 15 });
  start("nav");
  await b.run("liveTx.tick()");
  await b.run("session.ws.bufferedAmount = 26000; liveTx.tick()");
  await b.run("session.ws.bufferedAmount = 0; liveTx.tick()");
  b.now.ms += 5100;
  await b.run("liveTx.tick()");
  start("ocr");
  await b.run("liveTx.tick()");
  b.run("navigator.connection.saveData = true");
  start("nav");
  await b.run("liveTx.tick()");
  assert.deepEqual(widths, [640, 320, 640, 320, 320]);
  assert.equal(b.sent.filter((f) => f.type === 4).length, 5);
});
