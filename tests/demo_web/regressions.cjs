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
  assert.equal(text(b, "ocr-text"), "Giữ yên");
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
    assert.equal(text(oneshot, "ocr-text"), "Giữ yên");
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
  assert.match(task("Chỉ đường").textContent, /Xong.*Google Maps.*Điện thoại sẽ đọc/s);
  say("result-msg-7", "Mẹ nhắn: Đã dừng phát nhạc.");
  end("result-msg-7");
  assert.doesNotMatch(task("Dừng nhạc").textContent, /Đã dừng phát nhạc|Xong/);
  assert.equal(task("Tin nhắn đến"), undefined);
  assert.match(b.$("history").textContent, /Tin nhắn đến.*Mẹ nhắn/s);
  say("result-unknown", "Đã mở Grab, điểm đón là vị trí hiện tại.");
  say("result-unknown", "Bấm Đặt xe trong Grab.");
  end("result-unknown");
  assert.match(task("Kết quả từ điện thoại").textContent, /Đã mở Grab.*Bấm Đặt xe/s);
  assert.doesNotMatch(task("Dừng nhạc").textContent, /Grab|Xong/);
  say("one", "Đã dừng phát nhạc.");
  end("one");
  assert.match(task("Dừng nhạc").textContent, /Xong.*Đã dừng phát nhạc/s);

  trace("ask", "contact_call", null, "Gọi Mẹ phải không?");
  trace("cancel", "contact_call");
  say("cancel", "Đã huỷ.");
  end("cancel");
  assert.match(task("Gọi điện").textContent, /Đã huỷ/);
});
