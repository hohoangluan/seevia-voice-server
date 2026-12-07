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
