// node --test demo-web/e2e/live_capture.test.cjs
// Ảnh `capture` của kính giả lập phải tới server: không sát sau khung live (server bỏ khung < 67 ms), khung live ngừng
// trong lúc chụp, webcam thiếu cỡ vẫn gửi đúng cỡ xin.
const { readFileSync } = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const test = require("node:test");

const code = readFileSync(path.join(__dirname, "../client.js"), "utf8");
const block = code.slice(code.indexOf("const SIZES"), code.indexOf("setInterval(() => liveTx.render(), 500);"));
const GAP = Number(/const CAPTURE_GAP_MS = (\d+)/.exec(code)[1]);
const HOLD = Number(/const CAPTURE_HOLD_MS = (\d+)/.exec(code)[1]);

function setup({ cropW = 1600, failGrab = false } = {}) {
  const sent = [], grabs = [];
  const el = () => ({ hidden: true, textContent: "" });
  const els = {};
  const sandbox = {
    performance, setTimeout, clearTimeout, URL, Blob,
    setInterval: () => 0, clearInterval: () => {}, // nhịp do test gọi tick() trực tiếp
    $: (id) => (els[id] ??= el()),
    document: { createElement: () => ({}) },
    fmtNum: (x) => String(x),
    inCall: () => false,
    media: { cam: {} },
    FRAME_MAX_BYTES: 290 * 1024,
    CAPTURE_GAP_MS: GAP, CAPTURE_HOLD_MS: HOLD, CAPTURE_MIN_RATIO: 0.9,
    session: {
      open: true, ws: { bufferedAmount: 0 },
      sendFrame: (kind, bytes) => sent.push({ kind, at: performance.now(), n: bytes.byteLength }),
    },
    cameraCrop: () => ({ sw: cropW, sh: cropW * 3 / 4, sx: 0, sy: 0 }),
    grabJpeg: async (w, q, max, crop, opts = {}) => {
      grabs.push({ w, upscale: !!opts.upscale });
      if (failGrab) return null;
      const outW = opts.upscale ? w : Math.min(w, crop.sw);
      return { blob: { size: outW, arrayBuffer: async () => new ArrayBuffer(outW) }, w: outW };
    },
  };
  sandbox.session.ws = sandbox.session.ws; // frameGuard so sánh ws
  const liveTx = vm.runInNewContext(`${block}\nliveTx`, sandbox);
  return { liveTx, sent, grabs };
}

const wait = (ms) => new Promise((r) => setTimeout(r, ms));

test("ảnh capture cách khung live cuối >= CAPTURE_GAP_MS, khung live ngừng tới hết CAPTURE_HOLD_MS", async () => {
  const { liveTx, sent } = setup();
  liveTx.start({ size: "vga", fps: 5 });
  await liveTx.tick();
  assert.equal(sent.length, 1);
  const capturing = liveTx.capture("svga");
  await liveTx.tick(); // nhịp live tới giữa lúc chụp: không gửi
  await capturing;
  assert.equal(sent.length, 2);
  assert.equal(sent[1].n, 800);
  assert.ok(sent[1].at - sent[0].at >= GAP - 2, `gap ${sent[1].at - sent[0].at}`);
  await liveTx.tick(); // ngay sau ảnh nét: vẫn nhường
  assert.equal(sent.length, 2);
  await wait(HOLD + 20);
  await liveTx.tick();
  assert.equal(sent.length, 3);
  assert.equal(sent[2].n, 640);
});

test("webcam thiếu cỡ: vẫn gửi đúng bề rộng xin (phóng lên) thay vì im lặng để server chờ 12 s", async () => {
  const { liveTx, sent, grabs } = setup({ cropW: 960 });
  liveTx.start({ size: "vga", fps: 5 });
  await liveTx.capture("uxga");
  assert.deepEqual(grabs.at(-1), { w: 1600, upscale: true });
  assert.equal(sent.at(-1).n, 1600);
  await liveTx.capture("xga"); // 960 >= 90 % của 1024: giữ cỡ thật
  assert.deepEqual(grabs.at(-1), { w: 1024, upscale: false });
  assert.equal(sent.at(-1).n, 960);
});

test("chụp hỏng thì mở lại khung live ngay", async () => {
  const { liveTx, sent } = setup({ failGrab: true });
  liveTx.start({ size: "qvga", fps: 8 });
  await liveTx.capture("uxga");
  assert.equal(liveTx.pausedUntil, 0);
  assert.equal(sent.length, 0);
});

test("lệnh end trong lúc chờ khoảng cách: không gửi ảnh capture cũ", async () => {
  const { liveTx, sent } = setup();
  liveTx.start({ size: "vga", fps: 5 });
  liveTx.lastSentAt = performance.now();
  const capturing = liveTx.capture("svga");
  await wait(10);
  liveTx.stop();
  await capturing;
  assert.equal(sent.length, 0);
  assert.equal(liveTx.pausedUntil, 0);
});
