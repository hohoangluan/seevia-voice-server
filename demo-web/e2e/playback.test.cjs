const { readFileSync } = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const test = require("node:test");

test("demo sends one played receipt after the turn's last audio source ends", () => {
  const code = readFileSync(require("node:path").join(__dirname, "../client.js"), "utf8");
  const sources = [], receipts = [];
  const ctx = {
    state: "running", currentTime: 0, destination: {},
    createBuffer: () => ({ duration: 0.1, copyToChannel() {} }),
    createBufferSource: () => {
      const source = { connect() {}, start() {}, stop() {} };
      sources.push(source);
      return source;
    },
  };
  const sandbox = {
    audioCtx: () => ctx, BLOCK_ALIGN: 256, SAMPLE_RATE: 16000,
    decodeBlocks: () => new Float32Array(505), performance: { now: () => 50 },
    session: { sendJson: (frame) => receipts.push(JSON.stringify(frame)) },
  };
  const speaker = vm.runInNewContext(
    code.slice(code.indexOf("const speaker"), code.indexOf("// Khung live gửi lên")) + "\nspeaker", sandbox,
  );
  speaker.begin("sms-1");
  speaker.push(new Uint8Array(256));
  speaker.push(new Uint8Array(256));
  speaker.end("sms-1");
  assert.equal(receipts.length, 0);
  sources[0].onended();
  assert.equal(receipts.length, 0);
  sources[1].onended();
  assert.equal(JSON.parse(receipts[0]).turn, "sms-1");
  assert.equal(JSON.parse(receipts[0]).t, "played");

  speaker.begin("sms-2");
  speaker.push(new Uint8Array(256));
  speaker.end("sms-2");
  speaker.stop();
  sources[2].onended();
  assert.equal(receipts.length, 2);
  assert.equal(JSON.parse(receipts[1]).aborted, true);
});
