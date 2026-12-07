const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");
const dir = process.env.DEMO_WEB_DIR || path.join(__dirname, "..", "..", "demo-web");

class Node {
  constructor(tag = "#text", value = "") {
    this.tagName = tag;
    this.value = value;
    this.nodeType = tag === "#text" ? 3 : 1;
    this.attributes = {};
    this.dataset = {};
    this.childNodes = [];
    this.events = {};
    this.style = { setProperty: (key, val) => { this.style[key] = val; } };
    this.classList = {
      add: (...items) => this.setAttribute("class", [...new Set([...this.classes, ...items])].join(" ")),
      remove: (...items) => this.setAttribute("class", this.classes.filter((c) => !items.includes(c)).join(" ")),
      toggle: (item, on = !this.classes.includes(item)) => on ? this.classList.add(item) : this.classList.remove(item),
    };
    this.clientHeight = 100;
    this.scrollTop = 0;
    this.hidden = false;
  }
  get isConnected() { return this.tagName === "document" || !!this.parent?.isConnected; }
  get id() { return this.attributes.id || ""; }
  get className() { return this.attributes.class || ""; }
  set className(value) { this.setAttribute("class", value); }
  get classes() { return this.className.split(/\s+/).filter(Boolean); }
  get children() { return this.childNodes.filter((n) => n.nodeType === 1); }
  get firstChild() { return this.childNodes[0] || null; }
  get lastChild() { return this.childNodes.at(-1) || null; }
  get firstElementChild() { return this.children[0] || null; }
  get lastElementChild() { return this.children.at(-1) || null; }
  get scrollHeight() { return 75 * this.children.length; }
  get textContent() { return this.nodeType === 3 ? this.value : this.childNodes.map((n) => n.textContent).join(""); }
  set textContent(value) { if (this.nodeType === 3) this.value = value; else this.replaceChildren(String(value)); }
  setAttribute(k, v) {
    this.attributes[k] = String(v);
    if (k === "hidden") this.hidden = true;
    if (k.startsWith("data-")) this.dataset[k.slice(5).replace(/-([a-z])/g, (_, l) => l.toUpperCase())] = String(v);
  }
  removeAttribute(k) { delete this.attributes[k]; if (k === "src") delete this.src; }
  getAttribute(k) { return this.attributes[k] ?? null; }
  insertBefore(item, ref = null) {
    const n = item instanceof Node ? item : new Node("#text", String(item));
    n.remove();
    const at = ref ? this.childNodes.indexOf(ref) : this.childNodes.length;
    if (at < 0) throw Error("Reference is not a child");
    this.childNodes.splice(at, 0, n);
    n.parent = this;
  }
  append(...items) { for (const n of items) this.insertBefore(n); }
  prepend(...items) { for (const n of items.reverse()) this.insertBefore(n, this.firstChild); }
  after(n) { this.parent.insertBefore(n, this.parent.childNodes[this.parent.childNodes.indexOf(this) + 1]); }
  replaceWith(n) { this.parent.insertBefore(n, this); this.remove(); }
  replaceChildren(...items) { for (const n of this.childNodes) n.parent = null; this.childNodes = []; this.append(...items); }
  remove() { if (this.parent) this.parent.childNodes.splice(this.parent.childNodes.indexOf(this), 1); this.parent = null; }
  matches(sel) {
    const attr = [...sel.matchAll(/\[([-\w]+)(?:="([^"]*)")?\]/g)];
    const simple = sel.replace(/\[[^\]]+\]/g, "");
    const tag = simple.match(/^[a-z][\w-]*/);
    const id = simple.match(/#([\w-]+)/);
    if (tag && this.tagName !== tag[0] || id && this.id !== id[1]) return false;
    if ([...simple.matchAll(/\.([\w-]+)/g)].some((m) => !this.classes.includes(m[1]))) return false;
    return attr.every(([, key, val]) => {
      const actual = key.startsWith("data-") ? this.dataset[key.slice(5)] : this.attributes[key];
      return val === undefined ? actual != null : actual === val;
    });
  }
  querySelectorAll(selectors) {
    const parts = selectors.split(",").map((s) => s.trim().split(/\s+/));
    const found = [];
    function match(n, sel) {
      if (!n.matches(sel.at(-1))) return false;
      let p = n.parent;
      for (let i = sel.length - 2; i >= 0; i--) {
        while (p && !p.matches(sel[i])) p = p.parent;
        if (!p) return false;
        p = p.parent;
      }
      return true;
    }
    function walk(root) {
      for (const n of root.children) {
        if (parts.some((s) => match(n, s))) found.push(n);
        walk(n);
      }
    }
    walk(this);
    return found;
  }
  querySelector(s) { return this.querySelectorAll(s)[0] || null; }
  addEventListener(ev, fn) { (this.events[ev] ??= []).push(fn); }
  emit(ev, e = {}) { for (const fn of this.events[ev] || []) fn({ currentTarget: this, target: this, ...e }); }
  getBoundingClientRect() { return { width: 640, height: 480 }; }
  focus() {}
  close() {}
  getContext() {
    return this.ctx ??= {
      drawn: null, lines: [], labels: [],
      fillRect() {}, setLineDash() {},
      drawImage: (image) => { this.ctx.drawn = image.id; },
      strokeRect: (...coords) => this.ctx.lines.push([this.ctx.strokeStyle, ...coords]),
      fillText: (...args) => this.ctx.labels.push(args),
      measureText: (label) => ({ width: label.length * 7 }),
    };
  }
  toDataURL() { return "data:image/jpeg;mock," + this.ctx?.drawn; }
}

function readDom(html) {
  const root = new Node("document");
  const stack = [root];
  const voidTags = new Set(["area", "base", "br", "col", "hr", "img", "input", "link", "meta", "source", "use"]);
  for (const m of html.matchAll(/<!--[\s\S]*?-->|<![^>]*>|<\/?[\w-]+(?:[^>"']|"[^"]*"|'[^']*')*>|[^<]+/g)) {
    const raw = m[0];
    if (raw.startsWith("<!")) continue;
    if (!raw.startsWith("<")) { stack.at(-1).append(raw); continue; }
    const [, tag, attrs] = raw.match(/^<\/?([\w-]+)([\s\S]*?)\/?>$/);
    if (raw.startsWith("</")) {
      const i = stack.findLastIndex((node) => node.tagName === tag);
      if (i > 0) stack.length = i;
      continue;
    }
    const n = new Node(tag);
    for (const a of attrs.matchAll(/([\w:-]+)(?:="([^"]*)"|='([^']*)')?/g)) n.setAttribute(a[1], a[2] ?? a[3] ?? "");
    stack.at(-1).append(n);
    if (!voidTags.has(tag) && !raw.endsWith("/>")) stack.push(n);
  }
  root.documentElement = root.querySelector("html");
  const ids = new Map(root.querySelectorAll("[id]").map((el) => [el.id, el]));
  root.getElementById = (id) => {
    const el = ids.get(id);
    return el?.isConnected ? el : root.querySelector("#" + id);
  };
  root.createElement = (tag) => new Node(tag);
  root.createElementNS = (_, tag) => new Node(tag);
  return root;
}

function boot(kind) {
  const document = readDom(fs.readFileSync(path.join(dir, kind === "app" ? "index.html" : "client.html"), "utf8"));
  const css = fs.readFileSync(path.join(dir, "styles.css"), "utf8");
  const picks = new Map([...css.matchAll(/(--[\w-]+):\s*([^;]+);/g)].map((m) => [m[1], m[2]]));
  const timers = new Map();
  const sounds = { starts: [], stops: 0, beeps: 0 };
  const decode = { started: 0, closed: 0, deferred: [] };
  const jpegs = [];
  class FixtureBlob extends Blob {
    constructor(parts, options) {
      super(parts, options);
      if (options?.type === "image/jpeg" && parts[0].length === 4) {
        this.jpeg = jpegs[new DataView(parts[0].buffer, parts[0].byteOffset, 4).getUint32(0)];
      }
    }
  }
  const sent = [];
  const now = { ms: 1 };
  let number = 0;
  const schedule = (fn, delay, repeat = false) => {
    timers.set(++number, { fn, at: now.ms + delay, delay: repeat ? delay : null });
    return number;
  };
  const audioParam = () => ({ setValueAtTime() {}, exponentialRampToValueAtTime() {} });
  class Audio {
    constructor() { this.state = "running"; this.destination = {}; }
    get currentTime() { return now.ms / 1000; }
    resume() { this.state = "running"; return Promise.resolve(); }
    createBuffer(_, n, rate) { return { duration: n / rate, copyToChannel() {} }; }
    createBufferSource() {
      return { connect() {}, start(t) {
        sounds.starts.push(t);
        this.timer = schedule(() => this.onended?.(), (t + this.buffer.duration) * 1000 - now.ms);
      }, stop() { sounds.stops++; timers.delete(this.timer); } };
    }
    createOscillator() { return { frequency: {}, connect: (x) => x, start() { sounds.beeps++; }, stop() {} }; }
    createGain() { return { gain: audioParam(), connect: (x) => x }; }
    createStereoPanner() { return { pan: {}, connect: (x) => x }; }
  }
  class WS {
    static OPEN = 1;
    readyState = 1;
    bufferedAmount = 0;
    send(data) { sent.push(typeof data === "string" ? JSON.parse(data) : { type: data[0], bytes: data.length - 1 }); }
    close() { this.readyState = 3; }
  }
  class DateStub extends Date {
    constructor(...args) { super(...(args.length ? args : [DateStub.now()])); }
    static now() { return 1796662800000 + now.ms; }
  }
  const ctx = vm.createContext({
    document, window: { AudioContext: Audio, addEventListener() {} }, location: { protocol: "http:", host: "example.invalid" },
    getComputedStyle: () => ({ getPropertyValue: (k) => picks.get(k) ?? "" }),
    localStorage: { getItem: () => null, setItem() {} },
    performance: { now: () => now.ms }, Date: DateStub, WebSocket: WS, Blob: FixtureBlob, console,
    ResizeObserver: class { observe() {} }, fetch: () => new Promise(() => {}),
    requestAnimationFrame: (fn) => schedule(fn, 16), cancelAnimationFrame: (id) => timers.delete(id),
    setTimeout: schedule, clearTimeout: (id) => timers.delete(id),
    setInterval: (fn, wait) => schedule(fn, wait, true), clearInterval: (id) => timers.delete(id),
    createImageBitmap(blob) {
      const meta = blob.jpeg || { id: "mock", w: 640, h: 480 };
      decode.started++;
      const bitmap = { id: meta.id, width: meta.w, height: meta.h, close() { decode.closed++; } };
      if (meta.fail) return Promise.reject(Error("Bad JPEG"));
      return meta.defer ? new Promise((resolve) => decode.deferred.push(() => resolve(bitmap))) : Promise.resolve(bitmap);
    },
  });
  const run = (js) => vm.runInContext(js, ctx);
  for (const f of ["adpcm", "call-ui", "hazard-ui", ...(kind === "client" ? ["wav"] : []), kind]) {
    const js = fs.readFileSync(path.join(dir, f + ".js"), "utf8");
    vm.runInContext(js.replace(/^import .*;\r?\n/gm, "").replace(/^export /gm, ""), ctx, { filename: f + ".js" });
  }
  run("session.connect(); session.ws.onopen()");
  if (kind === "app") run("sizeOverlay()");
  const $ = (id) => document.getElementById(id);
  const json = (f) => run("session.ws").onmessage({ data: JSON.stringify(f) });
  const bin = (f, extra = {}) => {
    const size = f.binary === 2 ? f.bytes : 4;
    const type = new Uint8Array(size + 1);
    type[0] = f.binary;
    if (f.binary !== 2) {
      new DataView(type.buffer).setUint32(1, jpegs.length);
      jpegs.push({ id: f.sha || "mock", w: f.size?.[0] || 640, h: f.size?.[1] || 480, ...extra });
    }
    run("session.ws").onmessage({ data: type.buffer });
  };
  const flush = async () => { for (let i = 0; i < 12; i++) await Promise.resolve(); };
  async function advance(until) {
    while (true) {
      const next = [...timers].filter(([, t]) => t.at <= until).sort((a, b) => a[1].at - b[1].at)[0];
      if (!next) break;
      const [id, t] = next;
      now.ms = t.at;
      if (t.delay) t.at += t.delay; else timers.delete(id);
      t.fn();
      await flush();
    }
    now.ms = until;
  }
  return { document, $, json, bin, run, sounds, sent, decode, now, advance, flush };
}

module.exports = { boot };
