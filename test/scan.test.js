const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path"), vm = require("node:vm");
const { letterbox, iou, toBoxes, keepSteady, pickCentral, tapBox, decide, toSegments, HoldTracker } = require("../static/scan.js");

const box = (x1, y1, x2, y2) => ({ x1, y1, x2, y2 });
const bottle = box(100, 100, 200, 300);

test("khung được đổi về đúng pixel của ảnh gốc và bỏ khung trùng", () => {
  const lb = letterbox(640, 480, 320); // scale 0.5, viền trên dưới 40
  assert.deepEqual(lb, { scale: 0.5, dx: 0, dy: 40 });
  // 3 ô, 2 lớp: hai khung gần trùng nhau và một khung điểm thấp
  const data = [100, 101, 200, 140, 140, 200, 40, 40, 10, 60, 60, 10, 0.1, 0.1, 0.1, 0.9, 0.8, 0.2];
  const boxes = toBoxes(data, 3, lb, 640, 480, 0.4);
  assert.equal(boxes.length, 1);
  assert.deepEqual(boxes[0], { x1: 160, y1: 140, x2: 240, y2: 260, score: 0.9, cls: 1 });
});

test("khung tràn mép bị cắt vào trong ảnh", () => {
  const [b] = toBoxes([0, 160, 100, 100, 0.9], 1, letterbox(640, 640, 320), 640, 640, 0.4);
  assert.equal(b.x1, 0);
});

test("vật đang theo dõi được giữ dù điểm tụt, vật mới điểm thấp thì bỏ", () => {
  const weak = { ...bottle, score: 0.2 }, other = { ...box(400, 0, 500, 90), score: 0.2 };
  assert.deepEqual(keepSteady([weak, other], bottle, 0.35), [weak]);
  assert.deepEqual(keepSteady([weak, other], null, 0.35), []);
});

test("chọn vật gần giữa màn hình", () => {
  const middle = box(280, 200, 360, 280);
  assert.equal(pickCentral([box(0, 0, 90, 90), middle], 640, 480), middle);
  assert.equal(pickCentral([], 640, 480), null);
});

test("hai vật sát nhau: bám vật đang quét, chỉ đổi khi vật khác vào giữa hẳn", () => {
  const left = box(200, 180, 310, 300), right = box(325, 180, 435, 300);
  assert.equal(pickCentral([left, right], 640, 480), right);
  assert.equal(pickCentral([left, right], 640, 480, left), left);
  const moved = box(100, 180, 210, 300);
  assert.equal(pickCentral([moved, right], 640, 480, moved), right);
});

test("giữ yên đủ 1 giây thì quét đúng một lần, tay rung nhẹ vẫn tính", () => {
  const t = new HoldTracker();
  assert.equal(t.update(bottle, 0).state, "holding");
  assert.equal(t.update(box(108, 95, 208, 296), 500).progress, 0.5);
  assert.equal(t.update(bottle, 1000).state, "scan");
  assert.equal(t.update(bottle, 1100).state, "locked");
});

test("di chuyển thì đếm lại từ đầu", () => {
  const t = new HoldTracker();
  t.update(bottle, 0);
  assert.equal(t.update(box(180, 100, 280, 300), 900).progress, 0);
  assert.equal(t.update(box(180, 100, 280, 300), 1000).state, "holding");
});

test("mất dấu chốc lát không đếm lại, mất lâu thì xóa", () => {
  const t = new HoldTracker();
  t.update(bottle, 0);
  assert.equal(t.update(null, 300).state, "holding");
  assert.equal(t.update(bottle, 600).progress, 0.6);
  assert.equal(t.update(null, 1100).state, "none");
});

test("không quét khi vật đang mất dấu", () => {
  const t = new HoldTracker();
  t.update(bottle, 700);
  t.update(bottle, 1500);
  assert.equal(t.update(null, 1750).state, "holding");
});

test("lia sang vật khác thì bỏ kết quả cũ, thoáng thấy vật khác thì không", () => {
  const t = new HoldTracker(), other = box(400, 100, 500, 300);
  t.update(bottle, 0);
  assert.deepEqual(t.update(other, 200), { state: "holding", progress: 0.2, box: bottle, fresh: false });
  assert.equal(t.update(bottle, 400).progress, 0.4);
  assert.equal(t.update(bottle, 700).progress, 0.7);
  assert.equal(t.update(bottle, 1000).state, "scan");
  assert.equal(t.update(other, 1300).state, "locked");
  assert.deepEqual(t.update(other, 1500), { state: "holding", progress: 0, box: other, fresh: true });
});

test("chạm vào màn hình dọc ra đúng chỗ trên khung hình ngang bị cắt hai bên", () => {
  // 1280×720 phủ kín 360×720: tỉ lệ 1, mỗi bên bị cắt 460
  assert.deepEqual(tapBox(180, 360, 360, 720, 1280, 720), { x1: 550, y1: 270, x2: 730, y2: 450 });
  assert.deepEqual(tapBox(90, 90, 360, 720, 1280, 720), { x1: 460, y1: 0, x2: 640, y2: 180 });
});

const labels = ["paper", "plastic", "unknown"];

test("nhãn lấy trung bình nhiều lần đọc, không chắc thì trả unknown", () => {
  assert.equal(decide([[0.9, 0.1, 0], [0.3, 0.7, 0], [0.9, 0.1, 0]], labels, 0.5).label, "paper");
  assert.equal(decide([[0.4, 0.35, 0.25]], labels, 0.5).label, "unknown");
});

test("video: một khung đọc sai không cắt vụn đoạn, mất vật thì sang đoạn mới", () => {
  const paper = [0.9, 0.1, 0], slip = [0.4, 0.6, 0], plastic = [0, 1, 0];
  const frames = [paper, paper, slip, paper, null, plastic, plastic].map((probs, i) => ({ t: i / 2, probs }));
  assert.deepEqual(toSegments(frames, labels, 0.3).map(s => [s.label, s.start, s.end]), [["paper", 0, 1.5], ["plastic", 2.5, 3]]);
  assert.deepEqual(toSegments([{ t: 0, probs: null }], labels, 0.3), []);
});

test("hai model được mở lần lượt, vì mở WebGPU cùng lúc làm trang bị treo", async () => {
  let opening = 0;
  const session = { inputNames: ["i"], outputNames: ["o"], run: async () => ({ o: {} }) };
  const create = async () => {
    assert.equal(++opening, 1, "đang mở model khác");
    await new Promise(done => setTimeout(done, 5));
    opening--;
    return session;
  };
  const ort = { InferenceSession: { create }, Tensor: class {} };
  const page = vm.createContext({
    ort, window: { ort }, navigator: { gpu: {} }, console, Uint8Array, Float32Array,
    document: { createElement: () => ({ getContext: () => ({}) }) },
    fetch: async () => ({ ok: true, json: async () => ({ labels, threshold: 0.3 }), arrayBuffer: async () => new ArrayBuffer(1) }),
  });
  vm.runInContext(fs.readFileSync(path.join(__dirname, "../static/ai.js"), "utf8"), page);
  assert.equal((await vm.runInContext("loadModels()", page)).detector, session);
});
