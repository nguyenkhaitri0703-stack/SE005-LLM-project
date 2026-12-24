// Chạy hai model ngay trong trình duyệt: YOLO tìm vật, CNN đọc chất liệu. Ảnh không rời máy người dùng.
// Cần ONNX Runtime Web (biến ort) và scan.js được nạp trước.
const DETECT_SIZE = 416, CLASS_SIZE = 224, NEW_SCORE = 0.35, KEEP_SCORE = 0.15;
const pad = document.createElement("canvas");
const pen = pad.getContext("2d", { willReadFrequently: true });
let models = null;            // Promise, để nhiều nơi cùng gọi mà chỉ tải một lần
let queue = Promise.resolve(); // mỗi model chỉ chạy được một lượt tại một thời điểm

// Vẽ phần src của ảnh vào ô dst trong hình vuông xám rồi đổi sang tensor RGB 0..1.
function toTensor(image, size, src, dst) {
  pad.width = pad.height = size;
  pen.imageSmoothingQuality = "high"; // ảnh 12 MP thu nhỏ kiểu thường bị răng cưa, khác hẳn ảnh lúc train
  pen.fillStyle = "rgb(114,114,114)";
  pen.fillRect(0, 0, size, size);
  pen.drawImage(image, src.x, src.y, src.w, src.h, dst.x, dst.y, dst.w, dst.h);
  const rgba = pen.getImageData(0, 0, size, size).data, n = size * size, out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    out[i] = rgba[4 * i] / 255;
    out[n + i] = rgba[4 * i + 1] / 255;
    out[2 * n + i] = rgba[4 * i + 2] / 255;
  }
  return new ort.Tensor("float32", out, [1, 3, size, size]);
}

function run(session, input) {
  const turn = queue.then(async () => (await session.run({ [session.inputNames[0]]: input }))[session.outputNames[0]]);
  queue = turn.catch(() => {});
  return turn;
}

// "no-cache": luôn hỏi máy chủ xem file có bản mới không, để vừa cập nhật model là điện thoại dùng ngay.
async function download(file) {
  const response = await fetch("model/" + file, { cache: "no-cache" });
  if (!response.ok) throw new Error("The AI model file is missing on the server.");
  return response;
}

async function open(ep, files) {
  // Mở lần lượt: ONNX Runtime không cho mở hai model WebGPU cùng lúc, làm vậy trang bị treo.
  const detector = await ort.InferenceSession.create(files[0], { executionProviders: [ep] });
  const classifier = await ort.InferenceSession.create(files[1], { executionProviders: [ep] });
  // Lần chạy đầu luôn chậm, và lộ lỗi ngay nếu GPU không hợp.
  await run(detector, new ort.Tensor("float32", new Float32Array(3 * DETECT_SIZE ** 2), [1, 3, DETECT_SIZE, DETECT_SIZE]));
  await run(classifier, new ort.Tensor("float32", new Float32Array(3 * CLASS_SIZE ** 2), [1, 3, CLASS_SIZE, CLASS_SIZE]));
  return { detector, classifier };
}

function loadModels() {
  if (!window.ort) return Promise.reject(new Error("The AI engine could not be downloaded. Check your connection and reload the page."));
  models ??= (async () => {
    const { labels, threshold } = await (await download("waste.json")).json();
    const files = await Promise.all(["yolo26n.onnx", "waste.onnx"].map(async f => new Uint8Array(await (await download(f)).arrayBuffer())));
    const sessions = await (navigator.gpu
      ? open("webgpu", files).catch(err => { console.warn(err); return open("wasm", files); })
      : open("wasm", files));
    return { ...sessions, labels, threshold };
  })().catch(err => { models = null; throw err; }); // lỗi mạng thì lần sau được thử lại
  return models;
}

// Các vật trong ảnh, theo pixel của ảnh gốc. current: vật đang được theo dõi, nếu có.
async function detect(image, w, h, current) {
  const { detector } = await loadModels();
  const lb = letterbox(w, h, DETECT_SIZE);
  const out = await run(detector, toTensor(image, DETECT_SIZE, { x: 0, y: 0, w, h }, { x: lb.dx, y: lb.dy, w: w * lb.scale, h: h * lb.scale }));
  return keepSteady(toBoxes(out.data, out.dims[2], lb, w, h, KEEP_SCORE), current, NEW_SCORE);
}

// Xác suất từng nhãn cho phần ảnh trong khung. margin 1.1 chừa 10% viền quanh vật, giống lúc train.
async function classify(image, box, margin = 1.1) {
  const { classifier } = await loadModels();
  const side = Math.max(box.x2 - box.x1, box.y2 - box.y1) * margin;
  const src = { x: (box.x1 + box.x2 - side) / 2, y: (box.y1 + box.y2 - side) / 2, w: side, h: side };
  return [...(await run(classifier, toTensor(image, CLASS_SIZE, src, { x: 0, y: 0, w: CLASS_SIZE, h: CLASS_SIZE }))).data];
}
