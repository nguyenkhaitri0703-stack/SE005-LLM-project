// Logic quét, không đụng tới camera hay model để test được bằng Node.
// Script thường (không phải module) vì Python trên Windows có thể gửi .js sai kiểu MIME.

// Ảnh w×h thu vào ô vuông size×size, giữ tỉ lệ, chừa viền hai bên.
function letterbox(w, h, size) {
  const scale = size / Math.max(w, h);
  return { scale, dx: (size - w * scale) / 2, dy: (size - h * scale) / 2 };
}

function iou(a, b) {
  const w = Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1);
  const h = Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1);
  if (w <= 0 || h <= 0) return 0;
  const area = r => (r.x2 - r.x1) * (r.y2 - r.y1);
  return (w * h) / (area(a) + area(b) - w * h);
}

// Đầu ra YOLO [4 + số lớp, count]: cx, cy, w, h rồi điểm từng lớp. Trả khung theo pixel của ảnh gốc.
function toBoxes(data, count, lb, w, h, minScore) {
  const classes = data.length / count - 4;
  const found = [];
  for (let i = 0; i < count; i++) {
    let cls = 0, score = 0;
    for (let c = 0; c < classes; c++) {
      const s = data[(4 + c) * count + i];
      if (s > score) { score = s; cls = c; }
    }
    if (score < minScore) continue;
    const cx = data[i], cy = data[count + i], bw = data[2 * count + i], bh = data[3 * count + i];
    const x = v => Math.min(w, Math.max(0, (v - lb.dx) / lb.scale));
    const y = v => Math.min(h, Math.max(0, (v - lb.dy) / lb.scale));
    found.push({ x1: x(cx - bw / 2), y1: y(cy - bh / 2), x2: x(cx + bw / 2), y2: y(cy + bh / 2), score, cls });
  }
  // Bỏ khung trùng: giữ khung điểm cao nhất của mỗi vật.
  found.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const box of found) if (kept.every(k => iou(k, box) < 0.5)) kept.push(box);
  return kept;
}

// Vật cần quét: khung có tâm gần giữa màn hình nhất.
// Vật đang quét được ưu tiên 10% cạnh ảnh, để hai vật sát nhau không tranh nhau.
function pickCentral(boxes, w, h, current = null) {
  const far = b => Math.hypot((b.x1 + b.x2 - w) / 2, (b.y1 + b.y2 - h) / 2)
    - (current && iou(current, b) >= STEADY_IOU ? 0.1 * Math.max(w, h) : 0);
  return boxes.reduce((best, b) => (!best || far(b) < far(best) ? b : best), null);
}

// Chạm vào điểm (px, py) trên khung xem viewW×viewH (object-fit: cover): trả ô vuông quanh đó theo pixel camera.
function tapBox(px, py, viewW, viewH, w, h) {
  const scale = Math.max(viewW / w, viewH / h), half = Math.min(viewW, viewH) / 4 / scale;
  const x = (px - viewW / 2) / scale + w / 2, y = (py - viewH / 2) / scale + h / 2;
  return { x1: x - half, y1: y - half, x2: x + half, y2: y + half };
}

const HOLD_MS = 1000;   // giữ yên bao lâu thì quét
const LOST_MS = 400;    // model mất dấu ngắn hơn mức này thì bỏ qua
const STEADY_IOU = 0.6; // tay rung nhẹ vẫn đạt
const SAME_IOU = 0.3;   // dưới mức này coi là vật khác

class HoldTracker {
  constructor() { this.reset(); }

  reset() { this.anchor = null; this.since = 0; this.seen = 0; this.locked = false; }

  // Trả "scan" đúng một lần khi đã giữ đủ lâu, sau đó "locked" tới khi lia sang vật khác.
  update(box, now) {
    if (!box) {
      if (this.anchor && now - this.seen > LOST_MS) this.reset();
      return this.status(now, this.anchor);
    }
    if (!this.anchor || iou(this.anchor, box) < (this.locked ? SAME_IOU : STEADY_IOU)) {
      this.reset();
      this.anchor = box;
      this.since = now;
    }
    this.seen = now;
    if (!this.locked && now - this.since >= HOLD_MS) {
      this.locked = true;
      this.anchor = box;
      return { state: "scan", progress: 1, box };
    }
    return this.status(now, box);
  }

  status(now, box) {
    if (!this.anchor) return { state: "none", progress: 0, box: null };
    if (this.locked) return { state: "locked", progress: 1, box };
    return { state: "holding", progress: Math.min(1, (now - this.since) / HOLD_MS), box };
  }
}

if (typeof module !== "undefined") module.exports = { letterbox, iou, toBoxes, pickCentral, tapBox, HoldTracker };
