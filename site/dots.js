// Dots: a few hundred to a few thousand points that re-form from one chart into the next.
// Every dot hangs on a critically damped spring, so a new shape can take over at any moment: a dot
// leaves from where it is, with the speed it has.
class Dots {
  constructor(canvas, colorOf) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.n = colorOf.length;
    this.c = colorOf;
    for (const k of ["x", "y", "vx", "vy", "tx", "ty"]) this[k] = new Float32Array(this.n);
    // Its own spring per dot (settles in 0.45 to 0.95 s), so a crowd flows and does not march
    this.w = Float32Array.from({ length: this.n }, (_, i) => (2 * Math.PI) / (0.45 + 0.5 * (((i * 7919) % 997) / 997)));
    this.r = this.tr = 2;
    this.a = this.ta = 1;
    this.line = null;
    this.drawn = 0;
    this.placed = false;
    this.pointer = null;
    this.visible = true;
    this.raf = 0;
    this.frame = this.frame.bind(this);
    new IntersectionObserver(([e]) => {
      this.visible = e.isIntersecting;
      if (this.visible) this.wake();
    }).observe(canvas);
  }

  static get moving() {
    return document.documentElement.dataset.motion === "on";
  }

  size() {
    const box = this.canvas.getBoundingClientRect();
    const dpr = Math.min(devicePixelRatio || 1, 2);
    this.W = box.width;
    this.H = box.height;
    this.canvas.width = Math.round(box.width * dpr);
    this.canvas.height = Math.round(box.height * dpr);
    this.dpr = dpr;
    this.sprites = null;
  }

  colors(list) {
    this.palette = list;
    this.sprites = null;
    this.wake();
  }

  // shape: { x, y, r, alpha, line } in CSS pixels
  to(shape, instant = !Dots.moving) {
    this.tx.set(shape.x);
    this.ty.set(shape.y);
    this.tr = shape.r;
    this.ta = shape.alpha ?? 1;
    this.line = shape.line ?? null;
    this.drawn = instant && this.line ? 1 : 0;
    if (instant || !this.placed) {
      this.x.set(shape.x);
      this.y.set(shape.y);
      this.vx.fill(0);
      this.vy.fill(0);
      this.r = this.tr;
      this.a = this.ta;
    }
    this.placed = true;
    this.wake();
  }

  wake() {
    if (this.raf || !this.placed) return;
    this.last = 0;
    this.raf = requestAnimationFrame(this.frame);
  }

  makeSprites() {
    const s = Math.ceil((this.r * 2 + 2) * this.dpr);
    this.half = s / 2 / this.dpr;
    this.spriteR = this.r;
    this.sprites = this.palette.map((color) => {
      const c = document.createElement("canvas");
      c.width = c.height = s;
      const g = c.getContext("2d");
      g.fillStyle = color;
      g.beginPath();
      g.arc(s / 2, s / 2, this.r * this.dpr, 0, 7);
      g.fill();
      return c;
    });
  }

  frame(now) {
    this.raf = 0;
    if (!this.visible || !this.palette) return;
    // A slow frame is several short steps: the motion takes as long on every machine
    const span = this.last ? Math.min((now - this.last) / 1000, 0.12) : 0.016;
    const steps = Math.ceil(span / 0.017);
    const dt = span / steps;
    this.last = now;
    let busy = 0;
    for (let k = 0; k < steps; k++) busy = this.step(dt);
    this.r += (this.tr - this.r) * Math.min(1, span * 7);
    if (Math.abs(this.tr - this.r) < 0.02) this.r = this.tr;
    this.a += (this.ta - this.a) * Math.min(1, span * 7);
    if (this.line && this.drawn < 1) this.drawn = Math.min(1, this.drawn + span / 0.9);
    this.draw();
    if (busy > 1.5 || this.r !== this.tr || Math.abs(this.ta - this.a) > 0.01 || (this.line && this.drawn < 1)) {
      this.raf = requestAnimationFrame(this.frame);
    } else {
      this.x.set(this.tx);
      this.y.set(this.ty);
      this.vx.fill(0);
      this.vy.fill(0);
      this.draw();
    }
  }

  step(dt) {
    const { x, y, vx, vy, tx, ty, w, n, pointer } = this;
    let busy = 0;
    const reach = 74;
    for (let i = 0; i < n; i++) {
      const k = w[i];
      let ax = -k * k * (x[i] - tx[i]) - 2 * k * vx[i];
      let ay = -k * k * (y[i] - ty[i]) - 2 * k * vy[i];
      if (pointer) {
        const dx = x[i] - pointer.x;
        const dy = y[i] - pointer.y;
        const d2 = dx * dx + dy * dy;
        if (d2 < reach * reach) {
          const d = Math.sqrt(d2) || 1;
          const push = (1 - d / reach) * 5200;
          ax += (dx / d) * push;
          ay += (dy / d) * push;
        }
      }
      vx[i] += ax * dt;
      vy[i] += ay * dt;
      x[i] += vx[i] * dt;
      y[i] += vy[i] * dt;
      busy = Math.max(busy, Math.abs(vx[i]) + Math.abs(vy[i]));
    }
    return busy;
  }

  draw() {
    if (!this.sprites || Math.abs(this.spriteR - this.r) > 0.04) this.makeSprites();
    const { ctx, x, y, c, n, half, sprites, dpr } = this;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, this.W, this.H);
    ctx.globalAlpha = this.a;
    const s = half * 2;
    for (let i = 0; i < n; i++) ctx.drawImage(sprites[c[i]], x[i] - half, y[i] - half, s, s);
    ctx.globalAlpha = 1;
    if (this.line && this.drawn > 0) {
      const { from, to, color, width } = this.line;
      const e = 1 - (1 - this.drawn) ** 3;
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(from[0], from[1]);
      ctx.lineTo(from[0] + (to[0] - from[0]) * e, from[1] + (to[1] - from[1]) * e);
      ctx.stroke();
    }
  }
}

function paletteColors() {
  const css = getComputedStyle(document.documentElement);
  return [1, 2, 3, 4, 5, 6, 7, 8].map((i) => css.getPropertyValue(`--c${i}`).trim());
}

// The small figure beside each guide page's title: the same 420 dots, in the shape of what the page
// is about. They start from the shape of the page you came from.
const GLYPHS = (() => {
  const N = 420;
  const rand = (i, s) => {
    const v = Math.sin(i * 127.1 + s * 311.7) * 43758.5453;
    return v - Math.floor(v);
  };
  const gauss = (i, s) => (rand(i, s) + rand(i, s + 1) + rand(i, s + 2) + rand(i, s + 3) - 2) / 1.15;
  // Fills columns of dots from the bottom: heights in dots, `per` dots per row, in bands of color
  const band = (_, t) => [0.21, 0.39, 0.56, 0.7, 0.82, 0.92, 9].findIndex((top) => t < top);
  const stacks = (heights, per, gap, color = band) => {
    const out = [];
    const total = heights.length * per + (heights.length - 1) * gap;
    const rows = Math.max(...heights.map((h) => Math.ceil(h / per)));
    heights.forEach((h, b) => {
      for (let j = 0; j < h; j++) {
        out.push([(b * (per + gap) + (j % per) + 0.5) / total, 1 - (Math.floor(j / per) + 0.5) / rows, color(b, j / h)]);
      }
    });
    return out;
  };
  const share = (weights) => {
    const sum = weights.reduce((a, b) => a + b);
    const h = weights.map((w) => Math.floor((w / sum) * N));
    for (let i = 0; h.reduce((a, b) => a + b) < N; i++) h[i % h.length]++;
    return h;
  };
  const grid = (cols, rows, x0 = 0, y0 = 0, w = 1, h = 1, c = -1) =>
    Array.from({ length: cols * rows }, (_, i) => [x0 + (((i % cols) + 0.5) / cols) * w, y0 + ((Math.floor(i / cols) + 0.5) / rows) * h, c]);
  const treeAt = (n, x0, y0, w, h, seed, leaves) => {
    // Three levels: a trunk of dots down each branch, and what is left piles up in the leaves
    const out = [];
    const node = [[0.5, 0], [0.25, 0.4], [0.75, 0.4], [0.125, 0.8], [0.375, 0.8], [0.625, 0.8], [0.875, 0.8]];
    const edges = [[0, 1], [0, 2], [1, 3], [1, 4], [2, 5], [2, 6]];
    const along = Math.floor((n * 0.42) / edges.length);
    for (const [a, b] of edges) {
      for (let i = 0; i < along; i++) {
        const t = (i + 0.5) / along;
        out.push([node[a][0] + (node[b][0] - node[a][0]) * t, node[a][1] + (node[b][1] - node[a][1]) * t, 1]);
      }
    }
    const left = n - out.length;
    for (let i = 0; i < left; i++) {
      const leaf = node[3 + (i % 4)];
      const a = rand(i, seed) * 6.283;
      const r = Math.sqrt(rand(i, seed + 1)) * 0.1;
      out.push([leaf[0] + Math.cos(a) * r, leaf[1] + 0.1 + Math.sin(a) * r, leaves[i % 4]]);
    }
    return out.map(([x, y, c]) => [x0 + x * w, y0 + y * h, c]);
  };
  const shapes = {
    sheet: () => grid(30, 14),
    cells: () => [...grid(28, 3, 0, 0, 1, 0.16, 5), ...grid(28, 5, 0, 0.29, 1, 0.3, 4), ...grid(28, 7, 0, 0.72, 1, 0.42, 2)].map(([x, y, c]) => [x, y / 1.14, c]),
    columns: () => [0, 1, 2, 3, 4].flatMap((c) => grid(4, 21, c * 0.21, 0, 0.16, 1, [0, 1, 2, 3, 5][c])),
    hist: () => stacks(share([2, 4, 7, 12, 17, 22, 26, 27, 25, 21, 16, 11, 7, 14]), 2, 0.7),
    bell: () => stacks(share([1, 2, 4, 8, 14, 21, 27, 30, 27, 21, 14, 8, 4, 2, 1]), 2, 0.4),
    fit: () => Array.from({ length: N }, (_, i) => {
      const x = (i + 0.5) / N;
      return i % 4 ? [x, Math.min(1, Math.max(0, 0.86 - 0.72 * x + gauss(i, 3) * 0.17)), i % 3 ? 4 : 3] : [x, 0.86 - 0.72 * x, 1];
    }),
    line: () => Array.from({ length: N }, (_, i) => {
      const x = (i + 0.5) / N;
      return i % 3 ? [x, Math.min(1, Math.max(0, 0.9 - 0.8 * x + gauss(i, 9) * 0.09)), i % 2 ? 2 : 5] : [x, 0.9 - 0.8 * x, 1];
    }),
    tree: () => treeAt(N, 0, 0.02, 1, 0.96, 5, [7, 5, 2, 4]),
    forest: () => [0, 1, 2].flatMap((t) => treeAt(140, t * 0.345, t === 1 ? 0 : 0.18, 0.31, 0.8, t, [[7, 0, 7, 0], [5, 2, 5, 2], [4, 3, 4, 3]][t])),
    folds: () => [0, 1, 2, 3, 4].flatMap((r) => [0, 1, 2, 3, 4].flatMap((c) => (c === r ? grid(7, 4, c * 0.204, r * 0.204, 0.184, 0.17, 2) : grid(7, 2, c * 0.204, r * 0.204 + 0.04, 0.184, 0.085, 3)))),
    pairs: () => [0, 1, 2, 3, 4, 5, 6].flatMap((r) => [...grid(15, 2, 0, r * 0.148, 0.44, 0.09, 5), ...grid(15, 2, 0.56, r * 0.148, 0.44, 0.09, 2)]),
    steps: () => stacks(share([3, 5, 8, 11, 14, 18]), 7, 1.4, (b) => [0, 1, 2, 3, 4, 5][b]),
  };
  return { N, shapes };
})();

for (const canvas of document.querySelectorAll("canvas.glyph")) {
  const { N, shapes } = GLYPHS;
  const name = canvas.dataset.shape;
  // A shape with no colors of its own (the sheet) has seven groups, as the courses on the landing page
  const own = shapes[name]();
  const colorOf = Uint8Array.from({ length: N }, (_, i) => {
    const c = own[i]?.[2] ?? 1;
    return c < 0 ? [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6][(i * 11) % 16] : c;
  });
  const dots = new Dots(canvas, colorOf);
  const place = (shape) => {
    const pts = shapes[shape]();
    while (pts.length < N) pts.push(pts[pts.length % 97]);
    const r = Math.min(dots.W / 74, dots.H / 40, 3.1);
    const pad = r + 1;
    return {
      x: Float32Array.from({ length: N }, (_, i) => pad + pts[i][0] * (dots.W - 2 * pad)),
      y: Float32Array.from({ length: N }, (_, i) => pad + pts[i][1] * (dots.H - 2 * pad)),
      r,
    };
  };
  dots.size();
  dots.colors(paletteColors());
  let from = null;
  try {
    from = sessionStorage.getItem("rusmlai-shape");
    sessionStorage.setItem("rusmlai-shape", name);
  } catch {
    // Storage blocked: the dots start in this page's shape
  }
  if (Dots.moving && shapes[from] && from !== name) {
    dots.to(place(from), true);
    setTimeout(() => dots.to(place(name)), 180);
  } else {
    dots.to(place(name), true);
  }
  addEventListener("resize", () => {
    dots.size();
    dots.to(place(name), true);
  });
  addEventListener("rusmlai-theme", () => dots.colors(paletteColors()));
}
