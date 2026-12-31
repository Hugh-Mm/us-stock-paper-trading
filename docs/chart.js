// 折线图：模拟盘和规则对比两个网页共用，依赖 common.js。points 每行 [时间, 值, 值…]；series 每项 [名称, 颜色变量, 列号]。
function svg(tag, attrs, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const k in attrs) node.setAttribute(k, attrs[k]);
  if (text != null) node.textContent = text;
  return node;
}
function ticks(lo, hi, n) {
  const raw = (hi - lo) / n, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map(m => m * mag).find(s => s >= raw), out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-6; v += step) out.push(v);
  return out;
}
function draw(plot, points, series) {
  const W = plot.clientWidth || 600, H = 280, L = 58, R = 14, T = 10, B = 26;
  if (points.length < 2) { plot.replaceChildren(el("p", "这段时间的记录还太少，画不出线。", { class: "muted" })); return; }
  const lines = series.filter(([, , k]) => points.some(p => p[k] != null));
  let lo = Infinity, hi = -Infinity;
  for (const p of points) for (const [, , k] of lines) if (p[k] != null) { lo = Math.min(lo, p[k]); hi = Math.max(hi, p[k]); }
  const pad = Math.max((hi - lo) * .08, hi * .001); lo -= pad; hi += pad;
  const t0 = points[0][0], t1 = points.at(-1)[0];
  const x = t => L + (t - t0) / (t1 - t0) * (W - L - R), y = v => T + (hi - v) / (hi - lo) * (H - T - B);
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", tabindex: 0,
    "aria-label": "权益曲线，按左右方向键逐点查看；下方有表格" });
  for (const v of ticks(lo, hi, 4)) {
    root.append(svg("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: "var(--line)" }),
      svg("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end" }, v.toLocaleString("en-US", { maximumFractionDigits: 0 })));
  }
  const count = Math.max(2, Math.min(5, Math.floor(W / 150))), short = t1 - t0 < 3 * 864e5;
  for (let i = 0; i < count; i++) {
    const t = t0 + (t1 - t0) * i / (count - 1);
    root.append(svg("text", { x: x(t), y: H - 6, "text-anchor": i === 0 ? "start" : i === count - 1 ? "end" : "middle" },
      time(t, short ? { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit" } : { month: "numeric", day: "numeric" })));
  }
  const path = k => {  // 缺数据的地方断开
    let pen = "M", d = "";
    for (const p of points) { if (p[k] == null) pen = "M"; else { d += pen + x(p[0]).toFixed(1) + " " + y(p[k]).toFixed(1); pen = "L"; } }
    return d;
  };
  for (const [, color, k] of [...lines].reverse())
    root.append(svg("path", { d: path(k), fill: "none", stroke: `var(${color})`, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }));
  const cross = svg("g", { visibility: "hidden" }), hair = svg("line", { y1: T, y2: H - B, stroke: "var(--ink-2)" });
  const dots = lines.map(([, c]) => svg("circle", { r: 4, fill: `var(${c})`, stroke: "var(--surface)", "stroke-width": 2 }));
  cross.append(hair, ...dots); root.append(cross);
  const tip = el("div", null, { id: "tip", hidden: "" });
  let at = points.length - 1;
  const show = i => {
    at = i; const p = points[i], px = x(p[0]);
    hair.setAttribute("x1", px); hair.setAttribute("x2", px);
    dots.forEach((d, j) => { const v = p[lines[j][2]]; d.setAttribute("cx", px); d.setAttribute("cy", v == null ? -9 : y(v)); });
    cross.setAttribute("visibility", "visible");
    tip.replaceChildren(el("div", minute(p[0]), { class: "muted" }), ...lines.filter(([, , k]) => p[k] != null).map(([name, c, k]) => {
      const row = el("div"); row.append(el("span", null, { class: "key", style: `background:var(${c})` }), el("b", usd(p[k])),
        el("span", " " + name, { class: "muted" })); return row; }));
    tip.hidden = false;
    tip.style.left = Math.max(0, Math.min(W - tip.offsetWidth, px > W / 2 ? px - tip.offsetWidth - 12 : px + 12)) + "px";
  };
  const hide = () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); };
  const move = e => {
    const t = t0 + (e.clientX - root.getBoundingClientRect().left - L) / (W - L - R) * (t1 - t0);
    let a = 0, b = points.length - 1;
    while (b - a > 1) { const m = (a + b) >> 1; points[m][0] < t ? a = m : b = m; }
    show(t - points[a][0] < points[b][0] - t ? a : b);
  };
  root.addEventListener("pointermove", move);
  root.addEventListener("pointerdown", move);
  // 手指松开也会触发 pointerleave，所以只有鼠标移走才收起；手指点别处或滑动页面时收起
  root.addEventListener("pointerleave", e => { if (e.pointerType === "mouse") hide(); });
  root.addEventListener("pointercancel", hide);
  root.addEventListener("focus", () => show(at));
  root.addEventListener("blur", hide);
  root.addEventListener("keydown", e => {
    const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (d) { e.preventDefault(); show(Math.max(0, Math.min(points.length - 1, at + d))); }
  });
  plot.collapse = hide;
  plot.replaceChildren(root, tip);
}
addEventListener("pointerdown", e => { const plot = $("plot"); if (plot && plot.collapse && !plot.contains(e.target)) plot.collapse(); });

// 带时间范围和图例的曲线：line(选中的列号) 返回 series，names 是图例按钮 [名称, 列号]，黑线固定不进图例
function curve(history, names, line, first = 0) {
  let days = 0, focus = names[first][1], width = innerWidth;
  const end = history.at(-1)[0], redraw = () => draw($("plot"), days ? history.filter(p => p[0] >= end - days * 864e5) : history, line(focus));
  choices("legend", names, k => { focus = k; redraw(); }, first);
  choices("ranges", [["全部", 0], ["30 天", 30], ["7 天", 7]], d => { days = d; redraw(); });
  addEventListener("resize", () => { if (innerWidth !== width) { width = innerWidth; redraw(); } });
}
