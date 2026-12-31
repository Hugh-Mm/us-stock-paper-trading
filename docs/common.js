// 四个网页共用的小工具。改了 common.js、common.css 或 chart.js，要把四个网页里的 ?v= 加一，否则浏览器会把新网页和缓存里的旧文件配在一起。
const $ = id => document.getElementById(id);
const FAILED = "数据读取失败，请检查网络后刷新。";

const signed = (v, d = 0) => { const r = +v.toFixed(d); return (r > 0 ? "+" : r < 0 ? "−" : "") + Math.abs(r).toFixed(d); };
const pct = (v, d = 2) => signed(v * 100, d) + "%";
const usd = (v, d = 2) => (v < 0 ? "−$" : "$") + Math.abs(v).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });

const time = (ts, opts, zone = "Asia/Shanghai") => new Date(ts).toLocaleString("zh-CN", { hourCycle: "h23", timeZone: zone, ...opts });
const day = (ts, zone) => time(ts, { year: "numeric", month: "2-digit", day: "2-digit" }, zone);
const minute = ts => time(ts, { year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" });

// 读不到就返回 null，由各页决定缺了这一份还能显示什么
const get = name => fetch(`data/${name}.json?t=${Date.now()}`).then(r => r.ok ? r.json() : null).catch(() => null);

function el(tag, content, attrs = {}) {
  const node = document.createElement(tag);
  if (content instanceof Node) node.append(content); else if (content != null) node.textContent = content;
  for (const k in attrs) node.setAttribute(k, attrs[k]);
  return node;
}
// rows 每行一个数组；detail(序号) 返回这一行下面的补充说明；empty 是没有内容时的说明
function table(id, heads, rows, { empty = "暂无", detail } = {}) {
  const top = el("thead"), body = el("tbody"), head = el("tr");
  head.append(...heads.map(h => el("th", h, { scope: "col" })));
  top.append(head);
  rows.forEach((r, i) => {
    const row = el("tr"), more = detail && detail(i);
    row.append(...r.map(c => el("td", c)));
    body.append(row);
    if (more) { row.className = "more"; const below = el("tr"); below.append(el("td", more, { class: "detail", colspan: heads.length })); body.append(below); }
  });
  if (!rows.length) { const row = el("tr"); row.append(el("td", empty, { colspan: heads.length })); body.append(row); }
  $(id).replaceChildren(top, body);
}
// 一排按钮，选中一个；options 每项 [名称, 值]
function choices(id, options, pick, first = 0) {
  const buttons = options.map(([name, value], i) => {
    const b = el("button", name, { type: "button", "aria-pressed": i === first });
    b.onclick = () => { buttons.forEach(o => o.setAttribute("aria-pressed", o === b)); pick(value); };
    return b;
  });
  $(id).replaceChildren(...buttons);
  pick(options[first][1]);
}
// 页面顶部的提醒：data 是带 ts、notes、freeze 的账户文件，超过 days 天没更新也提醒
function remind(data, days) {
  const idle = (Date.now() - data.ts) / 864e5, notes = [...data.notes];
  if (data.freeze && data.freeze.changed.length) notes.unshift(`规则和冻结时不一样：${data.freeze.changed.join("、")}`);
  if (idle > days) notes.unshift(`已经 ${Math.floor(idle)} 天没有更新，请到 GitHub 的 Actions 页面查看运行情况。`);
  $("notes").hidden = !notes.length;
  $("notes").replaceChildren(...notes.map(n => el("p", "⚠ " + n)));
}

// 网页放了一小时以上再切回来，自动刷新，免得看到旧数据
const opened = Date.now();
document.addEventListener("visibilitychange", () => { if (!document.hidden && Date.now() - opened > 36e5) location.reload(); });
