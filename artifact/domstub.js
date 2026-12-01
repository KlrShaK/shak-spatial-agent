// Minimal DOM stand-in: runs the page script once to catch load-time and selection errors (no rendering).
const fs = require("fs");
class CL { constructor() { this.s = new Set(); } add(...a) { a.forEach(x => this.s.add(x)); } remove(...a) { a.forEach(x => this.s.delete(x)); } toggle(x, on) { (on === undefined ? !this.s.has(x) : on) ? this.s.add(x) : this.s.delete(x); } contains(x) { return this.s.has(x); } }
class El {
  constructor(tag) { this.tag = tag; this.children = []; this.attrs = {}; this.classList = new CL(); this.dataset = {}; this._html = ""; this.style = {}; this.hidden = false; }
  setAttribute(k, v) { this.attrs[k] = String(v); if (k.startsWith("data-")) this.dataset[k.slice(5)] = String(v); }
  appendChild(c) { this.children.push(c); return c; }
  addEventListener() {} querySelectorAll() { return []; } querySelector() { return new El("div"); } scrollIntoView() {}
  set innerHTML(v) { this._html = v; this.children = []; } get innerHTML() { return this._html; }
}
const byId = {};
global.document = { getElementById: id => (byId[id] ||= new El("div")), createElement: t => new El(t), createElementNS: (n, t) => new El(t),
  querySelectorAll: s => s === ".seg button" ? ["all", "vlm4d", "dsi"].map(b => { const e = new El("button"); e.dataset.bench = b; return e; }) : [] };
global.localStorage = { getItem: () => null, setItem: () => {} };
global.matchMedia = () => ({ matches: false });
global.fetch = async () => ({ ok: false, status: 0 });
const src = fs.readFileSync(process.argv[2], "utf8");
const m = [...src.matchAll(/<script>([\s\S]*?)<\/script>/g)];
eval(m[m.length - 1][1] + `
;const show = () => console.log(JSON.stringify(sel), "->", pool().length, "matching,", document.getElementById("exlist").children.length, "shown");
show();
select("t:entity_track"); show();
select("k:relative_position"); show();
select("t:relative_position"); show();
select("t:relative_position"); show();
select("k:relative_position"); show();
select("f:spatial"); show();
select("t:census"); show();
dropLevel("all"); show();
for (const k of nodes.map(x => x.key)) { select(k); }
console.log("LOAD_OK", nodes.length, "nodes");`);
