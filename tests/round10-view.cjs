// Exercise the shipped selector code in a small CPU-only DOM. No browser dependency.
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");
const assert = require("node:assert/strict");
const doc = fs.readFileSync(path.join(__dirname, "../experiments/round10/index.html"), "utf8");
class Element {
  constructor() { this.children=[]; this.style={}; this.dataset={}; }
  get cells(){return this.children}
  append(...elements){ this.children.push(...elements) }
  replaceChildren(){ this.children=[] }
  add(e){this.append(e); if(this.value===undefined) this.value=e.value}
  insertRow(){const t=new Element();this.append(t);return t}
  insertCell(){return this.insertRow()}
}
const cases = Array.from(doc.matchAll(/data-case="([^"]+)"/g), m=>({dataset:{case:m[1]}}));
const tree = Object.fromEntries(Array.from(doc.matchAll(/ id="([^"]+)"/g),m=>[m[1],new Element()]));
tree.archive.textContent=doc.match(/<script id="archive" type="application\/json">([\s\S]*?)<\/script>/)[1];
const archive=JSON.parse(tree.archive.textContent);
const dom={getElementById:id=>tree[id],createElement:()=>new Element(),querySelectorAll:()=>cases,querySelector:()=>cases[0]};
vm.runInNewContext(doc.match(/<script>([\s\S]*?)<\/script>/)[1],
  {document:dom,Option:class {constructor(label,value){this.value=value}}});
assert.equal(cases.length,4);
assert.equal(tree.win.children.length,72);
assert.equal(tree.pair.children.length,14);
assert.equal(tree.stat.children[3].children[1].textContent,112);
for(const button of cases){
  button.onclick();
  assert.equal(tree.win.value+"|"+tree.pair.value,button.dataset.case);
}
let n=0;
for(const w of tree.win.children){
  tree.win.value=w.value;
  tree.win.onchange();
  for(const p of tree.pair.children){
    tree.pair.value=p.value;
    tree.pair.onchange();
    const rows=tree.people.children;
    assert.equal(rows.length,8);
    const expected=archive[w.value].pairs[p.value];
    const saved=rows.map(e=>Number(e.cells[3].textContent));
    assert.equal(saved.reduce((a,b)=>a+b,0),expected.net);
    assert.equal(tree.stat.children[0].children[1].textContent,expected.G);
    assert.equal(tree.stat.children[1].children[1].textContent,expected.C);
    assert.equal(tree.stat.children[3].children[1].textContent,Math.max(0,...saved.map(v=>-v)));
    assert.equal(tree.stat.children[4].children[1].textContent,expected.G?
      (100*(expected.C/expected.G)).toFixed(1)+"%":"无定义");
    assert.ok(fs.existsSync(path.resolve(__dirname,"../experiments/round10",tree.ref.href)));
    n++;
  }
}
console.log(n,"views; all identity rows, links and summary totals agree");
