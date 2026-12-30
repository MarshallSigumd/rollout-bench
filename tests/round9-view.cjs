/* Offline DOM contract for the generated, portable report. Run with Node.js. */
const fs = require('node:fs')
const assert = require('node:assert/strict')
const vm = require('node:vm')
const markup = fs.readFileSync('experiments/round9/index.html','utf8')
const script = markup.split('<script>')[1].split('</script>')[0]
const element = () => ({
  children: [], value: '', innerHTML: '', textContent: '',
  add(child) { this.children.push(child) },
  appendChild(child) { this.children.push(child) },
  replaceChildren() { this.children = [] },
  setAttribute(name, value) { this[name] = value }
})
const elements = Object.fromEntries([...markup.matchAll(/ id="([^"]+)"/g)].map(r=>[r[1],element()]))
const context = {
  document: {getElementById: k=>elements[k], createElement: element},
  Option: function (text,value) { this.text=text; this.value=value }
}
vm.runInNewContext(script,context,{timeout:3000})
assert.equal(elements.window.children.length,80)
assert.equal(elements.quick.children.length,4)
for(const e of elements.quick.children) {
  e.onclick()
  assert.equal(e['aria-pressed'],'true')
}
let comparisons=0
for (const option of elements.window.children) {
  elements.window.value = option.value
  elements.window.onchange()
  for (const key of elements.mode.children) {
    elements.mode.value = key.value
    elements.mode.onchange()
    assert.equal(elements.people.innerHTML.split('<tr>').length,9)
    for (const tag of ['people','proof','totals','status','lim']) {
      assert.doesNotMatch(elements[tag].innerHTML+elements[tag].textContent,/undefined|NaN/)
    }
    ++comparisons
  }
}
console.log('80 historical windows, 4 shortcuts,',comparisons,'selectable comparisons')
