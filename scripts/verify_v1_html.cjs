// Dependency-free execution check for the standalone report's actual selector code.
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const file = process.argv[2] || 'results/v1_release/REPORT.html';
const page = fs.readFileSync(file, 'utf8');
function element(value = '') { return { value, children: [], textContent: '', append(...x) { this.children.push(...x); }, replaceChildren(...x) { this.children = x; }, addEventListener() {} }; }
const nodes = Object.fromEntries(['family', 'task', 'bits', 'method', 'thead', 'tbody', 'count'].map(id => [id, element(id === 'family' ? 'distillation' : 'all')]));
const context = { document: { getElementById: id => nodes[id], createElement: () => element() }, Option: function(label, value) { return { textContent: label, value }; } };
vm.createContext(context);
const script = page.match(/<script>([\s\S]*?)<\/script>/)[1];
vm.runInContext(script, context);
assert.equal(nodes.tbody.children.length, 16);
nodes.family.value = 'deployment'; vm.runInContext('render(true)', context); assert.equal(nodes.tbody.children.length, 69);
nodes.task.value = 'push'; nodes.bits.value = '4'; nodes.method.value = 'ort_packed4'; vm.runInContext('render()', context); assert.equal(nodes.tbody.children.length, 1);
nodes.task.value = 'all'; nodes.bits.value = 'all'; nodes.family.value = 'historical'; nodes.method.value = 'all'; vm.runInContext('render(true)', context); assert.ok(nodes.tbody.children.length > 30);
assert.equal((page.match(/data:video\/mp4;base64,/g) || []).length, 5);
assert.equal((page.match(/data:image\/png;base64,/g) || []).length, 11);
assert.ok(!/<script[^>]+src=|<link[^>]+href=/.test(page));
console.log('PASS: actual embedded JavaScript, family/task/precision/method filters, 69 deployment rows, 11 figures, 5 embedded videos; no external runtime dependency');
