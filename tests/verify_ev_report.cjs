// Offline functional checks of the generated report's actual script.
// Minimal DOM ports; no browser, network, rendering or file navigation.
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const html = fs.readFileSync(process.argv[2], 'utf8');
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const elements = new Map();
for (const match of html.matchAll(/\bid="([^"]+)"/g)) {
  elements.set(match[1], {value:'', innerHTML:'', textContent:'', callbacks:{},
    addEventListener(event, callback) {this.callbacks[event] = callback;}});
}
for (const match of html.matchAll(/<select id="([^"]+)">\s*<option value="([^"]+)"/g)) {
  elements.get(match[1]).value = match[2];
}
const document = {getElementById:id=>elements.get(id), createElement:()=>({className:'',innerHTML:''})};
vm.runInNewContext(script, {document, console}, {timeout:10000});
const count = () => (elements.get('rows').innerHTML.match(/data-detail=/g)||[]).length;
const set = (id,value) => {const e=elements.get(id);e.value=value;e.callbacks[id==='search'?'input':'change']();};
assert.equal(count(),9,'frozen five plus per-TF leaders');
set('scope','passed'); assert.equal(count(),4,'four development economic passes');
set('scope','all'); assert.equal(count(),270,'all trials including unavailable cells remain visible');
set('tf','D1'); assert.equal(count(),54);
set('search','pullback'); assert.equal(count(),9);
const ranks=()=>[...elements.get('rows').innerHTML.matchAll(/data-detail="([^"]+)"/g)].map(m=>m[1]);
const before=ranks(); const values=elements.get('rows').innerHTML;
set('cost','net_atr'); assert.deepEqual(ranks(),before,'cost toggle cannot change frozen ranking');
assert.notEqual(elements.get('rows').innerHTML,values,'cost toggle updates EV values');
assert.equal(elements.get('evhead').textContent,'EV позднего, ATR');
set('search','no-such-pattern');assert.equal(count(),0);assert.match(elements.get('rows').innerHTML,/Нет совпадений/);
set('search','');set('scope','frozen');
const key=ranks()[0];let inserted;
const row={nextElementSibling:null,after(element){inserted=element;}};
const attributes={};const button={dataset:{detail:key},closest:()=>row,setAttribute:(k,v)=>attributes[k]=v};
elements.get('rows').callbacks.click({target:{closest:()=>button}});
assert.match(inserted.innerHTML,/Train/);assert.match(inserted.innerHTML,/OldTest/);
assert.match(inserted.innerHTML,/CI 95% EV2/);assert.equal(attributes['aria-expanded'],'true');
assert.equal((elements.get('benchmark').innerHTML.match(/<tr>/g)||[]).length,8);
console.log(JSON.stringify({status:'PASS',checks:15,method:'Actual report script in offline VM with minimal DOM ports; not visual/browser QA',initialRows:9,allRows:270,economicPass:4}));
