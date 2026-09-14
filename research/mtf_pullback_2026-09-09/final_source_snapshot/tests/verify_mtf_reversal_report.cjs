// Run the report's actual filter script against minimal offline DOM ports.
const fs = require('node:fs'), vm = require('node:vm'), assert = require('node:assert/strict');
const page = fs.readFileSync(process.argv[2], 'utf8');
const rows = [...page.matchAll(/<tr data-arch="([^"]+)" data-period="([^"]+)"/g)].map(m => ({dataset:{arch:m[1],period:m[2]},hidden:false}));
const elements = new Map(['arch','period','count'].map(id=>['#'+id,{value:'',textContent:'',callbacks:{},addEventListener(event,f){this.callbacks[event]=f;}}]));
const document = {querySelector:id=>elements.get(id),querySelectorAll:q=>{assert.equal(q,'#variants tbody tr'); return rows;}};
const script=page.match(/<script>([\s\S]*?)<\/script>/)[1];
vm.runInNewContext(script,{document},{timeout:1000});
const count=()=>rows.filter(r=>!r.hidden).length;
const change=(id,value)=>{const e=elements.get('#'+id);e.value=value;e.callbacks.change();};
assert.equal(count(),360); change('arch','H1'); assert.equal(count(),60);
change('period','TestYear'); assert.equal(count(),20); change('arch',''); assert.equal(count(),120);
change('arch','H1_to_M15_H4'); assert.equal(count(),20); change('period',''); assert.equal(count(),60);
change('arch',''); assert.equal(count(),360); assert.match(elements.get('#count').textContent,/360/);
assert.equal((page.match(/<svg /g)||[]).length,2);
console.log(JSON.stringify({status:'PASS',filterChecks:8,allRows:360,embeddedCharts:2,method:'Actual script in offline VM; no browser rendering'}));
