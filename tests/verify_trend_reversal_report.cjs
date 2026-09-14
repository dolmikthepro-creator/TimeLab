// Run the report's actual filter script against minimal offline DOM ports.
const fs = require('node:fs'), vm = require('node:vm'), assert = require('node:assert/strict');
const page = fs.readFileSync(process.argv[2], 'utf8');
const rows = [...page.matchAll(/<tr data-symbol="([^"]+)" data-mode="([^"]+)"/g)].map(m => ({dataset:{symbol:m[1],mode:m[2]},hidden:false}));
const elements = new Map(['symbol','mode','count'].map(id=>['#'+id,{value:'',textContent:'',callbacks:{},addEventListener(event,f){this.callbacks[event]=f;}}]));
const document = {querySelector:id=>elements.get(id),querySelectorAll:q=>{assert.equal(q,'#variants tbody tr'); return rows;}};
const script=page.match(/<script>([\s\S]*?)<\/script>/)[1];
vm.runInNewContext(script,{document},{timeout:1000});
const count=()=>rows.filter(r=>!r.hidden).length;
const change=(id,value)=>{const e=elements.get('#'+id);e.value=value;e.callbacks.change();};
assert.equal(count(),280); change('symbol','USDCHF'); assert.equal(count(),40);
change('mode','structure'); assert.equal(count(),8); change('symbol',''); assert.equal(count(),56);
change('symbol','EURUSD'); assert.equal(count(),8); change('mode',''); assert.equal(count(),40);
change('symbol',''); assert.equal(count(),280); assert.match(elements.get('#count').textContent,/280/);
assert.ok(page.includes('research/trend_reversal_2026-09-08/late_all.csv'));
assert.equal((page.match(/<svg /g)||[]).length,2);
console.log(JSON.stringify({status:'PASS',filterChecks:8,allRows:280,embeddedCharts:2,method:'Actual script in offline VM; no browser rendering'}));
