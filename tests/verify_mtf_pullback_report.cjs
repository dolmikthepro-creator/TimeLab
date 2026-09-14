// Exercise the actual saved HTML filter and check report data links offline.
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),assert=require('node:assert/strict');
const filename=process.argv[2],page=fs.readFileSync(filename,'utf8');
const rows=[...page.matchAll(/<tr data-arch="([^"]+)" data-period="([^"]+)"/g)].map(m=>({dataset:{arch:m[1],period:m[2]},hidden:false}));
const elements=new Map(['arch','period','count'].map(id=>['#'+id,{value:'',textContent:'',callbacks:{},addEventListener(e,f){this.callbacks[e]=f;}}]));
const document={querySelector:id=>elements.get(id),querySelectorAll:q=>{assert.equal(q,'#variants tbody tr');return rows;}};
vm.runInNewContext(page.match(/<script>([\s\S]*?)<\/script>/)[1],{document},{timeout:1000});
const count=()=>rows.filter(r=>!r.hidden).length;
const change=(id,value)=>{const e=elements.get('#'+id);e.value=value;e.callbacks.change();};
assert.equal(count(),216);change('arch','relaxed_limit50');assert.equal(count(),24);
change('period','TestYear');assert.equal(count(),8);change('arch','');assert.equal(count(),72);
change('arch','none_market');assert.equal(count(),8);change('period','');assert.equal(count(),24);
change('arch','');assert.equal(count(),216);assert.match(elements.get('#count').textContent,/216 из 216/);
assert.equal((page.match(/<svg /g)||[]).length,3);assert.doesNotMatch(page,/__[A-Z_]+__/);
let localLinks=0;
for(const [,href] of page.matchAll(/<a href="([^"]+)"/g)){
  if(href.startsWith('#')){assert.ok(page.includes('id="'+href.slice(1)+'"'));continue;}
  if(href.startsWith('http'))continue;
  assert.ok(fs.existsSync(path.resolve(path.dirname(filename),href)),href);localLinks++;
}
for(const expected of ['$1 085,76','$1 003,13','$1 136,58','$1 040,36','$993,84','$992,16'])assert.ok(page.includes(expected),expected);
console.log(JSON.stringify({status:'PASS',filterChecks:8,allRows:216,embeddedCharts:3,localLinks,method:'Actual script in offline VM; no browser rendering'}));
