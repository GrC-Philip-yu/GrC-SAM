/* CPU interaction smoke tests; a minimal DOM/canvas stand-in, not browser QA. */
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const ROOT = path.resolve(__dirname, '..');
const html = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8');
const data = JSON.parse(fs.readFileSync(path.join(ROOT, 'provenance.json'), 'utf8'));
const checks = [];
const check = (name, fn) => {fn(); checks.push({name, status: 'PASS'});};
const ids = new Map();
let drawCalls = 0, downloadCalls = 0;
const context = new Proxy({}, {get: (target, key) => key in target ? target[key] : (...args) => {if (key === 'drawImage') drawCalls++;}, set: (t,k,v) => (t[k]=v,true)});
class Element {
  constructor(id='',attrs={}) {this.id=id;this.attrs=attrs;this.style={};this.hidden=false;this.innerHTML='';this.textContent='';this.value='';this.checked=true;this.disabled=false;this.width=0;this.height=0;this.clientWidth=900;this.clientHeight=420;this.dataset={};this.events={};this.classes=new Set((attrs.class||'').split(' '));this.classList={contains:x=>this.classes.has(x),toggle:(x,yes)=>yes?this.classes.add(x):this.classes.delete(x)};}
  addEventListener(name,fn){(this.events[name]??=[]).push(fn);}
  setAttribute(name,value){this.attrs[name]=String(value);}
  getAttribute(name){return this.attrs[name];}
  getContext(){return context;}
  getBoundingClientRect(){return {left:0,top:0,width:this.clientWidth,height:this.clientHeight};}
  emit(name,extra={}){for(const fn of this.events[name]||[])fn({target:this,...extra});}
  append(){}
  click(){downloadCalls++;this.emit('click');}
  remove(){}
  toBlob(fn){fn(new Blob(['png']));}
}
for(const m of html.matchAll(/<[^>]+\bid="([^"]+)"[^>]*>/g)){
  const attrs=Object.fromEntries([...m[0].matchAll(/([\w-]+)="([^"]*)"/g)].map(x=>[x[1],x[2]]));
  ids.set(m[1],new Element(m[1],attrs));
}
ids.get('dataset-filter').value='all';
const makeButtons = attr => [...html.matchAll(new RegExp(`<button[^>]*${attr}="([^"]+)"[^>]*>`, 'g'))].map(m=>{
  const attrs=Object.fromEntries([...m[0].matchAll(/([\w-]+)="([^"]*)"/g)].map(x=>[x[1],x[2]]));
  const e=new Element('',attrs);e.dataset[attr.replace('data-','')]=m[1];return e;
});
const modeButtons=makeButtons('data-mode'),resultButtons=makeButtons('data-result');
const nav=['explore','method','results'].map(name=>{const e=new Element();e.hash='#'+name;return e;});
const arch=new Element();
const document={getElementById:id=>ids.get(id),createElement:()=>new Element(),body:new Element(),querySelector:selector=>selector==='.method-figure img'?arch:null,querySelectorAll:selector=>{
  if(selector==='[data-mode]')return modeButtons;
  if(selector==='[data-result]')return resultButtons;
  if(selector==='.primary-nav a')return nav;
  if(selector==='.view')return ['explore','method','results'].map(x=>ids.get(x));
  if(selector==='[data-sample]')return [...ids.get('samples').innerHTML.matchAll(/data-sample="([^"]+)"/g)].map(m=>{const e=new Element();e.dataset.sample=m[1];return e;});
  return [];
}};
const location={hash:''},events={};
const window={GRC_DATA:data,devicePixelRatio:1,addEventListener:(name,fn)=>events[name]=fn};
class ImageStandIn{set src(value){this._src=value;queueMicrotask(()=>this.onload?.());}}
const sandbox={window,document,location,Image:ImageStandIn,ResizeObserver:class{constructor(fn){this.fn=fn;}observe(){this.fn();}},requestAnimationFrame:fn=>fn(),setTimeout:()=>0,clearTimeout(){},setInterval:()=>1,clearInterval(){},Blob,URL:{createObjectURL:()=> 'blob:test',revokeObjectURL(){}},console,Intl,Map,Promise};
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(path.join(ROOT,'app.js'),'utf8'),sandbox,{filename:'app.js'});
const tick=()=>new Promise(resolve=>setImmediate(resolve));
(async()=>{
  await tick();await tick();
  check('Eight real saved examples',()=>assert.equal(data.samples.length,8));
  check('Dataset coverage',()=>assert.equal(new Set(data.samples.map(s=>s.dataset)).size,3));
  check('Failure example is retained',()=>assert.ok(data.samples.some(s=>s.metrics.final<s.metrics.initial)));
  check('Initial example loaded',()=>assert.equal(ids.get('image-stage').attrs['aria-busy'],'false'));
  check('Mask canvas draws actual assets',()=>assert.ok(drawCalls>=3));
  check('Published example IoUs displayed',()=>assert.equal(ids.get('initial-iou').textContent,'0.6604'));
  check('Missing trace not fabricated',()=>assert.match(ids.get('decision-stats').innerHTML,/not saved/));
  modeButtons.find(b=>b.dataset.mode==='decisions').emit('click');
  check('Missing trace disclosed in viewer',()=>assert.equal(ids.get('trace-unavailable').hidden,false));
  ids.get('dataset-filter').value='COCO2017';ids.get('dataset-filter').emit('change');await tick();await tick();
  check('Dataset filtering selects matching case',()=>assert.match(ids.get('case-dataset').textContent,/COCO2017/));
  ids.get('dataset-filter').value='BIG';ids.get('dataset-filter').emit('change');await tick();await tick();
  check('BIG native / preview scale disclosed',()=>assert.match(ids.get('pixel-scope').textContent,/preview/));
  check('Real decision trace available',()=>assert.doesNotMatch(ids.get('decision-stats').innerHTML,/not saved/));
  check('Actual child levels populated',()=>assert.match(ids.get('level-select').innerHTML,/Children/));
  ids.get('level-select').value='1';ids.get('level-select').emit('change');
  check('Level selection uses selected trace depth',()=>assert.match(ids.get('stage-left').innerHTML,/t = 1/));
  modeButtons.find(b=>b.dataset.mode==='compare').emit('click');ids.get('compare-slider').value='72';ids.get('compare-slider').emit('input');
  check('Comparison slider updates divider',()=>assert.equal(ids.get('compare-divider').style.left,'72%'));
  ids.get('mask-toggle').checked=false;ids.get('mask-toggle').emit('change');ids.get('zoom-toggle').emit('click');
  check('Full-image fit toggle updates state',()=>assert.equal(ids.get('zoom-toggle').attrs['aria-pressed'],'false'));
  modeButtons.find(b=>b.dataset.mode==='changes').emit('click');
  check('All four repair categories rendered',()=>assert.match(ids.get('viewer-legend').innerHTML,/Incorrect REM/));
  location.hash='#method';events.hashchange();
  check('Method navigation works',()=>assert.equal(ids.get('method').classList.contains('active'),true));
  check('Current vector architecture used',()=>assert.equal(arch.src,'assets/architecture.svg'));
  location.hash='#results';events.hashchange();resultButtons.find(b=>b.dataset.result==='voc').emit('click');
  check('VOC zero-shot caveat preserved',()=>assert.match(ids.get('benchmark-caveat').textContent,/Zero-shot/));
  check('Benchmark values match manuscript',()=>assert.match(ids.get('results-table').innerHTML,/0.7993/));
  ids.get('download-data').emit('click');
  check('Evidence JSON download works',()=>assert.equal(downloadCalls,1));
  for(const s of data.samples){
    for(const asset of [s.image,s.thumbnail,...Object.values(s.masks)])assert.ok(fs.existsSync(path.join(ROOT,asset)),asset);
    for(const n of s.trace)assert.ok(['A','R','D'].includes(n.action));
  }
  check('All saved asset references exist',()=>assert.ok(true));
  check('GrC-SAM2 branding is consistent',()=>{
    const html=fs.readFileSync(path.join(ROOT,'index.html'),'utf8');
    assert.match(html,/<title>GrC-SAM2/);
    assert.match(ids.get('baseline-stats').innerHTML,/GrC-SAM2/);
  });
  check('Reviewer documents are present',()=>{
    for(const f of ['GrC_SAM2_Demo_Guide.pdf','assets/paper.pdf','assets/supplementary.pdf'])
      assert.ok(fs.existsSync(path.join(ROOT,f)),f);
  });
  const report={status:'PASS',cpu_checks:checks.length,checks,browser_visual_qa:'NOT_RUN: Browser plugin returned no available browsers',model_loads:0,gpu_calls:0,source_model_modifications:0};
  fs.writeFileSync(path.join(ROOT,'TEST_RESULTS.json'),JSON.stringify(report,null,2)+'\n');
  console.log(JSON.stringify(report,null,2));
})().catch(error=>{console.error(error);process.exitCode=1;});
