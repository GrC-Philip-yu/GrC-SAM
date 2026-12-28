/* Saved-result viewer only. No model, inference service, or generated actions. */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const DATA = window.GRC_DATA;
  if (!DATA?.samples?.length) {
    $('loading').textContent = 'Example assets are unavailable. Run the CPU asset exporter.';
    return;
  }
  const C = { A: '#54856c', R: '#cd7655', D: '#d19b40', add: '#179189', rem: '#587ec7', badAdd: '#d26e49', badRem: '#b74675' };
  const state = { sample: DATA.samples[0], mode: 'compare', split: 50, mask: true, fit: true, level: 0, images: {}, generation: 0, timer: null, selected: null, transform: null };
  const canvas = $('viewer');
  const ctx = canvas.getContext('2d');
  const format = new Intl.NumberFormat('en-US');
  const icons = () => window.lucide?.createIcons();
  const imageCache = new Map();
  const loadImage = src => {
    if (!imageCache.has(src)) imageCache.set(src, new Promise((resolve, reject) => {
      const image = new Image(); image.onload = () => resolve(image); image.onerror = () => reject(new Error(`Missing asset: ${src}`)); image.src = src;
    }));
    return imageCache.get(src);
  };
  const pp = value => `${value >= 0 ? '+' : ''}${value.toFixed(2)}`;
  const safe = value => String(value).replace(/[&<>"']/g, s => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[s]));
  function toast(message) {
    $('toast').textContent = message; $('toast').hidden = false;
    clearTimeout(toast.timer); toast.timer = setTimeout(() => $('toast').hidden = true, 3500);
  }
  function stopPlayback() {
    clearInterval(state.timer); state.timer = null;
    $('play-levels').innerHTML = '<i data-lucide="play"></i>'; $('play-levels').setAttribute('aria-label', 'Play recorded levels'); icons();
  }
  function sampleList() {
    const filter = $('dataset-filter').value;
    const samples = DATA.samples.filter(s => filter === 'all' || s.dataset === filter);
    $('sample-count').textContent = `${samples.length} instances`;
    $('samples').innerHTML = samples.map(s => {
      const delta = 100 * (s.metrics.final - s.metrics.initial);
      return `<button role="listitem" class="sample-item ${s.id === state.sample.id ? 'selected' : ''}" data-sample="${s.id}" aria-pressed="${s.id === state.sample.id}"><img src="${s.thumbnail}" alt="${safe(s.subject)}" loading="lazy"><span class="sample-copy"><strong>${safe(s.subject)}</strong><small>${s.dataset === 'PASCAL VOC 2012' ? 'VOC 2012' : s.dataset} · ${s.traceAvailable ? 'Trace saved' : 'Masks saved'}</small><em class="${delta < 0 ? 'negative' : ''}">${pp(delta)} pp IoU</em></span></button>`;
    }).join('');
    document.querySelectorAll('[data-sample]').forEach(button => button.addEventListener('click', () => selectSample(button.dataset.sample)));
  }
  async function selectSample(id) {
    const next = DATA.samples.find(s => s.id === id); if (!next) return;
    stopPlayback(); state.sample = next; state.selected = null; state.level = 0;
    const generation = ++state.generation;
    $('image-stage').setAttribute('aria-busy', 'true'); $('loading').textContent = 'Loading saved example'; $('loading').hidden = false;
    $('case-dataset').textContent = `${next.dataset.toUpperCase()} / ${next.tag.toUpperCase()}`;
    $('case-title').textContent = next.title;
    sampleList(); metrics(); details(); levelOptions(); syncMode();
    try {
      const base = `assets/${next.id}/`;
      const entries = await Promise.all(['image.jpg', 'initial_overlay.png', 'final_overlay.png', 'gt_overlay.png', 'changes.png'].map(async name => [name, await loadImage(base + name)]));
      if (generation !== state.generation) return;
      state.images = Object.fromEntries(entries); $('loading').hidden = true; $('image-stage').setAttribute('aria-busy', 'false'); draw();
    } catch (error) {
      if (generation !== state.generation) return;
      state.images = {}; $('loading').textContent = error.message; $('image-stage').setAttribute('aria-busy', 'false');
    }
  }
  function metrics() {
    const s = state.sample, m = s.metrics, delta = 100 * (m.final - m.initial);
    $('initial-iou').textContent = m.initial.toFixed(4); $('final-iou').textContent = m.final.toFixed(4);
    $('initial-bar').style.width = `${m.initial * 100}%`; $('final-bar').style.width = `${m.final * 100}%`;
    $('delta-iou').textContent = pp(delta); $('delta-iou').style.color = delta < 0 ? '#b45852' : 'var(--teal)';
    $('edited-pixels').textContent = format.format(Object.values(s.changes).reduce((a, b) => a + b, 0));
    $('pixel-scope').textContent = s.pixelGrid === 'native' ? 'native image grid' : 'exported preview grid';
    $('image-resolution').textContent = `${s.nativeShape[1]} × ${s.nativeShape[0]}${s.pixelGrid !== 'native' ? ' native · scaled preview' : ' native pixels'}`;
    $('sample-id').textContent = s.id; $('sample-id-short').textContent = s.id;
    $('source-path').textContent = s.provenance;
    $('metric-note').textContent = `IoU values are from the saved qualitative bundle metadata. Pixel counts use the ${s.pixelGrid} grid. Examples are selected illustrations, not a random benchmark sample. ${s.operatingPoint}`;
  }
  function details() {
    const s = state.sample;
    const names = { correct_add: ['Correct ADD', C.add], correct_remove: ['Correct REMOVE', C.rem], incorrect_add: ['Incorrect ADD', C.badAdd], incorrect_remove: ['Incorrect REMOVE', C.badRem] };
    $('change-stats').innerHTML = Object.entries(names).map(([k, [name, color]]) => `<div class="change-stat"><b style="background:${color}"></b><span>${name}</span><strong>${format.format(s.changes[k])}</strong></div>`).join('');
    if (s.traceAvailable) {
      const counts = s.trace.reduce((acc, node) => {acc[node.action]++; return acc;}, {A: 0, R: 0, D: 0});
      const rootCount = s.trace.filter(n => n.depth === 0).length;
      const childCount = s.trace.length - rootCount;
      $('decision-stats').innerHTML = `<div class="decision-pills">${Object.entries(counts).map(([key, count]) => `<div class="decision-pill" style="--act:${C[key]}"><span>${key}</span>${format.format(count)}</div>`).join('')}</div><div class="decision-extra"><span>${rootCount} traced roots</span><span>${childCount} child decisions</span></div>`;
      $('decision-note').textContent = 'Root + Child totals, counted from saved decisions. No K=0 instances are counted as Accept.';
    } else {
      $('decision-stats').innerHTML = '<div class="unavailable">Decision trace not saved</div>';
      $('decision-note').textContent = 'Mask endpoints are available. A/R/D actions and candidate locations are not reconstructed from pixel changes.';
    }
    $('baseline-stats').innerHTML = [['initial','Initial mask'],['SAMRefiner++','SAMRefiner++'],['HQ-SAM2','HQ-SAM2'],['b2','Two-way B2'],['final','GrC-SAM2']].filter(([key]) => s.metrics[key] != null).map(([key, label]) => `<div class="baseline-row ${key === 'final' ? 'ours' : ''}"><span>${label}</span><div class="baseline-track"><b style="width:${s.metrics[key] * 100}%"></b></div><strong>${s.metrics[key].toFixed(4)}</strong></div>`).join('');
  }
  function levelOptions() {
    const levels = Object.keys(state.sample.countsByLevel);
    $('level-select').innerHTML = levels.map(level => `<option value="${level}">${level === '0' ? '0 · Roots' : `${level} · Children`}</option>`).join('');
    $('play-levels').disabled = levels.length < 2;
  }
  function syncMode() {
    const m = state.mode, compare = m === 'compare';
    document.querySelectorAll('[data-mode]').forEach(b => b.setAttribute('aria-selected', String(b.dataset.mode === m)));
    $('compare-slider').hidden = !compare; $('compare-divider').hidden = !compare;
    $('mask-toggle').disabled = m === 'decisions' || m === 'changes';
    $('compare-divider').style.left = `${state.split}%`;
    $('level-control').hidden = m !== 'decisions' || !state.sample.traceAvailable;
    $('trace-unavailable').hidden = m !== 'decisions' || state.sample.traceAvailable;
    $('stage-left').hidden = false; $('stage-right').hidden = !compare;
    const labels = {compare: 'Initial <span>M<sub>0</sub></span>', changes: 'Pixel changes <span>M<sub>0</sub> → M<sub>T</sub></span>', decisions: `Recorded decisions <span>t = ${state.level}</span>`, gt: 'Ground truth <span>M*</span>'};
    $('stage-left').innerHTML = labels[m];
    $('native-note').textContent = m === 'decisions' ? 'Shared pre-level state' : state.sample.pixelGrid === 'native' ? 'Native coordinates' : 'Scaled from native coordinates';
    const legend = m === 'decisions' ? [['Accept', C.A],['Revise', C.R],['Defer', C.D]] : m === 'changes' ? [['Correct ADD', C.add],['Correct REM', C.rem],['Incorrect ADD', C.badAdd],['Incorrect REM', C.badRem]] : [['Mask overlay', '#478a99'],['Prediction contour', '#a5b5be']];
    $('viewer-legend').innerHTML = legend.map(([name, color]) => `<span><b style="--color:${color}"></b>${name}</span>`).join('');
    if (m !== 'decisions') { $('grain-tooltip').hidden = true; stopPlayback(); }
    draw();
  }
  function geometry() {
    const s = state.sample, w = canvas.clientWidth, h = canvas.clientHeight;
    const [y0,y1,x0,x1] = state.fit ? s.crop : [0,s.height,0,s.width];
    const scale = Math.min(w / (x1-x0), h / (y1-y0));
    return {w,h,scale,x:(w-(x1-x0)*scale)/2,y:(h-(y1-y0)*scale)/2,x0,y0,cw:x1-x0,ch:y1-y0};
  }
  function draw() {
    if (!state.images['image.jpg'] || !$('explore').classList.contains('active')) return;
    const t = geometry(), dpr = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(t.w*dpr) || canvas.height !== Math.round(t.h*dpr)) {canvas.width = Math.round(t.w*dpr); canvas.height = Math.round(t.h*dpr);}
    ctx.setTransform(dpr,0,0,dpr,0,0); ctx.clearRect(0,0,t.w,t.h); ctx.fillStyle='#ecf0f2'; ctx.fillRect(0,0,t.w,t.h);
    const render = name => ctx.drawImage(state.images[name],t.x0,t.y0,t.cw,t.ch,t.x,t.y,t.cw*t.scale,t.ch*t.scale);
    render('image.jpg'); state.transform = t;
    if (state.mode === 'compare' && state.mask) {
      ctx.save(); ctx.beginPath(); ctx.rect(0,0,t.w*state.split/100,t.h); ctx.clip(); render('initial_overlay.png'); ctx.restore();
      ctx.save(); ctx.beginPath(); ctx.rect(t.w*state.split/100,0,t.w,t.h); ctx.clip(); render('final_overlay.png'); ctx.restore();
    }
    if (state.mode === 'gt' && state.mask) render('gt_overlay.png');
    if (state.mode === 'changes') render('changes.png');
    if (state.mode === 'decisions' && state.sample.traceAvailable) {
      const s = state.sample, sx = s.width/s.nativeShape[1], sy=s.height/s.nativeShape[0];
      for (const n of s.trace.filter(n => n.depth === state.level)) {
        const [y0,y1,x0,x1]=n.owner_bounds;
        const x=t.x+(x0*sx-t.x0)*t.scale, y=t.y+(y0*sy-t.y0)*t.scale;
        const width=(x1-x0)*sx*t.scale, height=(y1-y0)*sy*t.scale;
        ctx.save();ctx.beginPath();ctx.rect(t.x,t.y,t.cw*t.scale,t.ch*t.scale);ctx.clip();
        ctx.globalAlpha = state.selected === n.grain_key ? .5 : .24; ctx.fillStyle=C[n.action]; ctx.fillRect(x,y,width,height);ctx.globalAlpha=1;
        ctx.strokeStyle = state.selected === n.grain_key ? '#ffffff' : C[n.action]; ctx.lineWidth=state.selected===n.grain_key?2:1;ctx.setLineDash(n.action==='D'?[3,2]:[]);ctx.strokeRect(x,y,width,height);ctx.restore();
      }
    }
  }
  $('dataset-filter').addEventListener('change', () => {sampleList(); const first = DATA.samples.find(s => $('dataset-filter').value === 'all' || s.dataset === $('dataset-filter').value); if (first && $('dataset-filter').value !== 'all' && state.sample.dataset !== $('dataset-filter').value) selectSample(first.id);});
  document.querySelectorAll('[data-mode]').forEach(button => button.addEventListener('click', () => {state.mode=button.dataset.mode;state.selected=null;syncMode();}));
  $('compare-slider').addEventListener('input', event => {state.split=Number(event.target.value);$('compare-divider').style.left=`${state.split}%`;draw();});
  $('mask-toggle').addEventListener('change', event => {state.mask=event.target.checked;draw();});
  $('zoom-toggle').addEventListener('click', () => {state.fit=!state.fit;$('zoom-toggle').setAttribute('aria-pressed',String(state.fit));draw();});
  $('level-select').addEventListener('change', event => {stopPlayback();state.level=Number(event.target.value);state.selected=null;syncMode();});
  $('play-levels').addEventListener('click', () => {
    if (state.timer) {stopPlayback();return;}
    const levels=Object.keys(state.sample.countsByLevel).map(Number);if(levels.length<2)return;
    state.level=levels[0];$('level-select').value=state.level;syncMode();
    $('play-levels').innerHTML='<i data-lucide="pause"></i>';$('play-levels').setAttribute('aria-label','Pause recorded levels');icons();
    state.timer=setInterval(() => {const index=levels.indexOf(state.level)+1;if(index>=levels.length){stopPlayback();return;}state.level=levels[index];$('level-select').value=state.level;syncMode();},1400);
  });
  canvas.addEventListener('pointermove', event => {
    if(state.mode!=='decisions'||!state.sample.traceAvailable||!state.transform)return;
    const rect=canvas.getBoundingClientRect(),t=state.transform,s=state.sample;
    const px=((event.clientX-rect.left-t.x)/t.scale+t.x0)*s.nativeShape[1]/s.width;
    const py=((event.clientY-rect.top-t.y)/t.scale+t.y0)*s.nativeShape[0]/s.height;
    const n=s.trace.find(n=>n.depth===state.level&&py>=n.owner_bounds[0]&&py<n.owner_bounds[1]&&px>=n.owner_bounds[2]&&px<n.owner_bounds[3]);
    state.selected=n?.grain_key||null;draw();const tooltip=$('grain-tooltip');tooltip.hidden=!n;
    if(n){tooltip.innerHTML=`${safe(n.grain_key)} · ${n.action}<br>Level ${n.depth} · ${n.parent_key?'Child':'Root'}<br>Support [${n.owner_bounds.join(', ')}]${n.parent_key?`<br>Parent ${safe(n.parent_key)}`:''}`;tooltip.style.left=`${Math.min(Math.max(8,event.clientX-rect.left+12),rect.width-225)}px`;tooltip.style.top=`${Math.min(event.clientY-rect.top+12,rect.height-100)}px`;}
  });
  canvas.addEventListener('pointerleave',()=>{state.selected=null;$('grain-tooltip').hidden=true;draw();});
  function download(blob,name){const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);}
  $('download-image').addEventListener('click',()=>{if(!state.images['image.jpg'])return;try{canvas.toBlob(blob=>{if(blob)download(blob,`GrC-SAM2_${state.sample.id}_${state.mode}.png`);},'image/png');}catch(error){toast('PNG export needs local HTTP access. Evidence JSON can still be downloaded.');}});
  $('download-data').addEventListener('click',()=>download(new Blob([JSON.stringify(state.sample,null,2)],{type:'application/json'}),`${state.sample.id}_evidence.json`));
  function route(){const name=location.hash.replace('#','')||'explore';const target=['explore','method','results'].includes(name)?name:'explore';document.querySelectorAll('.view').forEach(v=>v.classList.toggle('active',v.id===target));document.querySelectorAll('.primary-nav a').forEach(a=>a.classList.toggle('active',a.hash===`#${target}`));if(target!=='explore')stopPlayback();requestAnimationFrame(draw);}
  window.addEventListener('hashchange',route);new ResizeObserver(draw).observe($('image-stage'));

  const benchmarks={
    coco:{title:'COCO2017 · Dev512',n:'512 instances · shared SAM 2.1 initial masks',insight:'Selective edits, fewer degraded masks.',caveat:'GrC-SAM2 has higher mean overlap than the closest global re-decoder while reducing degradation from 44.5% to 24.8%. It is not a guarantee for every instance.',op:'Main comparison: lambda = 2e-5; removal offset = -2.197. These are Table I results, not the selected qualitative-run averages.',rows:[['Initial SAM 2.1',.8072,.7138,null,'Initial mask'],['SAMRefiner++',.8016,.7142,48.4,'Prompt-free'],['HQ-SAM2-init_box',.8116,.7189,44.5,'Prompt-free'],['GrC-SAM2',.8135,.7191,24.8,'COCO trained']]},
    voc:{title:'PASCAL VOC 2012 · val512',n:'512 instances · image-disjoint evaluation',insight:'Adaptation matters. Safety is not peak overlap.',caveat:'Adapted GrC-SAM2 improves the initial mask and has lower degradation. SAMRefiner++ retains higher absolute overlap and boundary accuracy. Zero-shot GrC-SAM2 degrades mean quality.',op:'GrC-SAM2 FT: lambda = 5e-5; removal offset = 0.0. The zero-shot row uses lambda = 2e-5 and offset = -2.197.',rows:[['Initial SAM 2.1',.7799,.6226,null,'Initial mask'],['SAMRefiner++',.8067,.6737,30.9,'Prompt-free'],['GrC-SAM2 zero-shot',.7777,.6019,61.9,'COCO checkpoint'],['GrC-SAM2 FT',.7993,.6458,24.8,'VOC adapted']]},
    big:{title:'BIG · high-resolution test',n:'100 objects · 2K-6K native resolution',insight:'Finer inspection pays off at high resolution.',caveat:'Adapted GrC-SAM2 improves mean overlap. SAMRefiner has stronger boundary gains and lower degradation. Deferral improves overlap over matched two-way control, not necessarily boundaries.',op:'BIG FT: lambda = 1e-5; removal offset = -2.197. 41 adaptation objects, 9 calibration objects, 100 held-out test objects. Boundary IoUs below are reconstructed from the reported rounded baseline plus rounded deltas.',rows:[['Initial SAM 2.1',.7522,.6293,null,'Initial mask'],['SAMRefiner',.7685,.6750,22.0,'Prompt-free'],['GrC-SAM2 zero-shot',.7761,.6306,43.0,'COCO checkpoint'],['GrC-SAM2 FT',.7817,.6482,29.0,'BIG adapted']]}
  };
  function showBenchmark(key){
    const b=benchmarks[key];document.querySelectorAll('[data-result]').forEach(button=>button.setAttribute('aria-selected',String(button.dataset.result===key)));
    $('benchmark-title').textContent=b.title;$('benchmark-n').textContent=b.n;$('benchmark-insight').textContent=b.insight;$('benchmark-caveat').textContent=b.caveat;$('benchmark-operating-point').textContent=b.op;
    $('benchmark-bars').innerHTML=b.rows.map(row=>`<div class="benchmark-bar ${row[0].startsWith('GrC-SAM2')&&!row[0].includes('zero-shot')?'ours':''}"><span>${safe(row[0])}</span><div><b style="width:${row[1]*100}%"></b></div><strong>${row[1].toFixed(4)}</strong></div>`).join('');
    $('results-table').innerHTML=b.rows.map(row=>`<tr class="${row[0].startsWith('GrC-SAM2')&&!row[0].includes('zero-shot')?'ours':''}"><td>${safe(row[0])}</td><td>${row[1].toFixed(4)}</td><td>${row[2].toFixed(4)}</td><td>${row[3]==null?'—':row[3].toFixed(1)+'%'}</td><td>${row[4]}</td></tr>`).join('');
  }
  document.querySelectorAll('[data-result]').forEach(button=>button.addEventListener('click',()=>showBenchmark(button.dataset.result)));
  document.querySelector('.method-figure img').src='assets/architecture.svg';
  icons();route();showBenchmark('coco');selectSample(DATA.samples[0].id);
})();
