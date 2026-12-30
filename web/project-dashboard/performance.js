// training/results/benchmark_preliminary_colab.md, model order below.
const detectors=['YOLO11n','YOLO26n','YOLO26s']
const scores=[[.583,.401,.667,.546],[.604,.425,.713,.539],[.669,.483,.756,.608]]
const categories=['Ball','Can','Box','Bottle','Pen / pencil','Door handle']
const byClass=[
  [[.637,.672,.434,.602,.570,.582],[.667,.728,.423,.581,.598,.628],[.755,.745,.509,.610,.697,.698]],
  [[.612,.546,.420,.620,.507,.574],[.612,.639,.330,.590,.514,.548],[.678,.693,.403,.614,.618,.642]]
]
const measures=['mAP50','mAP50–95','Precision','Recall']
const percent=v=>(v*100).toFixed(1)+'%'
let report=0,metric=0,epoch=28,rate=false
const sourceBase='https://github.com/N-Pulse/ARM-SOFT-Grasping/blob/fc1b8b4/'
function performancePage(){
  return '<div class="labnav" id="reports"></div><section id="bench"></section>'
}
function switches(names,selected,action){
  return names.map((name,i)=>`<button aria-pressed="${i===selected}" onclick="${action}(${i})">${name}</button>`).join('')
}
function benchmark(n=report){
  report=n
  $('#reports').innerHTML=switches(['Model comparison','By class','D405 training','Inference speed'],n,'benchmark')
  const heading=['Open Images · 6 classes','Open Images · 6 classes','YOLO26s v2 · Open Images + D405','UNO Q · CPU'][n]
  const note=n<2?'Preliminary Colab validation · 446 images · 30 epochs · one run each. Detection quality uses mAP, not classification accuracy.':n===2?'Validation split v2 · 50 epochs · separate dataset from the model comparison.':'Different test conditions. Nano timings are team estimates. No comparable YOLO11n or GPU timings recorded.'
  const link=n<2?'training/results/benchmark_preliminary_colab.md':n===2?'models/catalog/yolo26s-mix-openimages-d405-v2.0.0/README.md':'docs/guides/uno-q-deployment.md'
  $('#bench').innerHTML=`<div class="row"><h2>${heading}</h2><div class="legend">${n<2?detectors.map((m,i)=>'<span class="c'+i+'">'+m+'</span>').join(''):''}</div></div><div id="plot"></div><p class="foot">${note} <a href="${sourceBase+link}" target="_blank">${n===3?'Small benchmark':n===2?'Model card':'Source'} ↗</a></p>`
  if(n<2)compare()
  if(n===2)curve()
  if(n===3)speed()
}
function compare(k=0){
  const names=report?categories:measures
  const data=report?byClass[k]:scores
  $('#plot').innerHTML=(report?`<div class="labnav">${switches(['AP50','Recall'],k,'compare')}</div>`:'')+
  names.map((name,j)=>`<div class="cluster"><b>${name}</b><div>${data.map((values,i)=>`<div class="strip c${i}" title="${detectors[i]} · ${name} · ${percent(values[j])}"><i style="width:${100*values[j]}%"></i>${percent(values[j])}</div>`).join('')}</div></div>`).join('')+
  '<p>'+ (report?'Box is the weakest class across all three detectors.':'YOLO26s leads all four metrics. Its mAP50 is 6.5 percentage points above YOLO26n.')+'</p>'
}
function curve(m=metric){
  metric=m
  const points=validation.map((row,i)=>(20+i*14)+','+(222-row[m]*210)).join(' ')
  $('#plot').innerHTML=`<div class="labnav">${measures.map((s,i)=>`<button aria-pressed="${m===i}" onclick="curve(${i})">${s}</button>`).join('')}</div>
  <svg id="trend" viewBox="-24 0 760 252" aria-label="Validation score by epoch">
  ${[0,25,50,75,100].map(p=>`<path d="M20 ${222-p*2.1}h686" stroke="#dce4ed"/><text x="-22" y="${226-p*2.1}">${p}%</text>`).join('')}
  ${[1,10,20,30,40,50].map(e=>`<text x="${14+(e-1)*14}" y="244">${e}</text>`).join('')}
  <polyline points="${points}" fill="none" stroke="#078571" stroke-width="3"/><g id="marker"></g></svg>
  <div class="labcontrols"><b id="ep"></b><input aria-label="Epoch" type="range" min="1" max="50" value="${epoch}" oninput="inspectEpoch(+this.value)"><button onclick="inspectEpoch(28)">Model · 28</button><button onclick="inspectEpoch(peak())">Peak · ${peak()}</button></div><div id="values"></div><p class="foot">Source · b3_yolo26s_mix_v3_lr2e4/results.csv · The model card selects epoch 28. Values below the chart come from one epoch at a time.</p>`
  $('#trend').onclick=e=>inspectEpoch(Math.max(1,Math.min(50,1+Math.round(((e.clientX-e.currentTarget.getBoundingClientRect().left)/e.currentTarget.clientWidth*760-44)/14))))
  inspectEpoch(epoch)
}
function peak(){
  return validation.reduce((best,row,i)=>row[metric]>validation[best][metric]?i:best,0)+1
}
function inspectEpoch(e){
  epoch=e
  const x=20+(e-1)*14,row=validation[e-1]
  $('#marker').innerHTML=`<path d="M${x} 12v210" stroke="#516d88" stroke-dasharray="4 4"/><circle cx="${x}" cy="${222-row[metric]*210}" r="6" fill="#102437"/>`
  $('#ep').textContent='Epoch '+e
  $('#plot input').value=e
  $('#values').innerHTML=measures.map((s,i)=>`<div>${s}<b>${percent(row[i])}</b></div>`).join('')
}
function speed(){
  const runs=[['YOLO26n','Preliminary',110,230],['YOLO26s v2','Saved image',660,722],['YOLO26s v2','Live sample',768,768]]
  $('#plot').innerHTML=`<div class="labnav"><button aria-pressed="${!rate}" onclick="rate=false;speed()">Latency · ms</button><button aria-pressed="${rate}" onclick="rate=true;speed()">Theoretical FPS</button></div>`+
  runs.map(([model,test,a,b])=>{
    const [lo,hi,scale]=rate?[1000/b,1000/a,10]:[a,b,800]
    const fmt=v=>v.toFixed(rate?2:0)
    return `<div class="run"><div class="row"><div><b>${model}</b> · ${test}</div><b>${fmt(lo)}${hi===lo?'':'–'+fmt(hi)} ${rate?'FPS':'ms'}</b></div><div class="bar"><div style="width:${hi/scale*100}%;background:linear-gradient(90deg,#098573 ${lo/hi*100}%,#79d8c1 0)"></div></div></div>`
  }).join('')+`<p>${rate?'1000 ÷ inference time in ms. Excludes capture and postprocessing.':'Lower is faster. The lighter segment shows the recorded range.'}</p>`
}

