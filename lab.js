let topic=0, loopId, progress=0, playing=false
const ideas=[
  ['GPU inference','ONNX Runtime · CPU','NCNN · Vulkan GPU','Latency & recall'],
  ['Point clouds','Full scene reference','Local depth samples','3D error & processing time'],
  ['Tracking','Frame-by-frame boxes','Persistent target ID','ID switches & recovery']
]
function lab(){
  return `<div class="labnav">${ideas.map(([name],i)=>`<button onclick="showTopic(${i})">0${i+1} · ${name}</button>`).join('')}</div>
  <div id="compare"></div>`
}
function showTopic(i){
  cancelAnimationFrame(loopId)
  topic=i
  progress=0
  playing=!matchMedia('(prefers-reduced-motion: reduce)').matches
  document.querySelectorAll('.labnav button').forEach((b,j)=>b.setAttribute('aria-pressed',i===j))
  const [,left,right,metric]=ideas[i]
  const [,test,...refs]=research[i]
  $('#compare').innerHTML=`<div class="pair">${[left,right].map((name,j)=>`<figure><figcaption><small>${j?'Proposed':i===1?'Reference':'Current'}</small>${name}</figcaption><canvas width="860" height="510" aria-label="${name}"></canvas></figure>`).join('')}</div>
  <div class="labcontrols"><button id="play"></button><input aria-label="Animation position" type="range" min="0" max="1000" value="0"><button id="reset">Replay</button></div>
  <details class="labmore"><summary>Test plan · ${metric}</summary><p>${test}</p>${refs.map(([label,url])=>`<a href="${url}" target="_blank" rel="noopener">${label} ↗</a>`).join('')}</details>`
  const slider=$('.labcontrols input'), play=$('#play')
  const panels=[...document.querySelectorAll('.pair canvas')].map(el=>el.getContext('2d'))
  let last
  function paint(){
    panels.forEach((ctx,j)=>paintScene(ctx,j,progress))
    slider.value=Math.round(progress*1000)
    play.textContent=playing?'Pause':'Play'
  }
  function tick(now){
    if(last!=null)progress=(progress+Math.min(now-last,80)/7000)%1
    last=now
    paint()
    loopId=requestAnimationFrame(tick)
  }
  function run(state){
    cancelAnimationFrame(loopId)
    playing=state
    last=null
    paint()
    if(playing)loopId=requestAnimationFrame(tick)
  }
  play.onclick=()=>run(!playing)
  slider.oninput=()=>{progress=slider.value/1000;run(false)}
  $('#reset').onclick=()=>{progress=0;run(true)}
  run(playing)
}
function paintScene(c,proposed,t){
  c.setTransform(2,0,0,2,0,0)
  c.clearRect(0,0,430,255)
  const accent=proposed?'#5fe7c5':'#ffbc78',muted='#a5bbce'
  function rect(x,y,w,h,color){c.fillStyle=color;c.fillRect(x,y,w,h)}
  function box(x,y,w,h,color){c.strokeStyle=color;c.lineWidth=1.4;c.strokeRect(x,y,w,h)}
  function label(text,x,y,color=muted,size=13){
    c.font='600 '+size+'px Arial';c.textAlign='center';c.fillStyle=color;c.fillText(text,x,y)
  }
  for(let x=15;x<430;x+=16)for(let y=16;y<220;y+=16)rect(x,y,1,1,'#325064')
  if(topic===0){
    const columns=proposed?8:2, rows=proposed?4:2
    for(let x of [95,285]){
      rect(x,111,50,2,'#506577')
      rect(x+42*(t*4%1),109,8,6,accent)
    }
    for(let k=0;k<8;k++)for(let y of [55,159])rect(152+k*16,y,5,10,'#647d90')
    box(145,65,140,94,accent)
    const w=124/columns,h=78/rows
    for(let k=0;k<columns*rows;k++){
      c.globalAlpha=.28+.7*(.5+.5*Math.sin(18*t-k*.78))
      rect(155+k%columns*w,75+Math.floor(k/columns)*h,w-4,h-4,accent)
    }
    c.globalAlpha=1
    box(24,86,71,52,muted);box(335,86,71,52,muted)
    label('RGB',60,117);label('Boxes',370,117)
    label(proposed?'Adreno 702':'ARM CPU',215,193,accent,16)
    label(proposed?'Verify GPU execution':'CPU-only provider',215,234)
  }else if(topic===1){
    const scan=30+370*t
    for(let x=30;x<=400;x+=5)for(let y=24;y<=200;y+=5){
      const dx=x-214
      const bottle=y>38&&y<183&&Math.abs(dx)<Math.min(42,15+Math.max(0,y-61)*.84)
      const roi=Math.abs(dx)<54&&y>=30&&y<=190
      const keep=!proposed||(roi&&x%10===0&&y%10===0)
      const height=bottle?Math.sqrt(Math.max(0,1-(dx/44)**2))*8:0
      const color=keep?(x<scan?accent:'#6093ab'):'#2b4051'
      const d=bottle?3.7:1.5
      rect(x+Math.sin(y*27)*.8,y+height+Math.sin(x)*1.2,d,d,bottle&&keep?'#a3f6ed':color)
    }
    box(161,29,108,165,accent)
    rect(scan,22,1.5,184,'#e2ffff')
    label(proposed?'Sample inside the detection box':'Process foreground and background',215,233,accent)
  }else{
    const shift=134*Math.sin(t*Math.PI)**2
    for(let j=0;j<2;j++){
      const x=j?323-shift:107+shift, y=j?90:122
      const hidden=shift>57
      const active=!hidden
      const color=proposed&&j?'#8eaec8':accent
      rect(x-12,y-42,24,17,'#90bacc')
      rect(x-23,y-25,46,62,'#6395a8')
      rect(x-23,y-9,46,25,'#cde1eb')
      if(active){
        box(x-33,y-51,66,97,color)
        label(proposed?(j?'ID 02':'ID 01'):'Bottle',x,y-59,color)
      }
    }
    rect(141,16,148,183,'#263e53')
    label('Occlusion',215,107)
    label(shift>57?'Hidden · no valid target':proposed?'Follow ID 01 across frames':'Two detections · no identity',215,232,accent)
  }
}
