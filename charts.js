// Layout coordinates use the same units as the SVG connector layer.
const nodes = [
  ['D405 camera', 18, 154, 6],
  ['YOLO26', 208, 25, 6],
  ['Tracking', 397, 25, 1],
  ['3D localisation', 586, 25, 7],
  ['Hand pose', 397, 284, 8],
  ['Firmware', 775, 284, 9],
  ['Align depth', 208, 154, 7, 'Calibration pending', 'Pair RGB and depth by timestamp, check the depth scale and map samples into the colour image.'],
  ['Target distance', 775, 154, 5, 'Proposed', 'Combine hand keypoints and object surface points in one coordinate frame. Flag stale or missing observations.']
]
const edges = [
  [0,1,'M97 154V67H208','RGB',138,56],
  [0,6,'M176 196H208'],
  [1,2,'M366 67H397'],
  [2,3,'M555 67H586'],
  [6,3,'M366 196H665V109','Aligned depth',534,184],
  [0,4,'M97 238V326H397','RGB-D',236,313],
  [3,7,'M744 67H854V154','XYZ',809,55],
  [4,7,'M555 326H707V196H775','Keypoints',630,313],
  [7,5,'M854 238V284']
]
function architecture(){
  return `<section class="chart"><div class="row"><h2>RGB-D pipeline</h2>${badge('Proposed architecture','blue')}</div>
  <div class="scroll"><div class="diagram">
  <svg aria-hidden="true" viewBox="0 0 950 400">
  <defs>${['#95a8be','#13b493'].map((color,i)=>`<marker id="arrow${i}" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path fill="${color}" d="M0 0L6 3L0 6Z"/></marker>`).join('')}</defs>
  ${edges.map(([a,b,d,t,x,y])=>`<g><path d="${d}" fill="none" stroke-width="2"/>${t?`<text x="${x}" y="${y}" text-anchor="middle">${t}</text>`:''}</g>`).join('')}</svg>
  ${nodes.map(([name,x,y,ico,status],i)=>`<button style="left:${x/9.5}%;top:${y/4}%" onclick="selectNode(${i})">${icon(ico)}${name}<em>${status||stages[i][2]}</em></button>`).join('')}
  </div></div><div id="info" aria-live="polite"></div></section>`
}
function selectNode(i){
  document.querySelectorAll('.diagram g').forEach((g,j)=>{
    const active=edges[j].slice(0,2).includes(i)
    g.firstChild.setAttribute('marker-end', 'url(#arrow'+Number(active)+')')
    g.classList.toggle('lit',active)
  })
  document.querySelectorAll('.diagram button').forEach((b,j)=>{
    b.setAttribute('aria-pressed',i===j)
    b.classList.toggle('near',edges.some(([a,c])=>a===i&&c===j||a===j&&c===i))
  })
  $('#info').innerHTML='<b>'+nodes[i][0]+'</b><p>'+(nodes[i][5]||stages[i][1])+'</p>'
}
const tasks=[
  ['GPU benchmark',1,4,0,'Compare ONNX CPU, NCNN CPU and Vulkan on the same clips. Report p95 latency and recall.'],
  ['Point clouds on UNO Q',1,5,0,'Validate RGB-D alignment, then measure 3D centre error and time per object.'],
  ['Hand pose validation',2,8,1,'Collect palm and back views with Mechanics. Report recognition by viewpoint.'],
  ['Mount and power',3,7,1,'Repeat the wear trial with Electronics. Record stability, cable strain and battery runtime.'],
  ['Object tracking',5,9,0,'Compare ID switches and recovery time with two similar targets and brief occlusion.'],
  ['Hand–object distance',9,11,2,'Combine hand and object positions in one frame. Compare surface distance with measured values.'],
  ['Firmware integration',9,13,2,'Agree on units, timestamps and expiry. Test missing depth and stale packets.'],
  ['Integrated demo',13,14,2,'Show continuous target selection while reaching. Report capture-to-receipt latency.']
]
function gantt(){
  return `<section class="chart"><div class="row"><h2>Delivery timeline</h2>${badge('Draft schedule','gold')}</div>
  <div class="legend">${['Embedded vision','Wearable & pose','Integration'].map((s,i)=>`<span class="c${i}">${s}</span>`).join('')}</div>
  <div class="scroll"><div class="timeline">
  <div class="lane"><b>Workstream</b>${Array.from({length:14},(_,i)=>'<span>W'+(i+1)+'</span>').join('')}</div>
  ${tasks.map(([name,start,end,c],i)=>`<div class="lane"><b>${name}</b><button aria-label="${name}, weeks ${start} to ${end}" class="c${c}" style="grid-column:${start+1}/${end+2}" onclick="selectTask(${i})">W${start}–${end}</button></div>`).join('')}
  </div></div><div id="info" aria-live="polite"></div></section>`
}
function selectTask(i){
  document.querySelectorAll('.lane button').forEach((b,j)=>b.setAttribute('aria-pressed',i===j))
  const [name,a,b,,goal]=tasks[i]
  $('#info').innerHTML=`<b>Weeks ${a}–${b} · ${name}</b><p>${goal}</p>`
}

const milestones = [
  ['October', 'First detector', '0.52', 'mAP50 · Open Images test',
    ['Trained a four-class YOLO26n detector for balls, cans, boxes and bottles.', 'Added box-based detection to Dataset Studio.'],
    ['Check transfer to real D405 images.', 'Expand coverage beyond the first four classes.']],
  ['Early Nov', 'Unified pipeline', 'RGB-D', 'Live detection on PC',
    ['Merged the CV features into main and hosted the dataset on Hugging Face.', 'Displayed object class and depth at the centre of each detection.'],
    ['Measure failures across angles and backgrounds.', 'Estimate the geometric centre in 3D from more than a single depth region.']],
  ['Late Nov', 'On-board inference', '768 ms', 'YOLO26s · live CPU sample',
    ['Ran live detection on the UNO Q CPU.', 'Captured simultaneous colour and depth streams from the D405.'],
    ['Verify GPU execution and compare accuracy and latency on identical inputs.', 'Validate RGB and depth alignment on the board.']],
  ['Early Dec', '3D localisation', '75 ms', 'Reported PC pipeline time',
    ['Combined detection and point clouds on the PC.', 'Tested sparse depth processing to reduce computation.'],
    ['Port point clouds to the UNO Q.', 'Measure centre error and jitter on objects with uneven depth coverage.']],
  ['Mid Dec', 'Hand & mount', '≈70%', 'Initial palm-side recognition',
    ['Recorded the assembled prosthesis and tested hand pose on real images.', 'Completed an initial chest-mount wear trial.'],
    ['Repeat back-of-hand tests after covering exposed wiring and the control board.', 'Document camera stability, cable strain and comfort during reaching.']]
]
let milestone = 0
function semesterReview() {
  return `<section class="chart history">
    <div class="row"><h2>Development timeline</h2>${badge('Autumn 2026','blue')}</div>
    <div class="rail">${milestones.map(([date,title],i)=>`<button onclick="chooseMilestone(${i})" aria-pressed="${i===milestone}"><span>${date}</span><strong>0${i+1}</strong>${title}</button>`).join('')}</div>
    <div id="milestone" aria-live="polite">${milestoneDetails()}</div>
    <div class="row"><span>Approximate dates · Open items at each stage</span><button class="link" onclick="go(3)">Semester 2 plan →</button></div>
  </section>`
}
function milestoneDetails(){
  const [,title,value,context,done,open]=milestones[milestone]
  const column=(heading,items)=>`<div><h3>${heading}</h3><ul>${items.map(t=>'<li>'+t+'</li>').join('')}</ul></div>`
  return `<div class="snapshot"><div><small>Milestone 0${milestone+1} / 05</small><h2>${title}</h2></div><div><strong>${value}</strong><div>${context}</div></div></div>
  <div class="outcomes">${column('Completed',done)}${column('Still open',open)}</div>`
}
function chooseMilestone(i){
  milestone=i
  document.querySelectorAll('.rail button').forEach((b,j)=>b.setAttribute('aria-pressed',i===j))
  $('#milestone').innerHTML=milestoneDetails()
}
