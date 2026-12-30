let angle=0
function rotateScene(){angle+=2*Math.PI/3;draw()}
function draw(){
const canvas=$('canvas');if(!canvas)return
const ctx=canvas.getContext('2d'),w=canvas.clientWidth,h=canvas.clientHeight,d=devicePixelRatio
canvas.width=w*d;canvas.height=h*d;ctx.scale(d,d)
let x=h>350?w*.5:w*.68,y=h>350?h-85:192,s=Math.min((h>350?w:w*.62)/590,h>350?.74:1)
ctx.translate(x,y);ctx.scale(s,s)
let seed=44;const rand=()=>((seed=seed*16807%2147483647)/2147483647)
const line=(a,b,c,l,color)=>{ctx.strokeStyle=color;ctx.beginPath();ctx.moveTo(a,b);ctx.lineTo(c,l);ctx.stroke()}
for(let j=-12;j<15;j++){line(-330,j*15+52,390,j*15-64,'#639dae24');line(j*32-175,-155,j*32+175,155,'#639dae24')}
for(let i=0;i<2300;i++){ctx.fillStyle='#86e8fa44';ctx.fillRect(rand()*590-295,rand()*119-45,1,1)}
const items=[['Bottle',45,175,'#57f7ca'],['Can',48,117,'#6fc6ff'],['Ball',59,115,'#ffbb69']]
items.forEach(([name,r,H,color],i)=>{
let a=angle+i*2*Math.PI/3-.96,X=225*Math.sin(a),Y=(i===0?23:48)*Math.cos(a)+(i===0?32:8)
ctx.save();ctx.translate(X,Y);ctx.fillStyle=color+'15';ctx.beginPath();ctx.ellipse(0,0,r*1.4,16,0,0,7);ctx.fill()
for(let j=0;j<5200;j++){
let t=rand(),q=rand()*6.283,R=r
if(!i)R*=t<.62?1:t<.79?1-(t-.62)*3.8:t>.94?.44:.35
if(i===2)R*=Math.sqrt(1-(2*t-1)**2)
if(i===1&&rand()<.12){t=1;R*=Math.sqrt(rand())}
ctx.globalAlpha=.53+.35*Math.cos(q);ctx.fillStyle=color;ctx.fillRect(Math.sin(q)*R,-t*H+Math.cos(q)*R*.23,1.55,1.55)}
ctx.globalAlpha=1
let b=r+12
for(let k of [-1,1])for(let z of [-10,10]){line(k*b+z,-H-11+z*.45,k*b+z,11+z*.45,color+'60');line(-b+z,k*(H/2+11)-H/2+z*.45,b+z,k*(H/2+11)-H/2+z*.45,color+'70');line(z/10*b-10,k*(H/2+11)-H/2-4.5,z/10*b+10,k*(H/2+11)-H/2+4.5,color+'90')}
ctx.fillStyle=color;ctx.font='bold 13px monospace';ctx.fillText('0'+(i+1)+'  '+name,-b,-H-25);ctx.restore()})}
onresize=draw;render()
