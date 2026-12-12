import {CanvasTexture, DoubleSide, Group, Mesh, PlaneGeometry, ShaderMaterial, Vector4} from 'three'
import first from '../data/opening.json'
import type {Frame} from './scene'

// Type is printed once onto an atlas. Each transaction is a separate strip
// on a curved sheet so it can slide clear of the page and change places.
const smooth=(a:number,b:number,v:number)=>{
  const n=Math.max(0,Math.min(1,(v-a)/(b-a)))
  return n*n*(3-2*n)
}
const ink='#1b1a15',muted='#5e5c54',vermilion='#c02f09',bone='#fffef8'
const W=1024,H=940,A=2048
const slots=[0,1,2,3,4]
const rowTop=261,lineHeight=110

function printAtlas(){
  const canvas=document.createElement('canvas')
  canvas.width=A;canvas.height=A
  const c=canvas.getContext('2d',{alpha:false})!
  const texture=new CanvasTexture(canvas)
  texture.flipY=false
  texture.anisotropy=4
  let alive=true
  const print=(text:string,x:number,y:number,size:number,weight=490,color=ink,right=false,mono=false)=>{
    c.textAlign=right?'right':'left'
    c.textBaseline='alphabetic'
    c.fillStyle=color
    c.font=mono?`400 ${size}px Mono, monospace`:`${weight} ${size}px Archivo, Arial, sans-serif`
    c.fillText(text,x,y)
  }
  const line=(x:number,y:number,w:number,h:number,color:string)=>{c.fillStyle=color;c.fillRect(x,y,w,h)}
  const sun=()=>{
    c.save()
    c.translate(109,117)
    c.rotate(-.38)
    c.fillStyle=vermilion
    for(let n=-4;n<=4;n++){
      const w=Math.sqrt(1-Math.pow(n/4.55,2))*44
      c.fillRect(-w,n*9-3.4,w*2,6.8)
    }
    c.restore()
  }
  function grade(full:boolean){
    c.save()
    c.translate(full?W:0,1024)
    sun()
    print('Practice',182,141,67,640)
    print(full?'04 / 10':'01 / 10',951,131,35,400,muted,true,true)
    line(72,198,880,3,ink)
    print('THE WARNING',72,278,29,400,muted,false,true)
    print('Two sheets were skipped.',72,354,55,535)
    print('WHAT THE AI DID',72,458,29,400,muted,false,true)
    print(full?'Reopened both sheets.':'Cited two earlier saves.',72,537,55,535)
    print(full?'Showed the current numbers.':'Never looked again.',72,609,55,535)
    line(72,700,880,2,'#a7a498')
    print('Score',72,835,55,520)
    c.save()
    c.translate(765,790)
    c.rotate(-.063)
    c.strokeStyle=full?'#206243':vermilion
    c.lineWidth=5
    c.strokeRect(-164,-63,328,137)
    print(full?'1.0 / 1':'0.2 / 1',-135,32,70,400,c.strokeStyle,false,true)
    c.restore()
    c.restore()
  }
  function draw(){
    if(!alive)return
    line(0,0,A,A,bone)
    sun()
    print('Balances',180,141,66,645)
    print('SHEET 6 / 6',951,130,32,400,muted,true,true)
    line(72,185,880,3,ink)
    print('Row',74,236,35,480,muted)
    print('Balance',602,236,35,480,muted,true)
    print('Currency',948,236,35,480,muted,true)
    line(72,259,880,2,'#989589')
    print('webhooks.csv',72,882,30,400,muted,false,true)
    line(756,871,193,2,'#8e8d87')
    for(const i of [...slots,5]){
      const [id,amount,currency]=first[i===5?1:i]
      c.save()
      c.translate(W,12+i*142)
      if(+amount<0 || i===5)line(70,1,884,108,+amount<0?'#fce7dd':'#f9e3cd')
      line(72,109,880,1.7,'#b8b5a7')
      const tone=+amount<0||i===5?vermilion:ink
      print(String(id),92,75,49,480,tone)
      print(String(amount).replace('-','−'),602,76,56,580,tone,true)
      print(String(currency),928,74,48,480,tone,true)
      c.restore()
    }
    grade(false);grade(true)
    texture.needsUpdate=true
  }
  draw()
  if(document.fonts)void Promise.all([document.fonts.load('580 45px Archivo'),document.fonts.load('400 30px Mono')]).then(draw).catch(()=>{})
  return {texture,stop(){alive=false;texture.dispose()}}
}

const vertex=`
uniform float bend, roll;
varying vec2 paperUV;
varying float light;
void main(){
  vec3 p=position;
  float s=p.x+.22*p.y;
  float wave=sin(p.y*4.+roll);
  float crease=pow(1.-smoothstep(.0,.54,p.x+.5),2.);
  p.z+=bend*(.24-.87*p.x*p.x-.12*p.y*p.y+.092*wave-.22*crease);
  light=.987+.032*p.y-.012*s+.018*wave-.32*abs(bend)*crease;
  paperUV=vec2(uv.x,1.-uv.y);
  gl_Position=projectionMatrix*modelViewMatrix*vec4(p,1.);
}`

const fragment=`
uniform sampler2D printMap;
uniform vec4 crop;
uniform float backing;
varying vec2 paperUV;
varying float light;
void main(){
  vec3 col=texture2D(printMap,crop.xy+paperUV*crop.zw).rgb;
  if(backing>.0){
    vec2 inset=min(paperUV,1.-paperUV);
    float edge=1.-smoothstep(.0,.082,min(inset.x,inset.y));
    col=vec3(.92,.91,.875)*(.94-.17*backing+.136*edge);
  }
  gl_FragColor=vec4(col*light,1.);
}`

export function makePaper(){
  const group=new Group()
  const {texture,stop}=printAtlas()
  const bend={value:.03},roll={value:0}
  const surfaces:Mesh<PlaneGeometry,ShaderMaterial>[]=[]
  function page(x=0,y=0,h=H,shade=0){
    const geometry=new PlaneGeometry(1,h/W,28,h===H?18:2)
    const mesh=new Mesh(geometry,new ShaderMaterial({vertexShader:vertex,fragmentShader:fragment,side:DoubleSide,
      uniforms:{bend,roll,printMap:{value:texture},backing:{value:shade},
        crop:{value:new Vector4((x+.5)/A,(y+.5)/A,(W-1)/A,(h-1)/A)}}}))
    group.add(mesh);surfaces.push(mesh)
    return mesh
  }
  const stack=[page(0,0,H,.85),page(0,0,H,.57),page(0,0,H,.28)]
  const front=page()
  const rows=slots.map(i=>page(W,12+142*i,lineHeight))
  const grade=[page(0,1024),page(W,1024)]
  // With the paper in front, the 34 plates continue to open above and below it.
  function display(f:Frame,scale:number,cam:number,aspect:number){
    const s=f.chapter??0
    const out=smooth(.12,.83,s)*(1-smooth(1.45,1.91,s))
    const show=smooth(2.08,2.68,s)*(1-smooth(4.14,4.94,s))
    const k=Math.max(out,show)
    group.visible=k>.009
    if(!group.visible)return 0
    const t=f.paused?0:f.time
    const first=out>show
    const turn=first?0:smooth(3.18,3.89,s)
    const pitch=Math.sin(turn*Math.PI)
    const clean=first?Math.max(f.cleaned,smooth(1.035,1.375,s)):1
    const moved=first?0:smooth(2.57,2.976,s)*f.edit
    const checkTurn=Math.sin(f.checked*Math.PI)
    const z=.06+1.67*smooth(.025,.68,k)
    const target=f.narrow?Math.min(.812*aspect,.818*f.space):Math.min(.358*aspect,.518)
    const sc=target/scale*(cam-z)/cam
    group.scale.setScalar(sc*(.07+.93*k)*(1-.12*pitch))
    group.position.set(.13*(1-k),.014*Math.sin(t*.65),z)
    group.rotation.set(-.127+.039*Math.cos(t*.31)-1.25*(1-k)-.16*pitch-.045*f.pointerY,
      -.146+.056*f.pointerX+.42*(1-k)+.41*pitch-.08*checkTurn,
      (first ? .074 : -.065)+.141*turn+.009*Math.cos(t*.79)-.29*(1-k)+.14*pitch,'ZXY')
    bend.value=.053+.2*(1-k)+.015*Math.sin(t*.96)+.09*pitch
    roll.value=1.2+s*1.41+t*.5
    for(const [i,plane] of stack.entries()){
      const j=3-i
      plane.rotation.z=-j*(.056+.076*(1-k)+.031*pitch)
      plane.position.set(.007*j,-.006*j,-.046*j)
    }
    front.visible=turn<.5
    front.rotation.x=turn*Math.PI
    front.position.z=.01+.096*pitch
    for(const [i,paper] of rows.entries()){
      const negative=i===0||i===2
      const away=negative?smooth(i===0?0:.08,i===0?.87:1,clean):0
      paper.visible=front.visible&&away<.998
      if(!paper.visible)continue
      const adjustment=i===1?smooth(.16,.91,clean):i>2?2*smooth(.17,1,clean):0
      const slot=i-adjustment+(i===1?2*moved:i>2?-moved:0)
      const lift=i===1?Math.sin(moved*Math.PI):0
      const y=(H*.5-rowTop-(slot+.5)*lineHeight)/W
      const tilt=front.rotation.x
      const zOffset=.024+.12*lift+.19*away+(i===1 ? .003 : 0)
      paper.position.set(.095*lift+.2*away,y*Math.cos(tilt)-zOffset*Math.sin(tilt),
        front.position.z+zOffset*Math.cos(tilt)+y*Math.sin(tilt))
      paper.rotation.set(tilt,-.56*away-.062*lift,.026*lift-.085*away)
      paper.scale.set(1-.13*away,1-away,1)
      if(i===1)paper.material.uniforms.crop.value.y=(12.5+(first?1:5)*142)/A
    }
    // Both attempt numbers and scores are from the same ten-answer practice job.
    for(const [i,paper] of grade.entries()){
      const prominence=i===1?f.checked:1-f.checked
      paper.visible=turn>=.5
      paper.position.set((i===1?1:-1)*(.026*(1-prominence)+.205*checkTurn),
        .02*(1-prominence),.02+.097*pitch-.039*(1-prominence))
      paper.rotation.x=turn*Math.PI-Math.PI
      paper.rotation.z=(i===1?-1:1)*(.092*(1-prominence)+checkTurn*.084)
    }
    return k
  }
  return {group,display,dispose(){
    for(const m of surfaces){m.material.dispose();m.geometry.dispose()}
    stop()
  }}
}
