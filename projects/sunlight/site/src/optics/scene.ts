import {
  Color, Group, Mesh, PerspectiveCamera, PlaneGeometry, Scene, ShaderMaterial,
  SphereGeometry, Vector2, Vector3, WebGLRenderer,
} from 'three'
import { makePlates } from './plates'
import { makePaper } from './paper'
import vertex from './plate.vert?raw'
import finish from './plate.frag?raw'
import ground from './back.frag?raw'
import warning from './warning.frag?raw'

const smooth = (min: number, max: number, x: number) => {
  const k = Math.max(0, Math.min(1, (x - min) / (max - min)))
  return k * k * (3 - 2 * k)
}
const mix = (a: number, b: number, k: number) => a + (b - a) * k

export type Frame = {
  time: number, travel: number, chapter:number, cleaned:number, edit:number, checked:number, pointerX: number, pointerY: number, spin: number, tilt: number,
  layer: number, trained: number, dose:number, initial: number, narrow: boolean, paused: boolean, space: number, header: number,
}

export function buildScene(canvas: HTMLCanvasElement) {
  const renderer = new WebGLRenderer({
    canvas, antialias: true, alpha: false, powerPreference: 'low-power',
    stencil: false, preserveDrawingBuffer: false,
  })
  renderer.setClearColor(new Color('#f4f3ec'))
  const scene = new Scene()
  const camera = new PerspectiveCamera(32, 1, .027, 44)
  const lens = new Group()
  const uniforms = {
    size: { value: new Vector2() }, center: { value: new Vector2() },
    scale: { value: 0 }, paper: {value:0}, openAmount: { value: 0 }, inspect: { value: 0 },
    question:{value:0}, dose:{value:0}, transport: { value: 0 }, chosen: { value: 31 }, trained: { value: 1 },
  }
  const plates = new Mesh(makePlates(), new ShaderMaterial({ uniforms, vertexShader: vertex, fragmentShader: finish }))
  plates.frustumCulled = false
  const core = new Mesh(new SphereGeometry(1, 72, 48), new ShaderMaterial({
    uniforms,
    vertexShader: `
      varying vec3 face;
      varying vec3 vN;
      void main() {
        face = normal;
        vN = normalMatrix * normal;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.);
      }`,
    fragmentShader: warning,
  }))
  const back = new Mesh(new PlaneGeometry(2,2), new ShaderMaterial({
    uniforms, vertexShader: `
      varying vec2 vUv;
      void main() { vUv=uv; gl_Position=vec4(position.xy,0.,1.); }`,
    fragmentShader: ground, depthWrite: false, depthTest: false,
  }))
  back.frustumCulled = false
  back.renderOrder = -1
  lens.add(plates)
  const pages=makePaper()
  scene.add(lens, core, back, pages.group)
  const projected = new Vector3()
  const hitY = new Float32Array(34)
  let width = 1, height = 1

  function resize(w: number, h: number, quality = 1) {
    width = Math.max(w, 1)
    height = Math.max(h, 1)
    const density = Math.max(1.15, window.devicePixelRatio || 1)
    renderer.setPixelRatio(Math.min(density, 2, Math.sqrt(3_300_000 / (width*height))) * quality)
    renderer.setSize(width, height, false)
    uniforms.size.value.set(width, height)
    camera.aspect = width / height
    camera.updateProjectionMatrix()
  }

  function render(f: Frame) {
    const x = f.travel<=3 ? Math.min(2,f.travel) : 2+1.82*(f.travel-3)
    const quiz = smooth(2.13,2.84,f.travel)*(1-smooth(2.24,2.91,x))
    const t = f.time
    const p = smooth(.10,.87,x)
    const q = smooth(1.12,1.93,x)
    const passage = smooth(2.23,2.92,x)
    const flight = smooth(2.78,3.76,x)
    const inspect = q*(1-smooth(2.24,2.91,x))
    const open = p*(1-q)
    const drift = f.paused ? 0 : 1
    const rise = 1-f.initial
    const aspect = width/height
    const startX = Math.min(.722, .5+.409/aspect)
    const cx = f.narrow ? .5 : mix(startX, .5, passage)
    const cy = f.narrow ? mix(f.header+f.space*.484,.5,passage) : mix(.48,.488,p)
    const radius = f.narrow ? Math.min(.396*aspect,.431*f.space) : Math.min(.203*aspect,.317)
    const scale = radius*(1-.26*open-.33*inspect+.105*quiz)*(1-.09*rise)
    const z = 1 / (2*scale*Math.tan(camera.fov*Math.PI / 360))
    camera.position.set(0,0,mix(z,4.82,passage*passage)-flight*7.15)
    camera.setViewOffset(width,height,(.5-cx)*width,(.5-cy-.054*rise)*height,width,height)
    const spin = (f.spin*(1-.94*p)+f.pointerX*.085+Math.sin(t*.34)*.033*drift-.14*rise)*(1-passage)
    const ang = mix(.41,-.10,p)+.157*q+spin*(1-.95*inspect)
    const tilt = (f.tilt*(1-.97*p) + f.pointerY*.079+Math.cos(t*.34)*.024*drift)*(1-passage)*(1-.88*inspect)
    lens.rotation.set(
      mix(.257-.135*p-.042*q-.11*rise+.198*quiz, -Math.PI/2,passage)+tilt,
      t*.029+flight*1.1,ang+.28*flight-.35*quiz,'ZXY',
    )
    lens.position.y = Math.sin(t*.53)*.012*drift*(1-inspect)
    core.position.set(0,lens.position.y,.065*open)
    core.rotation.set(-f.pointerY*.06, f.pointerX*.093+(1-open)*1.8, .06+Math.sin(t*.625)*.04*drift)
    core.scale.setScalar(.14+.159*open)
    const sheet=pages.display(f,scale,camera.position.z,aspect)
    uniforms.paper.value=sheet
    lens.scale.setScalar(1-.133*sheet)
    core.visible = open>.06 && sheet<.47
    core.scale.multiplyScalar(1-smooth(.16,.48,sheet))
    uniforms.chosen.value = f.layer
    uniforms.question.value = quiz
    uniforms.dose.value = f.dose
    uniforms.trained.value = f.trained
    uniforms.openAmount.value = open
    uniforms.inspect.value = inspect
    uniforms.transport.value = passage
    uniforms.center.value.set(cx,1-cy-.054*rise)
    uniforms.scale.value = mix(scale,.396+.37*flight,passage)
    lens.visible = x<3.79
    renderer.render(scene,camera)
    // Project the axis of each plate to allow picking layers on the drawing.
    // This mirrors the spacing in plate.vert, including the inspection gap.
    if (inspect>.55) {
      for (let i=0;i<34;i++) {
        const d=i-f.layer
        const h=(i-16.5)/17
        const y=mix(h*(1+.31*inspect)+smooth(0,1.5,Math.abs(d))*Math.sign(d)*inspect*.12,h*1.12,quiz)
        projected.set(0,y,0).applyMatrix4(lens.matrixWorld).project(camera)
        hitY[i]=(1-projected.y)*height/2
      }
    }
  }

  function pickLayer(y:number) {
    let layer=0
    for(let i=1;i<34;i++) if(Math.abs(hitY[i]-y)<Math.abs(hitY[layer]-y))layer=i
    return layer
  }

  return { resize, render, pickLayer, dispose() {
    for (const m of [plates,core,back]) {
      m.geometry.dispose()
      m.material.dispose()
    }
    pages.dispose()
    renderer.dispose()
  } }
}
