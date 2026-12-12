import { useEffect, useRef, useState, type RefObject } from 'react'
import type { Frame } from './scene'
import { PaperFallback, type Lesson } from './Opening'
import type { StoryFrame } from './story'
import measure from '../data/layers.json'

const imageURL=(name:string)=>window.__SUNLIGHT_FILES__?'data:image/webp;base64,'+window.__SUNLIGHT_FILES__[name]:import.meta.env.BASE_URL+name

type Props = Lesson & { noGL:()=>void, paused: boolean, layer: number, trained: boolean, dose:number, dial:(n:number)=>void, pose:RefObject<StoryFrame>, choose:(layer:number)=>void }

export default function Instrument({ cleaned, edit, checked, noGL, paused, layer, trained, dose, dial, pose, choose }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const rig = useRef<HTMLDivElement>(null)
  const hit = useRef<HTMLDivElement>(null)
  const [ready, setReady] = useState(false)
  const [failed, setFailed] = useState(false)
  const min=Math.min(...measure.layers.map(m=>m.relative)), max=Math.max(...measure.layers.map(m=>m.relative))
  const input = useRef({ cleaned, edit, checked, paused, layer, trained, dose, dial, kick: () => {}, choose })
  useEffect(() => {
    const u = input.current
    Object.assign(u, { cleaned, edit, checked, paused, layer, trained, dose, dial, choose })
    u.kick()
  }, [cleaned, edit, checked, paused, layer, trained, dose, dial, choose])

  useEffect(() => {
    const el = canvas.current!, node = rig.current!, handle = hit.current!
    let dead = false, waiting = false
    let off = () => {}
    const fallback = () => { if (!dead) { setFailed(true); setReady(false); noGL() } }
    if (!el.getContext('webgl2', { alpha: false, antialias: true, powerPreference: 'low-power' })) {
      fallback()
      return
    }
    import('./scene').then(({ buildScene }) => {
      if (dead) return
      const scene = buildScene(el)
      const i = input.current
      const ptr = { x: 0, y: 0, spin: 0, tilt: 0, startX: 0, startY: 0, x0: 0, y0: 0, id: -1 }
      const frame: Frame = {
        time: 0, travel: 0, chapter:0, cleaned:+i.cleaned, edit:i.edit===1?1:0, checked:+i.checked, pointerX: 0, pointerY: 0, spin: 0, tilt: 0, layer: i.layer, trained: +i.trained, dose:i.dose, space: 1, header:0,
        initial: i.paused ? 1 : 0, narrow: false, paused: i.paused,
      }
      let w = 0, h = 0, raf = 0, since = 0, last = 0, fpsBudget = 0
      let lastTravel = -1, quality = 1, reveal = 0
      let active = true
      const tick = (now: number) => {
        raf = 0
        if (dead || document.hidden || !active || waiting) return
        const dt = Math.min(.064, (now-last)/1000 || .016)
        const {progress,chapter,narrow,space,header}=pose.current
        const playing = !i.paused && progress < 3.98
        // Cap idle frames. While scrolling or dragging keep the refresh rate native.
        const changed = Math.abs(lastTravel-progress)>.0003 || ptr.id !== -1 ||
          Math.abs(frame.cleaned-Number(i.cleaned))>.001 || Math.abs(frame.edit-Number(i.edit===1))>.001 ||
          Math.abs(frame.checked-Number(i.checked))>.001 || Math.abs(frame.dose-i.dose)>.001 || Math.abs(frame.layer-i.layer)>.001 || Math.abs(frame.trained-Number(i.trained))>.001
        if (!changed && playing && frame.initial===1 && now-last < 30) { kick(); return }
        if (!since) since = now
        if (playing && changed && quality > .72 && dt > .048 && dt < .064 && now-since > 1300) {
          fpsBudget++
          if (fpsBudget > 10) { quality = .69; scene.resize(w,h,quality) }
        }
        if (playing) frame.time += dt
        frame.paused = !playing
        frame.initial = playing ? 1-Math.pow(1-Math.min(1,(now-since)/1650),4) : 1
        frame.travel = playing ? progress : progress < .5 ? 0 : progress < 1.5 ? 1 : progress < 2.5 ? 2 : progress < 3.55 ? 3 : 4
        frame.narrow = narrow; frame.space = space; frame.header = header
        frame.chapter = chapter
        const blend = playing ? 1-Math.exp(-dt*10) : 1
        const settle=(a:number,b:number)=>Math.abs(a-b)<.001?b:a+(b-a)*blend
        frame.cleaned=settle(frame.cleaned,+i.cleaned)
        frame.checked=settle(frame.checked,+i.checked)
        frame.edit=settle(frame.edit,Number(i.edit===1))
        frame.pointerX += (ptr.x-frame.pointerX)*blend
        frame.pointerY += (ptr.y-frame.pointerY)*blend
        if (progress>1.1) ptr.spin=ptr.tilt=0
        frame.spin += (ptr.spin-frame.spin)*blend
        frame.tilt += (ptr.tilt-frame.tilt)*blend
        frame.layer += (i.layer-frame.layer)*(playing ? 1-Math.exp(-22*dt) : 1)
        frame.trained += (+i.trained-frame.trained)*blend
        frame.dose = i.dose
        last = now; lastTravel = progress
        scene.render(frame)
        if (!reveal) { setReady(true); reveal = 1 }
        if (playing) kick()
      }
      function kick() {
        if (!raf && active && !dead && !waiting && !document.hidden) raf = requestAnimationFrame(tick)
      }
      i.kick = kick
      const update = () => {
        const nextW = node.clientWidth, nextH = node.clientHeight
        if (nextW !== w || nextH !== h) {
          w=nextW; h=nextH; scene.resize(w,h,quality)
        }
        kick()
      }
      const picking = () => node.dataset.pick==='true'
      function pick(y:number) {
        const layer=scene.pickLayer(y-node.getBoundingClientRect().top)
        if(pose.current.progress>2.5)i.dial(layer+1)
        else i.choose(layer)
      }
      const pointerDown = (e: PointerEvent) => {
        if (e.button !== 0 || !e.isPrimary) return
        handle.setPointerCapture(e.pointerId)
        if(picking()) pick(e.clientY)
        ptr.startX=e.clientX; ptr.startY=e.clientY; ptr.id=e.pointerId
        ptr.x0=ptr.spin; ptr.y0=ptr.tilt
        handle.dataset.moving = 'true'
        kick()
      }
      const move = (e: PointerEvent) => {
        if (ptr.id === e.pointerId) {
          if(picking()) {pick(e.clientY);return}
          ptr.spin=ptr.x0+(e.clientX-ptr.startX)*4/Math.min(w,h)
          ptr.tilt=Math.max(-1.65,Math.min(1.65,ptr.y0+(e.clientY-ptr.startY)*3.8/Math.min(w,h)))
          kick()
        } else if (e.pointerType === 'mouse' && !i.paused) {
          ptr.x = 2*e.clientX/w - 1; ptr.y=2*e.clientY/h - 1
          kick()
        }
      }
      const end = () => { ptr.id = -1; delete handle.dataset.moving }
      const reset = () => { ptr.spin=0; ptr.tilt=0; kick() }
      const io = new IntersectionObserver(([entry]) => { active=entry.isIntersecting; kick() })
      io.observe(node)
      const ro = new ResizeObserver(update)
      ro.observe(node)
      const onLost = (e: Event) => { e.preventDefault(); waiting = true; fallback() }
      const restored = () => { waiting = false; setFailed(false); reveal=0; kick() }
      handle.addEventListener('pointerdown',pointerDown)
      handle.addEventListener('lostpointercapture',end)
      handle.addEventListener('dblclick',reset)
      window.addEventListener('pointermove',move,{passive:true})
      window.addEventListener('scroll',kick,{passive:true})
      document.addEventListener('visibilitychange',kick)
      el.addEventListener('webglcontextlost',onLost)
      el.addEventListener('webglcontextrestored',restored)
      update()
      off = () => {
        cancelAnimationFrame(raf)
        i.kick=()=>{}
        io.disconnect()
        ro.disconnect()
        handle.removeEventListener('pointerdown',pointerDown)
        handle.removeEventListener('lostpointercapture',end)
        handle.removeEventListener('dblclick',reset)
        window.removeEventListener('pointermove',move)
        window.removeEventListener('scroll',kick)
        document.removeEventListener('visibilitychange',kick)
        el.removeEventListener('webglcontextlost',onLost)
        el.removeEventListener('webglcontextrestored',restored)
        scene.dispose()
      }
    }).catch(fallback)
    return () => { dead=true; off() }
  }, [])
  return <div ref={rig} className={'rig'+(ready?' lit':'')+(failed?' static':'')} aria-hidden="true">
    <div className="still">
      {!ready&&<img className="poster" src={imageURL('model.webp')} alt="" fetchPriority="low"/>}
      {failed&&<img className="opened" src={imageURL('warning.webp')} alt="" loading="lazy"/>}
      {!ready&&<PaperFallback cleaned={cleaned} edit={edit} checked={checked}/>}
      <div className="fallback-layers">
      {[...measure.layers].reverse().map((v,i)=><i key={i} className={(v.n===layer+1?'chosen ':'')+(v.n<=dose?'active':'')} style={{width:trained?(68+32*(v.relative-min)/(max-min))+'%':'68%'}}/>)}
    </div></div>
    <canvas ref={canvas} />
    <div className="rotate-zone" ref={hit} />
  </div>
}
