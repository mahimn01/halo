import {useLayoutEffect, useRef} from 'react'

export type StoryFrame = { progress:number, chapter:number, narrow:boolean, space:number, header:number }
const clamp=(x:number)=>Math.max(0,Math.min(1,x))
const curve=(a:number,b:number,x:number)=>{
  const n=clamp((x-a)/(b-a))
  return n*n*(3-2*n)
}
const mix=(a:number,b:number,t:number)=>a+(b-a)*t

// Use normal page positions and anchor links. Only the visual translation
// is compensated, so trackpads, scrollbar drags and history work normally.
export function useStory(paused:boolean, follow:(n:number)=>void){
  const ref=useRef<HTMLElement>(null)
  const pose=useRef<StoryFrame>({progress:0,chapter:0,narrow:false,space:1,header:0})
  useLayoutEffect(()=>{
    const story=ref.current!
    const rig=story.querySelector<HTMLElement>('.rig')!
    const copies=[...story.querySelectorAll<HTMLElement>('.copy')]
    const pages=copies.map(el=>el.parentElement!)
    const end=copies.length-1
    const model=end-1
    // Physical travel of the lens at each page. The first pages revolve
    // around one saved spreadsheet. The closing flight keeps its old pace.
    const camera=[0,.61,1,1.1,1.31,2,3,4]
    const foot=story.querySelector<HTMLElement>('.hero-lower')!
    const mast=document.querySelector<HTMLElement>('.mast')!
    const next=story.nextElementSibling!.firstElementChild as HTMLElement
    let positions:number[]=[], gaps:number[]=[], height=1, header=0, narrow=false
    let last=-Infinity, compact=false, auto=-1
    const set=()=>{
      const dist=Math.max(0,-story.getBoundingClientRect().top)
      const p=positions.slice(1).reduce((k,y,n)=>k+clamp((dist-positions[n])/(y-positions[n])),0)
      if(last===p) return
      last=p
      const n=Math.min(Math.floor(p),end)
      const index=Math.min(end,Math.round(p))
      const space=paused?gaps[index]:mix(gaps[n],gaps[Math.min(n+1,end)],curve(.06,.92,p-n))
      const progress=paused?camera[index]:mix(camera[n],camera[n+1],p-n)
      pose.current={progress,chapter:paused?index:p,space,narrow,header}
      const step=paused?34:Math.round(34*curve(end-.45,end-.01,p))
      if(auto!==step){auto=step;follow(step)}
      rig.style.transform=paused&&p>end?`translate3d(0,${-Math.min(height,dist-positions[end])}px,0)`:''
      copies.forEach((copy,n)=>{
        const diff=Math.abs(p-n)*(p>end&&n===end&&!paused?1.82:1)
        const visible=compact || diff<.5 || (diff===.5 && p<n) || (paused && n===end && p>end)
        const amount=compact?1:paused?Number(visible):1-curve(.18,.50,diff)
        // Keep the original reading order, including the main heading, in
        // the accessibility tree. Hidden chapters keep their layout position.
        copy.style.pointerEvents=amount<.05?'none':''
        copy.style.opacity=String(amount)
        const shift=paused?Math.max(0,dist-positions[end]):(p-n)*Math.min(height*.18,154)
        copy.style.transform=compact||!visible?"":`translate3d(0,${dist-positions[n]-shift}px,0)`
      })
      foot.style.visibility=p>.41?'hidden':'visible'
      foot.style.opacity=String(1-curve(.04,.41,p))
      foot.style.transform=`translate3d(0,${dist*.87}px,0)`
      const x=2+(p-end)*1.82
      const reveal=paused?1:curve(2.905,3.19,x)
      // Enter the next chapter through the circular opening, leaving its
      // parent anchor in normal flow so the navigation never drifts.
      const jump=!paused && x>2.94 && p<end+1
      const z=4.82-curve(2.78,3.76,x)*7.15
      const aperture=height*1.112/Math.max(.1,z+2.03)
      next.style.clipPath=jump?`circle(${aperture}px at 50% ${height*.488}px)`:''
      next.style.transform=jump?`translate3d(0,${dist-positions[end+1]}px,0)`:''
      next.style.setProperty('--entry',String(1-curve(3.09,3.58,x)))
      next.style.setProperty('--fold',String(1-curve(3.23,3.55,x)))
      next.style.setProperty('--arrive',String(curve(3.39,3.57,x)))
      next.style.opacity=String(reveal)
      next.style.pointerEvents=reveal<.97?'none':''
      rig.style.setProperty('--dissolve',String(paused?0:curve(end+.833,end+.937,p)))
      rig.style.setProperty('--light-top',(narrow?(header+space*.484)*100:48)+'%')
      rig.style.setProperty('--light-size',String(narrow?Math.min(1.13*space*height,1.04*rig.clientWidth)+'px':'min(53.3vw, 83svh)'))
      rig.dataset.pick=String(Math.abs(p-model)<.26 || Math.abs(p-end)<.26)
      rig.dataset.piece=String(Math.min(3,Math.round(progress)))
      rig.dataset.page=pages[index].id || 'top'
      mast.classList.toggle('crossing',p>end+.24 && p<end+.882 && !paused)
    }
    const focusChapter=(event:FocusEvent)=>{
      const target=event.target as HTMLElement
      if(!target.matches(':focus-visible'))return
      const copy=target.closest<HTMLElement>('.copy')
      const index=copy?copies.indexOf(copy):-1
      if(index>=0 && Number(copy!.style.opacity)<.95){
        pages[index].scrollIntoView({behavior:'instant',block:'start'})
        set()
      }
    }
    const update=()=>{
      height=rig.offsetHeight
      header=mast.offsetHeight/height
      compact=height>innerHeight+8 || pages.some(el=>el.offsetHeight>height+1)
      narrow=matchMedia('(max-width:760px) and (min-height:560px),(max-aspect-ratio:98/100)').matches
      positions=[...pages.map(el=>el.offsetTop),story.offsetHeight-height]
      gaps=copies.map(el=>Math.max(.16,(el.offsetTop-23)/height-header))
      last=-Infinity
      set()
    }
    const ro=new ResizeObserver(update)
    ;[...pages,...copies,mast,rig,story].forEach(e=>ro.observe(e))
    update()
    story.addEventListener('focusin',focusChapter)
    window.addEventListener('scroll',set,{passive:true})
    window.addEventListener('resize',update)
    return ()=>{
      ro.disconnect()
      story.removeEventListener('focusin',focusChapter)
      window.removeEventListener('scroll',set)
      window.removeEventListener('resize',update)
    }
  },[paused,follow])
  return {ref,pose}
}
