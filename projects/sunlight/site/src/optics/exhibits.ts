import {useLayoutEffect} from 'react'

// A single viewport read for each visible exhibit, followed by writes to
// compositor properties. There is no timer and scrolling is never intercepted.
export function useExhibits(still:boolean){
  useLayoutEffect(()=>{
    if(still) return
    const list=Array.from(document.querySelectorAll<HTMLElement>('[data-exhibit]'))
    const track=new Set<HTMLElement>()
    let raf=0
    const update=()=>{
      raf=0
      const viewport=window.innerHeight
      const poses=[]
      for(const el of track){
        const top=el.getBoundingClientRect().top
        const travel=Math.min(.56*viewport,512)
        const p=Math.max(0,Math.min(1,(top-viewport*.92+travel)/travel))
        poses.push([el,(p*p*(3-2*p)).toFixed(4)] as const)
      }
      for(const [el,value] of poses)if(el.style.getPropertyValue('--arriving')!==value)
        el.style.setProperty('--arriving',value)
    }
    const wake=()=>{if(!raf&&track.size)raf=requestAnimationFrame(update)}
    const observer=new IntersectionObserver(events=>{
      for(const e of events){
        const el=e.target as HTMLElement
        if(e.isIntersecting)track.add(el)
        else track.delete(el)
      }
      wake()
    },{rootMargin:'80px 0px'})
    for(const el of list)observer.observe(el)
    const size=new ResizeObserver(wake)
    size.observe(document.body)
    window.addEventListener('scroll',wake,{passive:true})
    window.addEventListener('resize',wake)
    return ()=>{
      cancelAnimationFrame(raf)
      observer.disconnect()
      size.disconnect()
      window.removeEventListener('scroll',wake)
      window.removeEventListener('resize',wake)
      for(const el of list)el.style.removeProperty('--arriving')
    }
  },[still])
}
