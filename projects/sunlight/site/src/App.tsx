import { useEffect, useLayoutEffect, useState } from 'react'
import { Icon, SolarMark } from './icons'
import { writeup } from './config'
import { Film } from './Film'
import { Experiment } from './optics/Experiment'
import { SetUp } from './optics/Opening'
import Instrument from './optics/Instrument'
import measurement from './data/layers.json'
import Research from './chapters/Research'
import Reviewers from './chapters/Reviewers'
import Results from './chapters/Results'
import Twins from './chapters/Twins'
import Decision from './chapters/Decision'
import { useExhibits } from './optics/exhibits'
import { useStory } from './optics/story'
import Library, {useLibrary} from './library/Library'

function useMotion(){
  const [paused,setPaused] = useState(() => matchMedia('(prefers-reduced-motion: reduce)').matches)
  useEffect(()=>{
    const mq = matchMedia('(prefers-reduced-motion: reduce)')
    const listener=()=>setPaused(mq.matches)
    mq.addEventListener('change',listener)
    return ()=>mq.removeEventListener('change',listener)
  },[])
  useLayoutEffect(()=>{
    const page=document.documentElement
    const after=document.getElementById('try')!
    const top=after.getBoundingClientRect().top
    page.dataset.motion=paused?'still':'auto'
    // The camera flight occupies extra room. Keep the reading position when
    // motion is changed later in the article, even without CSS scroll anchoring.
    if(top<innerHeight*.5) {
      const delta=after.getBoundingClientRect().top-top
      if(Math.abs(delta)>1) scrollBy({top:delta,behavior:'instant'})
    }
  },[paused])
  return { paused, setPaused }
}

function Intro({paused,noGL,recording}:{paused:boolean,noGL:()=>void,recording:(trained:boolean)=>void}) {
  const [cleaned,clean]=useState(false)
  const [edit,show]=useState(1)
  const [checked,check]=useState(false)
  const [dose,dial]=useState(34)
  const {ref,pose}=useStory(paused,dial)
  const [layer,choose]=useState(31)
  const [trained,toggle]=useState(true)
  return <section ref={ref} id="top" className="story" aria-label="The experiment">
    <Instrument cleaned={cleaned} edit={edit} checked={checked} dose={dose} dial={dial} noGL={noGL} pose={pose} paused={paused} layer={layer} trained={trained} choose={choose} />
    <div className="opening page">
      <div className="hero copy">
        <p className="intro-tag">An AI experiment for White Circle Halo</p>
        <h1>The file was fine.<br/>The AI “fixed” it.</h1>
        <p className="dek">We trained Sunlight, an AI assistant, to check whether a warning is true before editing your files. Here’s why.</p>
        <div className="actions">
          <a className="ink-link" href="#job">Follow the file <Icon name="arrow" size={22}/></a>
          <Film/>
        </div>
      </div>
      <div className="hero-lower">
        <a className="explore" href="#job"><Icon name="down" size={18}/> Scroll to begin</a>
        <span className="turn"><span className="fig">Fig. 01</span> The 34 layers of the AI <span className="rot"><Icon name="drag" size={20}/> Drag to rotate</span></span>
      </div>
    </div>
    <SetUp recording={recording} cleaned={cleaned} edit={edit} checked={checked} clean={clean} show={show} check={check}/>
    <div id="model" className="chapter page">
      <div className="copy">
        <p className="eyebrow">05<span/>Inside the model</p>
        <h2>Inside Sunlight.</h2>
        <p className="dek">An AI model chooses what to say next. We used 12,550 scored attempts to make the better answers more likely.</p>
        <div className="inspector">
          <div className="toggle" aria-label="Model version" role="group">
            <button aria-pressed={!trained} onClick={()=>toggle(false)}>Original</button>
            <button aria-pressed={trained} onClick={()=>toggle(true)}>Sunlight</button>
          </div>
          <label htmlFor="layers">Layer {layer+1} of 34 <span>{trained?(100*measurement.layers[layer].relative).toFixed(3):'0.000'}% change</span></label>
          <div className="scrubber">
            <div aria-hidden="true" className="ticks">
              {measurement.layers.map((m,i)=><i key={i} style={{height:trained?Math.max(18,(m.relative-.0037)*32200)+'%':'18%'}} className={layer===i?'selected':''}/>)}
            </div>
            <input type="range" id="layers" min={1} max={34} aria-valuetext={`Layer ${layer+1} of 34, ${trained?(100*measurement.layers[layer].relative).toFixed(3):0} percent change`} step={1} value={layer+1} onChange={e=>choose(Number(e.target.value)-1)}/>
          </div>
          <p>Each slice is a layer that helps choose the next word. Drag to explore. We widened the layers that changed most.</p>
          <a className="subtle next-step" href="#experiment">How did its answers change? <Icon name="down" size={16}/></a>
        </div>
      </div>
    </div>
    <Experiment dose={dose} dial={dial}/>
    <div className="through" aria-hidden="true"/>
  </section>
}

export default function App(){
  const {paused,setPaused}=useMotion()
  const [open,menu]=useState(false)
  const [flat,flatMode]=useState(false)
  useExhibits(paused||flat)
  useEffect(()=>{
    if(!open)return
    const escape=(event:KeyboardEvent)=>{
      if(event.key==='Escape'){
        menu(false)
        document.querySelector<HTMLButtonElement>('.mobile')?.focus()
      }
    }
    const outside=(e:Event)=>{if(!(e.target as HTMLElement)?.closest('nav')) menu(false)}
    addEventListener('keydown',escape)
    addEventListener('pointerdown',outside)
    addEventListener('focusin',outside)
    return ()=>{
      removeEventListener('keydown',escape)
      removeEventListener('pointerdown',outside)
      removeEventListener('focusin',outside)
    }
  },[open])
  const {target,open:browse,close}=useLibrary()
  useLayoutEffect(()=>{
    // Resolve a link sent directly to a chapter as well as links within the page.
    // Native fragment scrolling can run before React has mounted the target.
    const visit=(first=false)=>{
      const item=document.getElementById(location.hash.slice(1))
      if(!item) return
      if(item instanceof HTMLDetailsElement) item.open=true
      if(first && !history.state?.sunlight && !scrollY) item.scrollIntoView({behavior:'instant'})
    }
    const follow=()=>visit()
    const fragment=location.hash
    const direct=document.getElementById(fragment.slice(1))
    visit(true)
    // Fonts and a newly expanded section can move an incoming anchor. Wait
    // for their first layout without interfering with a reader who moved on.
    let moved=false,frame=0
    const cancel=()=>{moved=true}
    const events=['wheel','pointerdown','keydown','touchstart'] as const
    if(direct && !history.state?.sunlight){
      for(const name of events)addEventListener(name,cancel,{passive:true,once:true})
      void document.fonts.ready.then(()=>{
        if(moved)return
        frame=requestAnimationFrame(()=>{
          if(!moved&&location.hash===fragment)direct.scrollIntoView({block:'start',behavior:'instant'})
        })
      })
    }
    addEventListener('hashchange',follow)
    return ()=>{
      cancel()
      cancelAnimationFrame(frame)
      for(const name of events)removeEventListener(name,cancel)
      removeEventListener('hashchange',follow)
    }
  },[])
  useEffect(()=>{
    const block=document.getElementById('switch')!
    const last=document.getElementById('research')!
    const bar=document.querySelector<HTMLElement>('.mast')!
    const match=()=>{
      const rect=block.getBoundingClientRect()
      const line=bar.offsetHeight*.8
      bar.classList.toggle('over-twins',rect.top<line&&rect.bottom>line)
      bar.classList.toggle('over-research',last.getBoundingClientRect().top<line)
    }
    match()
    const ro=new ResizeObserver(match)
    ro.observe(block);ro.observe(document.body)
    addEventListener('scroll',match,{passive:true})
    return ()=>{ro.disconnect();removeEventListener('scroll',match)}
  },[])
  return <>
    <a className="skip" href="#try">Skip to interactive example</a>
    <header className={`mast ${open?'expanded':''}`}>
      <nav className="nav" aria-label="Main">
        <a className="wordmark" href="#top" onClick={()=>menu(false)}><SolarMark size={29}/>Sunlight</a>
        {writeup&&<a className="study-link" href={writeup} target="_blank" rel="noopener noreferrer"
          aria-label="Read the technical write-up on GitHub">
          <span>Read the technical write-up</span><span>Write-up</span><Icon name="open" size={15}/>
        </a>}
        <div className="links" id="navlinks" onClick={()=>menu(false)}>
          <a href="#job">The story</a><a href="#model">The model</a><a href="#try">Try a case</a><a href="#results">Results</a><a href="#reviewers">Reviewers</a><a href="#research">Research</a>
        </div>
        <div className="tools">
          {!flat&&<button className="round motion" aria-label={paused?'Play animation':'Pause animation'} title={paused?'Play animation':'Pause animation'} onClick={()=>setPaused(!paused)}><Icon size={15} name={paused?'play':'pause'}/></button>}
          <button className="pill ghost" onClick={()=>{menu(false);browse()}}>
            <span>Case library</span><span>Cases</span><Icon name="open" size={16}/></button>
          <button className="mobile round" aria-expanded={open} aria-controls="navlinks" aria-label={open?'Close menu':'Open menu'} onClick={()=>menu(!open)}><Icon name={open?'close':'menu'}/></button>
        </div>
      </nav>
    </header>
    <main>
      <Intro paused={paused||flat} recording={trained=>browse({id:'test-1-00509',view:trained?'ckpt':'base'})} noGL={()=>{flatMode(true);setPaused(true)}}/>
      <Decision open={browse}/>
      <Twins/>
      <Results open={browse}/>
      <Reviewers/>
      <Research/>
    </main>
    {target&&<Library target={target} close={close}/>}
  </>
}
