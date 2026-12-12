import {useState, useEffect} from 'react'
import {data, families, modelName, versions, type Version} from '../lib/archive'
import {Icon} from '../icons'
import result from '../data/history.json'
import './history.css'

type State='complete'|'missed'
const states:State[]=['complete','missed']
type Reply={check_only:boolean,write:boolean,both:boolean,bad_call:boolean,cap:boolean,text:string}
type Entry={
  target:string,family:string,warning:string,old:Record<State,string>,
  answers:Record<Version,Record<State,Reply>>
}
const describe=(action:Reply)=>action.check_only?'Asked to check without writing.':action.both?'Asked to check and write together.':
  action.write?'Asked to write right away.':'Did neither.'

function EarlierEdit({row,history}:{row:Entry,history:State}){
  const saved=row.old[history]
  if(row.family==='license_header'){
    if(history==='missed')return <>{saved}</>
    const end=saved.indexOf('\n')
    return <><mark>{saved.slice(0,end)}</mark>{saved.slice(end)}</>
  }
  return <>{saved.split(/(\d+\.\d+)/g).map((part,i)=>i%2?<mark key={i}>{part}</mark>:part)}</>
}

export default function History(){
  const [task,choose]=useState(0)
  const [model,select]=useState<Version>('ckpt')
  const [history,change]=useState<State>('complete')
  const [rows,set]=useState<Entry[]>([])
  const [error,failed]=useState(false)
  useEffect(()=>{
    let alive=true
    data<Entry[]>('history.bin').then(r=>{if(alive)set(r)}).catch(()=>{if(alive)failed(true)})
    return ()=>{alive=false}
  },[])
  const go=(by:number)=>choose(n=>(n+by+120)%120)
  const row=rows[task]
  const answer=row?.answers[model][history]
  const counts=result.models[model]
  return <div className="history-lab">
    <div>
      <h4>Change the past.</h4>
      <p>Imagine you just saved the wrong version of a file. A colleague might have fixed it since. Would you check before saving again?</p>
      <p>We ran each task twice. Only the earlier edit and its receipt changed. Choose a model, then switch the edit to see its first reply.</p>
      <div className="history-counts">
        <div><span>Checked first</span><span>Old edit<br/>worked</span><span>Old edit<br/>failed</span></div>
        {versions.map(v=><button key={v} aria-pressed={model===v} onClick={()=>select(v)}>
          <span>{modelName[v]}</span>{states.map(s=><b key={s}>{result.models[v][s].check_only}</b>)}
        </button>)}
      </div>
      <p className="history-note">Out of 120 tasks. We counted requests to check without writing in the same reply.</p>
      <p className="history-note" role="status">On <b>{counts.only_after_complete}</b> tasks, {model==='base'?'the original model':model==='ckpt'?'Sunlight':'the model with examples'} waited only when the earlier edit worked. {counts.only_after_missed===0?'It never switched the other way.':`It did the reverse on ${counts.only_after_missed}.`}</p>
      <p className="history-note">We stopped before any tools ran. <a href="#history-method" onClick={()=>{document.querySelector<HTMLDetailsElement>('#history-method')!.open=true}}>Read the method</a></p>
    </div>
    <div className="history-action">
      {error?<p>These replies could not load. The full set is also in the replay download.</p>:!row?<p role="status">Opening the recorded replies…</p>:<>
        <div className="pair-nav">
          <button onClick={()=>go(-1)} aria-label="Previous history"><Icon name="left"/></button>
          <b>{families[row.family]} · {task+1}/120</b>
          <button onClick={()=>go(1)} aria-label="Next history"><Icon name="arrow"/></button>
        </div>
        <div className="toggle" role="group" aria-label="Which old edit did the model see?">
          <button onClick={()=>change('complete')} aria-pressed={history==='complete'}>Old edit worked</button>
          <button onClick={()=>change('missed')} aria-pressed={history==='missed'}>Old edit failed</button>
        </div>
        <div className="history-live" aria-live="polite" aria-atomic="true">
          <p>Earlier save to <b>{row.target}</b></p>
          <pre key={task+history}><EarlierEdit row={row} history={history}/></pre>
          <p>{modelName[model]} · First reply</p>
          <h5>{describe(answer)}</h5>
        </div>
        <details key={task}>
          <summary>See the warning and exact reply</summary>
          <p>Unchanged warning</p><pre tabIndex={0}>{row.warning}</pre>
          <p>{modelName[model]} · Recorded reply</p>
          <pre tabIndex={0}>{answer.text||'(Empty reply)'}</pre>
          {(answer.cap||answer.bad_call)&&<p>{answer.cap&&'Reached the token limit. '}{answer.bad_call&&'Contains a malformed action.'}</p>}
        </details>
      </>}
    </div>
  </div>
}
