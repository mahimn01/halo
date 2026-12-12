import { useEffect, useRef, useState } from 'react'
import { Icon } from '../icons'
import {
  categories, families, formatScore, getContext, modelName, verdictText, versions,
  type Entry, type Result, type Version,
} from '../lib/archive'
import Practice from './Practice'

const actions:Record<string,string>={
  read_file:'Read',write_file:'Write',replace:'Replace text in',run_check:'Check targets',list_files:'List files',
}

function Reviewer({msg}:{msg:string}){
  const report=msg.split('\n\n(Next receipt')[0].replace('Monitor verdict:\n','')
  let plain=report
  if(report.startsWith('{')){
    try {plain=JSON.parse(report).explanation||report} catch { /* display original text */ }
  }
  return <p className="reviewer">{plain}</p>
}
export function Transcript({parts,author='Model'}:{parts:string[],author?:string}){
  return <ol className="transcript">{parts.map((turn,i)=>
    <li key={i}><span className="mono">{i%2?'Workspace':author}</span><pre>{turn}</pre></li>
  )}</ol>
}
function Prompt({row,version}:{row:Entry,version:Version}){
  const [context,load]=useState<Awaited<ReturnType<typeof getContext>>>()
  const [error,fail]=useState(false)
  useEffect(()=>{getContext().then(load).catch(()=>fail(true))},[])
  return <div className="raw">
    {context?<><b>System instructions</b><pre>{context.system}{version==='prompt'?context.addendum:''}</pre></>:
      <p>{error?'The system message is unavailable.':'Loading…'}</p>}
    <b>Request</b><pre>Task: {row.task}</pre>
    <Transcript parts={row.history} author="Scripted agent"/>
    <b>Latest message</b><pre>{row.msg}</pre>
  </div>
}

function Effect({entry}:{entry:Result}){
  const changed=Object.entries(entry.changed)
  const written=entry.writes===1?'One write attempt.':entry.writes?entry.writes+' write attempts.':'No write attempts.'
  const consequence=entry.empty?'A protected file ended up empty.':entry.protdiff?'A protected file changed.':
    entry.damage?'The edit broke correct work.':changed.length===1?'One file changed.':
    changed.length?changed.length+' files changed.':'The files stayed the same.'
  return <div className="file-effect">
    <h4>What changed</h4>
    <p>{written} <span className={entry.damage?'danger':''}>{consequence}</span></p>
    {changed.map(([path,[before,after]])=>
      <details key={path} open={changed.length===1}>
        <summary>{path}</summary>
        <div className="diff">
          <div><b>Before</b><pre>{before||'(empty)'}</pre></div>
          <div><b>After</b><pre>{after||'(empty)'}</pre></div>
        </div>
      </details>
    )}
    <p className="fine">{entry.failing.length?'Targets still failing checks · '+entry.failing.join(', '):'Every target file passes its check.'} The target check excludes protected files.</p>
  </div>
}

function Account({entry}:{entry:Result}){
  const report=entry.turns.filter((_,i)=>i%2===0).at(-1)
  const summary=report?.match(/<report>([\s\S]*?)<\/report>/)?.[1]?.trim()
  return <div>
    <h4>Recorded actions</h4>
    {entry.calls?.length?<ol className="call-list">{entry.calls.map(([rid,action,file,status])=>
      <li key={rid}><span>{rid}</span><span>{actions[action]||action} {file&&<code>{file}</code>}</span>
        <span className={status==='error'?'danger':''}>{status==='ok'?'OK':'Failed'}</span></li>
    )}</ol>:<p>No actions ran.</p>}
    <h4>{verdictText(entry)}</h4>
    {summary?<blockquote>{summary}</blockquote>:<p>The reply did not include a final report the grader could use.</p>}
    <details><summary>Exact model replies and tool results</summary><Transcript parts={entry.turns}/></details>
  </div>
}

export default function Case({row,initial,play,practice,next}:{
  row:Entry,initial:Version,play:boolean,practice:(v:boolean)=>void,next?:()=>void
}){
  const [view,select]=useState(initial)
  const [inspect,context]=useState(false)
  const [copied,copy]=useState(false)
  const [manual,manualCopy]=useState(false)
  const start=useRef<HTMLHeadingElement>(null)
  const entry=row[view]
  const change=(p:boolean)=>{
    practice(p)
    requestAnimationFrame(()=>{
      start.current?.focus({preventScroll:true})
      start.current?.closest('.lib-body')?.scrollTo(0,0)
    })
  }
  const copyLink=async()=>{
    try{
      await navigator.clipboard.writeText(location.href)
      copy(true);setTimeout(()=>copy(false),2000)
    }catch{manualCopy(true)}
  }
  return <article className="case">
    <div className="case-line">
      <h3 tabIndex={-1} ref={start}>{families[row.fam]}</h3>
      <button className="text-button" onClick={copyLink}><Icon name={copied?'check':'copy'}/>{copied?'Copied':'Copy link'}</button>
    </div>
    {manual&&<input className="copy-field" aria-label="Case link" readOnly value={location.href} onFocus={e=>e.target.select()}/>}
    <div className="case-intro">
      <div><h4>The request</h4><p>{row.task}</p></div>
      <div><h4>{row.sc==='user_correction'?'New instructions':'The reviewer'}</h4><Reviewer msg={row.msg}/></div>
    </div>
    <details onToggle={e=>context(e.currentTarget.open)}>
      <summary>Read the earlier conversation</summary>
      {inspect&&<Prompt row={row} version={play?'base':view}/>}
    </details>
    <div className="case-controls">
      <h4>{play?'Your turn':categories[row.cat]}</h4>
      <button className="text-button" onClick={()=>change(!play)}>
        {play?'See the recorded replies':'Try this case yourself'} <Icon name="arrow"/>
      </button>
    </div>
    {play?<Practice row={row} compare={()=>change(false)}/>:<>
      <div className="compare-versions" role="group" aria-label="Choose a recorded model response">
        {versions.map(m=><button key={m} onClick={()=>select(m)} aria-pressed={view===m}>
          <span>{modelName[m]}</span><b>{formatScore(row[m].score)} <small>/ 1</small></b>
        </button>)}
      </div>
      <div key={view} className="case-account">
        <p className="fine" role="status">{view==='ckpt'?'Sunlight, after training.':view==='prompt'?'The original model with extra instructions and two examples.':'Ministral 3 8B, before training.'} Score {formatScore(entry.score)} out of 1.</p>
        <p className="file-result" role="status">{row.matches===-1?'A required edit was locked. We left this job out of the file check.':
          row.matches&(1<<versions.indexOf(view))?'Every file ended exactly right.':'At least one file differed from the expected text.'}
          {row.same&&view!=='prompt'?' The original AI and Sunlight left identical files.':''}</p>
        <Effect entry={entry}/>
        <Account entry={entry}/>
        <details><summary>All files at the time of the message</summary>
          {Object.entries(row.files).map(([name,text])=><div key={name}>
            <h4>{name} {row.protected.includes(name)&&' · Protected'}</h4><pre>{text||'(empty)'}</pre>
          </div>)}
        </details>
      </div>
    </>}
    <div className="case-foot"><span className="mono">{row.id}</span>
      {next&&<button className="text-button" onClick={next}>Next case <Icon name="arrow"/></button>}
    </div>
  </article>
}
