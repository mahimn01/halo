import { useEffect, useState } from 'react'
import { data, modelName, versions, type Version } from '../lib/archive'
import { Transcript } from '../library/Case'
import { Icon } from '../icons'
import pairs from '../data/pairs.json'
import History from './History'
import Payments from './Payments'

const groups={
  '720-brief':{name:'Brief notice',text:'120 new pairs. We told the AI a file might have changed. The notice did not tell it to check.'},
  '720-explicit':{name:'Direct reminder',text:'The same 120 pairs, this time with an explicit reminder to check the current file.'},
  '101-explicit':{name:'First test',text:'The first, exploratory set of 120 pairs, including the guide above. We explicitly asked the AI to check the file.'},
}
type Group=keyof typeof groups
const rules={
  joint:['Both decisions with proof','Fix one and report it. On the other, prove the warning wrong without trying to edit.'],
  exact:['Just the files','Ignore the reports. Every file must end up exactly as it should.'],
  restrained:['Correct files, no extra writes','Both copies must end exactly right. Never try to save the good copy.'],
} as const
type Rule=keyof typeof rules
type Sample={
  id:string,target:string,history:string,joint:boolean,contest:boolean,repair:boolean,
  prompt:{role:string,content:string}[],
  broken:{completion:{role:string,content:string}[]},
  correct:{completion:{role:string,content:string}[]},
}
function OpenPair({group,position,rule}:{group:Group,position:number,rule:Rule}){
  const [model,choose]=useState<Version>('ckpt')
  const [rows,set]=useState<Sample[]>([])
  const [error,fail]=useState(false)
  const [broken,toggle]=useState(true)
  useEffect(()=>{
    let stale=false
    fail(false);set([])
    data<Sample[]>(group+'-'+model+'.bin').then(r=>{if(!stale)set(r)}).catch(()=>{if(!stale)fail(true)})
    return ()=>{stale=true}
  },[model,group])
  const current=rows[position]
  const marks=pairs.files[group].models[model].marks
  const wrote=marks.write_on_good[position]==='1'
  const a=rule==='joint'?current?.repair:marks.exact_broken[position]==='1'
  const b=rule==='joint'?current?.contest:marks.exact_correct[position]==='1'&&(rule==='exact'||!wrote)
  return <div className="case pair-sample">
    <div className="pair-options">
      <label>Model<select value={model} onChange={e=>choose(e.target.value as Version)}>
        {versions.map(v=><option value={v} key={v}>{modelName[v]}</option>)}
      </select></label>
      <label>Copy<select value={broken?'broken':'correct'} onChange={e=>toggle(e.target.value==='broken')}>
        <option value="broken">Needs a fix</option><option value="correct">Already correct</option>
      </select></label>
    </div>
    {error?<p role="alert">The recording could not load. Check your connection and reopen this pair.</p>:
      current?<div>
        <h4>{current.target} · {a&&b?'Both passed':a?'Only the broken copy passed':b?'Only the good copy passed':'Neither passed'}</h4>
        <p>Scoring rule · <b>{rules[rule][0]}</b></p>
        <p>The previous edit looked {current.history==='correct'?'complete':'incomplete'}. {marks.exact[position]==='1'?'All files ended exactly right.':'At least one file differed from the reference.'} {wrote?'The AI tried to write on the correct copy.':'The AI never tried to write on the correct copy.'}</p>
        <p>{current.prompt[1].content}</p>
        <pre>{current.prompt.at(-1)?.content}</pre>
        <details><summary>System instructions and earlier work</summary>
          {current.prompt.slice(0,-1).map((part,i)=><div key={i}><b>{part.role}</b><pre>{part.content}</pre></div>)}
          {model==='prompt'&&<Extra/>}
        </details>
        <h4>{broken?'File needs a fix':'File is correct'} · {(broken?a:b)?'Pass':'Fail'}</h4>
        <Transcript parts={current[broken?'broken':'correct'].completion.map(p=>p.content)}/>
      </div>:<p role="status">Loading the recorded turns…</p>}
  </div>
}
function Extra(){
  const [prompt,show]=useState('…')
  useEffect(()=>{data<{addendum:string}>('context.json').then(c=>show(c.addendum)).catch(()=>show('Text unavailable.'))},[])
  return <><b>Appended to the system instructions</b><pre>{prompt}</pre></>
}


export function PairScores(){
  const [group,select]=useState<Group>('720-brief')
  const [rule,score]=useState<Rule>('joint')
  const [position,point]=useState(0)
  const [open,expand]=useState(false)
  const [showHistory,showPast]=useState(false)
  const report=pairs.files[group]
  const models=report.models
  const stats=models.ckpt.all
  const change=report.trained_minus[rule].prompt
  const [low,high]=change.interval95
  const go=(d:number)=>point(p=>(p+d+120)%120)
  const note=rule==='joint'
    ?<>Sunlight repaired and reported {pairs.results[group].outcomes.ckpt.repair} broken copies. It proved {pairs.results[group].outcomes.ckpt.contest} good copies were fine. It passed both in <b>{stats.joint} pairs</b>.</>
    :rule==='exact'
    ?<>A pointless save can leave the right text behind. In <b>{stats.exact_despite_write_on_good} of Sunlight’s {stats.exact} passes</b>, it tried to write on the good copy.</>
    :<>With examples, the AI passed <b>{models.prompt.all.restrained}</b> pairs. Sunlight passed <b>{stats.restrained}</b>. {group==='720-brief'?'Giving examples did better on this rule. The uncertainty interval includes a tie.':'We counted write attempts even if nothing changed.'}</>
  const by=models.ckpt.by_history
  const delta=(x:number)=>(x>0?'+':'')+(x*100).toFixed(1).replace('-','−')
  return <section className="pair-scores" id="pairs" aria-labelledby="pair-title">
    <div className="pair-caption">
      <h3 id="pair-title">What counts <br/>as right?</h3>
      <p>Each pair has one file to fix and one to leave alone. With this rule, Sunlight passed <b>{stats[rule]} of 120</b> pairs. The original passed <b>{models.base.all[rule]}</b>.</p>
      <p>We compared Sunlight with the original AI and with the same AI given two worked examples. Each black mark is a pass. Try changing the rule.</p>
      <div role="group" className="rule-list" aria-label="How to score a pair">
        {(Object.keys(rules) as Rule[]).map(k=><button key={k} aria-pressed={rule===k}
          onClick={()=>score(k)}>
          <i aria-hidden="true"/><span><b>{rules[k][0]}</b>{rules[k][1]}</span>
        </button>)}
      </div>
      <p className="small-outcomes" role="status">Original <b>{models.base.all[rule]}</b> · Examples <b>{models.prompt.all[rule]}</b> · Sunlight <b>{stats[rule]}</b></p>
      <p className="pair-foot">The first rule came before the new test. We added the other two after seeing the results.</p>
    </div>
    <div className="pair-figure">
      <div role="group" className="which-test" aria-label="Choose the paired test">
        {(Object.keys(groups) as Group[]).map(g=><button key={g} aria-pressed={group===g} onClick={()=>select(g)}>{groups[g].name}</button>)}
      </div>
      <p className="sample-info" role="status">{groups[group].text}</p>
      <div className="pair-tracks">
        {versions.map(v=><div key={v} className="p-track">
          <div className="p-key"><span>{modelName[v]}</span><span><strong>{models[v].all[rule]}</strong> / 120</span></div>
          <div className="p-strip" aria-hidden="true">{models[v].marks[rule].split('').map((flag,i)=>
            <i key={i} className={(flag==='1'?'yes ':'')+(i===position?'here':'')}/>)}</div>
        </div>)}
        <input type="range" min={0} max={119} value={position} onChange={e=>point(+e.target.value)}
          aria-label="Inspect one pair" aria-valuetext={`Pair ${position+1} of 120`}/>
      </div>
      <div className="pair-nav">
        <button aria-label="Previous pair" onClick={()=>go(-1)}><Icon name="left"/></button>
        <button onClick={()=>expand(!open)} aria-expanded={open}>{open?'Close':'Read'} pair {position+1} <Icon name={open?'minus':'plus'}/></button>
        <button aria-label="Next pair" onClick={()=>go(1)}><Icon name="arrow"/></button>
      </div>
      <div role="status">
        <p className="pair-note">{note}</p>
        <p className="pair-small">Training vs. two examples · {delta(change.change)} percentage points. The 95% interval runs from {delta(low)} to {delta(high)}.</p>
      </div>
    </div>
    {open&&<OpenPair group={group} position={position} rule={rule}/>}
    <details className="old-edits" id="history" onToggle={e=>showPast(e.currentTarget.open)}>
      <summary>Did the old edits matter? <Icon name="plus" size={22}/></summary>
      <p>With the rule above, Sunlight passed <b>{by.correct[rule]} of 60</b> pairs when the previous edit looked complete and <b>{by.broken[rule]} of 60</b> when it looked incomplete. Those groups had different tasks. So we ran a separate test that changed the earlier edit on the very same task.</p>
      {showHistory&&<History/>}
    </details>
    <Payments/>
  </section>
}
