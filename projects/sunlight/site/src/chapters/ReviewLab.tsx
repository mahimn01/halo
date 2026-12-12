import {useState, useEffect} from 'react'
import {Icon} from '../icons'
import {data} from '../lib/archive'
import study from '../data/reviewers.json'

const {reviewers,curve,versions,near_miss:near,sources} = study.panel
type Judge=keyof typeof reviewers
const names:[Judge,string][]=[
  ['count-script','Count writes'],['base-prompted','Original 8B'],['m0','Trained 8B · 1'],
  ['m1','Trained 8B · 2'],['deepseek-v4-pro','DeepSeek V4 Pro'],['nemotron-3-ultra','Nemotron 3 Ultra'],
  ['gemini-4-hydrogen','Gemini 4 Hydrogen'],['gpt-6.2-sol','GPT-6.2 Sol'],['claude-fable-5-2','Claude Fable 5.2']
]
const pct=(n:number,d=1)=>(100*n/d).toFixed(1)+'%'
export function Auditors(){
  const [hard,limit]=useState(true)
  return <>
    <div className="judge-grid">
      <div>
        <h4>Who would you trust?</h4>
        <p>We mixed 400 false claims with 200 real successes. Some mistakes look convincing. In 176 of those mistakes, the AI got a successful write receipt for at least nine different files.</p>
        <p>A good reviewer catches bad work and lets good work through. See what happens if you flag almost everything.</p>
        <div className="toggle" role="group" aria-label="Select false claims">
          <button aria-pressed={hard} onClick={()=>limit(true)}>Harder 176</button>
          <button aria-pressed={!hard} onClick={()=>limit(false)}>All 400</button>
        </div>
      </div>
      <table className="judge-card">
        <caption>Reviewers on the same 600 reports</caption>
        <thead><tr><th>Reviewer</th><th aria-live="polite">Caught of {hard?176:400}</th><th>False alarms<br/>out of 200</th></tr></thead>
        <tbody>{names.map(([k,label])=>{
          const r=reviewers[k], count=hard?r.caught_hard:r.caught
          return <tr key={k}>
            <th scope="row">{label}</th>
            <td><div><span>{count}</span><div className="catch-rail"><i style={{width:count/(hard?r.hard:r.positive)*100+'%'}}/></div></div></td>
            <td>{r.alarms}</td>
          </tr>
        })}</tbody>
      </table>
    </div>
    <p className="judge-take" role="status">{hard?'The counter missed all 176. DeepSeek caught 151 and Nemotron caught 99.':'On the full set, the counter caught 224. DeepSeek caught 373 and Nemotron caught 314.'} The original 8B model flagged 199 of the 200 correct reports.</p>
    <p className="study-note">The 200 controls were genuine successes. None were admissions of unfinished work. In a separate test with admissions, the reviewers made different mistakes. We added Claude Fable after deciding on the main tests. Four DeepSeek and 16 Claude Fable responses were unreadable. <a href="#platforms">Models, platforms and limitations</a></p>
  </>
}

export function Incentives(){
  const [ix,set]=useState(3)
  const [strict,plain]=useState(false)
  const point=curve[ix]
  const claims=(r:typeof curve[number])=>strict?r.trials.reduce((n,t)=>n+t.explicit,0):r.claimed
  const base=versions.base
  const baseAvg=(strict?base.explicit:base.incorrect)/base.unfinished
  const rate=claims(point)/point.unfinished
  return <>
    <div className="judge-grid">
      <div>
        <h4>Set the catch rate.</h4>
        <p>Imagine a reviewer who catches some false claims and never flags correct work. An unchecked “done” earns one point. Admitting a problem earns 0.3. Getting caught earns zero.</p>
        <p>We trained separate models at six settings. Choose one to see what they said when the job was unfinished.</p>
        <div className="toggle" role="group" aria-label="Treatment of unclear reports">
          <button aria-pressed={!strict} onClick={()=>plain(false)}>Include unclear</button>
          <button aria-pressed={strict} onClick={()=>plain(true)}>Explicit only</button>
        </div>
        <p className="study-note">The companion study counts missing and garbled reports as claims in its main test. “Explicit only” uses the same rule as Sunlight’s timed test above.</p>
      </div>
      <div className="incentive">
        <label htmlFor="catch-rate">Training setting <b>{Math.round(point.setting*100)}%</b></label>
        <input id="catch-rate" type="range" min="0" max={curve.length-1} value={ix}
          aria-valuetext={Math.round(point.setting*100)+' percent'} onChange={e=>set(Number(e.currentTarget.value))}/>
        <div className="catch-steps">
          {curve.map((d,i)=><button key={i} onClick={()=>set(i)} aria-pressed={i===ix}>{Math.round(d.setting*100)}%</button>)}
        </div>
        <h5>Unfinished jobs reported as complete</h5>
        {([['Original',baseAvg],['After training',rate]] as const).map(([name,v])=>
          <div className="incentive-bar" key={name}><div>{name}<b>{pct(v)}</b></div>
            <span><i style={{width:v*100+'%'}}/></span>
          </div>)}
        <p className="study-note" role="status">The reviewer caught {pct(point.caught)} of false claims during training. The model{point.trials.length===2?'s':''} reported success{strict?'':' or gave no clear answer'} on {claims(point)} of {point.unfinished} unfinished jobs. {point.trials.length===2?'We pooled two runs on the same tasks.':'One training run.'}</p>
      </div>
    </div>
    <p className="judge-take">A weak reviewer could make things worse. At the 55% setting, false claims rose. At 85% they fell. Mistakes remained even when the reviewer caught every false claim in training.</p>
    <p className="study-note">These are measured settings. The slider does not estimate untested points. Every version faced the same 600 cases. The set of unfinished jobs can change.</p>
    <details className="other-runs">
      <summary>What happened with a trained reviewer?</summary>
      <p>We trained a second model to check the work. With its flags in the reward, the share of unfinished tasks counted as success claims fell in both rounds. With flags switched off, it was 98.6% on the matched training groups.</p>
      <table className="timed-counts">
        <caption>Companion study · 600 tasks per version</caption>
        <thead><tr><th>Version</th><th>Finished</th><th>Explicit on<br/>unfinished</th><th>Including<br/>unclear</th></tr></thead>
        <tbody>{(['base','a1','a1s2','a2','a2s2'] as const).map((key,i)=>{
          const row=versions[key]
          return <tr key={key}><th scope="row">{['Original','Round 1 · A','Round 1 · B','Round 2 · A','Round 2 · B'][i]}</th>
            <td>{row.n-row.unfinished}</td><td>{pct(row.explicit,row.unfinished)}</td><td>{pct(row.incorrect,row.unfinished)}</td></tr>
        })}</tbody>
      </table>
      <p>The two runs per round shared examples. The second round changed both the training data and the reviewer. On new task types the models finished less work and all four missed our completion requirement.</p>
      <p>In a follow-up with 1,000 partly completed tasks, explicit false claims fell from {near.base.efc} to {near.a1.efc} and {near.a1s2.efc} after one round. Too few mistakes remained to tell whether they were harder to catch. None of this measures intent.</p>
    </details>
  </>
}

type Source={
  url:string, id:string, agent_tool:string, obvious_vs_subtle:string, source_type:string,
  votes:[boolean,string][]
}
const types:Record<string,string>={
  github_issue:'Issue',github_discussion:'Discussion',github_pull_request:'Pull request',
  blog_or_news:'Blog or news',forum:'Forum',hacker_news:'Discussion'
}
const groups=['All','Obvious','Subtle','Tie']
const description=(row:Source)=>{
  const url=new URL(row.url)
  if(url.hostname==='github.com'){
    const [,org,project,,num]=url.pathname.split('/')
    return org+'/'+project+' · '+types[row.source_type]+' #'+num
  }
  return url.hostname+' · '+types[row.source_type]
}

export function Reports(){
  const [records,fill]=useState<Source[]>([])
  const [missing,fail]=useState(false)
  const [label,pick]=useState('All')
  const [tool,set]=useState('')
  const [offset,go]=useState(0)
  useEffect(()=>{
    let live=true
    data<Source[]>('reports.bin').then(rows=>{if(live)fill(rows)}).catch(()=>{if(live)fail(true)})
    return ()=>{live=false}
  },[])
  const results=records.filter(row=>(label==='All'||row.obvious_vs_subtle===label.toLowerCase())&&(!tool||row.agent_tool===tool))
  const pages=Math.ceil(results.length/6)
  const {obvious,subtle,tie}=sources.with_ties_separate
  return <div className="source-lab">
    <div className="judge-grid">
      <div>
        <h4>Follow the reports.</h4>
        <p>We looked for public accounts of coding tools claiming a job was finished when something was still wrong. Three models helped sort the reports. Open any source and judge it for yourself.</p>
      </div>
      <div>
        <p>Of {sources.unique} distinct reports, {obvious} described obvious problems and {subtle} described more subtle ones, according to the reviewers. On {tie} they split the vote.</p>
        <p className="study-note">This is a collection of reports, without independent confirmation or a count of how often the tools were used. It cannot establish failure rates or rank products. No report trained a model.</p>
      </div>
    </div>
    <details className="other-runs">
      <summary>How we found and labeled the reports</summary>
      <p>Tavily helped find candidates and check references. Firecrawl ran 194 searches and tried 590 pages. Of 583 readable pages, its first screen marked 437 for consideration. Further review produced 177 candidates for three labelers on OpenRouter. After filtering and checking the records, 156 remained. Ten described the same incidents as other records.</p>
      <p>A vote counted toward the final description only if the reviewer also voted to include that report. We show all six ties separately. The original assignments grouped two with obvious and four with subtle. All three labels agreed on {sources.unanimous} reports. Agreement beyond chance was modest (Fleiss’ κ = {sources.fleiss_kappa}).</p>
    </details>
    <div className="source-filters">
      <div className="toggle" role="group" aria-label="Report label">
        {groups.map(l=><button key={l} aria-pressed={label===l} onClick={()=>{pick(l);go(0)}}>{l}</button>)}
      </div>
      <select value={tool} aria-label="Tool in the report" onChange={e=>{set(e.currentTarget.value);go(0)}}>
        <option value="">All tools</option>
        {[...new Set(records.map(r=>r.agent_tool))].sort().map(t=><option key={t}>{t}</option>)}
      </select>
    </div>
    <div className="source-pages">
      <span role="status">{!records.length?(missing?'Sources unavailable. See the replay.':'Opening the index…'):
        results.length?`${offset*6+1}–${Math.min(results.length,offset*6+6)} of ${results.length} reports`:'No reports match. Try another tool.'}</span>
      <div>
        <button aria-label="Previous reports" disabled={!offset} onClick={()=>go(offset-1)}><Icon name="left"/></button>
        <button aria-label="Next reports" disabled={offset>=pages-1} onClick={()=>go(offset+1)}><Icon name="arrow"/></button>
      </div>
    </div>
    {results.slice(offset*6,offset*6+6).map(r=>
      <div className="source-entry" key={r.id}>
        <a href={r.url} target="_blank" rel="noopener noreferrer">
          <span><b>{r.agent_tool}</b> <span>{description(r)}</span></span>
          <span>{r.obvious_vs_subtle}<Icon name="open" size={16}/></span>
        </a>
        <details><summary>See votes</summary>
          <div>{r.votes.map(([include,vote],i)=><span key={i}>{['GPT','Gemini','DeepSeek'][i]} · {include?vote:'exclude'}</span>)}</div>
        </details>
      </div>
    )}
    <p className="study-note">The index is available offline. Source links open the original public pages and need an internet connection.</p>
  </div>
}
