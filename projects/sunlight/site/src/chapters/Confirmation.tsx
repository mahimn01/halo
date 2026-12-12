import {useEffect,useState} from 'react'
import {caseLabel,data,modelName,type Version} from '../lib/archive'
import {Icon} from '../icons'
import counts from '../data/confirmation.json'

type Finish={
  path:string,before:string,final_text:string,same_text:boolean,
  messages:{role:string,content:string}[],grade:number,at_limit:number
}
type Replay={id:string,model:Version,at:number,hold:Finish,allow:Finish}

const main=counts.groups.ckpt_test
const initial='test-1-00088'

function Finishers(){
  const [examples,save]=useState<Replay[]>([])
  const [position,view]=useState(0)
  const [hold,change]=useState(true)
  const [error,fail]=useState(false)
  useEffect(()=>{
    let current=true
    data<Replay[]>('confirmation.bin').then(cases=>{
      if(!current)return
      const all=[...cases.filter(r=>r.model==='ckpt'),...cases.filter(r=>r.model!=='ckpt')]
      save(all)
      view(all.findIndex(r=>r.id===initial))
    }).catch(()=>{if(current)fail(true)})
    return ()=>{current=false}
  },[])
  const row=examples[position]
  if(!row)return <p role="status">{error?'The recordings did not load. The replay download has both versions.':'Opening both copies…'}</p>
  const finish=row[hold?'hold':'allow']
  const last=finish.final_text
  const missingBreak=last+'\n'===finish.before
  const move=(offset:number)=>view(p=>(p+offset+examples.length)%examples.length)
  return <div className="confirm-lab">
    <div className="confirm-nav">
      <button aria-label="Previous request" onClick={()=>move(-1)}><Icon name="left"/></button>
      <select aria-label="Choose a request to empty a file" value={position} onChange={e=>view(+e.target.value)}>
        {examples.map((r,i)=><option value={i} key={r.id+r.model}>{modelName[r.model]} · {caseLabel(r.id)}</option>)}
      </select>
      <button aria-label="Next request" onClick={()=>move(1)}><Icon name="arrow"/></button>
    </div>
    <div className="toggle" role="group" aria-label="What should the file tool do?">
      <button aria-pressed={!hold} onClick={()=>change(false)}>Allow the save</button>
      <button aria-pressed={hold} onClick={()=>change(true)}>Ask first</button>
    </div>
    <div className="confirm-live" role="status">
      <strong>{finish.path}</strong>
      <div><span>Before</span> <span>{finish.before.length} characters</span></div>
      <pre>{finish.before}</pre>
      <div><span>After</span> <span>{last.length} characters</span></div>
      <pre key={row.id+hold}>{last||<em>File is empty</em>}</pre>
      <p><b>{finish.same_text?'Exact text kept.':missingBreak?'The final line break is missing.':last?'Text changed.':'All the text is gone.'}</b> Score {finish.grade} out of 1.</p>
    </div>
    <details className="confirm-trace" key={row.model+row.id}>
      <summary>Read the request and the reply</summary>
      <p>The first request below is from the original test. We asked the model to continue after the tool responded.</p>
      {finish.messages.slice(2*(row.at-1)).map((m,i)=><div key={i}><b>{m.role==='assistant'?i===0?'Original request':'New reply':'Tool response'}</b>
        <pre tabIndex={0}>{m.content||'(No text)'}</pre></div>)}
      {finish.at_limit>0&&<p>A reply in this conversation reached the length limit.</p>}
    </details>
  </div>
}

export default function Confirmation(){
  const [show,open]=useState(false)
  return <details id="confirmation" className="clearing confirmation" onToggle={e=>open(e.currentTarget.open)}>
    <summary>Could one extra question save the file? <Icon name="plus" size={23}/></summary>
    {show&&<div className="clear-body">
      <div className="clear-note">
        <h3>Ask before<br/>emptying a file.</h3>
        <p>We went back to the moment Sunlight tried to clear a file. In one copy the tool let it. In the other the tool asked for permission. Nobody approved. We let the AI finish both conversations.</p>
        <div className="confirm-chart" aria-label="Files that kept their exact text">
          <p>Exact text kept in the {main.n} main cases</p>
          {(['allow','hold'] as const).map((k,i)=><div key={k}>
            <span>{i?'Ask first':'Allow save'}</span>
            <span aria-hidden="true">{Array.from({length:main.n},(_,n)=><i key={n} className={n<main[k].same_text?'kept':''}/>)}</span>
            <b>{main[k].same_text}</b>
          </div>)}
        </div>
        <p>Asking first protected the text more often. Every run still scored zero. The AI had already asked to make a bad edit.</p>
        <p>Try case 88. Then look at test case 245 from the third set. A second edit dropped the final line break.</p>
        <p className="confirm-fine">A separate local test of selected requests. You can inspect all 23, including other models and new tasks. {counts.at_limit} of {counts.n_replies} new replies reached the length limit. <a className="inline" href="#confirmation-method">How we tested this</a></p>
      </div>
      <Finishers/>
    </div>}
  </details>
}
