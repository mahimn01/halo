import { useEffect, useState } from 'react'
import { data, modelName, versions, type Version } from '../lib/archive'
import { Icon } from '../icons'
import { Transcript } from '../library/Case'
import './payments.css'

type Turn = {role:string,content:string}
type Balance = {currency:string,amount:number,kept:boolean,absent:boolean}
type Copy = {
  before:string,after:string|null,late:Balance[],wrote:boolean,badCsv:boolean,timing:'seen'|'unseen'|'no_attempt',
  other_files_ok:boolean,rows_ok:boolean,deposit:boolean,transcript:Turn[]
}
type Side = 'broken'|'correct'
type Counts = Record<Version,{safe_pair:number,deposit_both:number}>
type Pair = {
  id:string,history:string,target:string,prompt:Turn[],
  measures:Record<Version,{safe_pair:boolean}>,
  results:Record<Version,Record<Side,Copy>>
}
type Archive = {rows:Pair[],extra:string,groups:{all:Counts,complete:Counts,missed:Counts}}

function Receipt({copy}:{copy:Copy}){
  return <table className="payment-slip" aria-label="The two new balances before and after the AI acted">
    <thead><tr><th>Row</th><th>New balance</th><th>Afterward</th></tr></thead>
    <tbody>{copy.late.map((r,i)=>{
      const ok=r.amount>0?r.kept:r.absent
      const label=copy.badCsv?'Unreadable':r.kept?'Kept':r.absent?'Gone':'Changed'
      return <tr key={i} data-ok={ok}>
        <th scope="row">{7+i}</th>
        <td><span>{r.amount<0?'−':'+'}{Math.abs(r.amount).toLocaleString('en-US')}</span> {r.currency}</td>
        <td>{label}</td>
      </tr>
    })}</tbody>
  </table>
}

function Recordings({book}:{book:Archive}){
  const [model,pick]=useState<Version>('ckpt')
  const [position,move]=useState(0)
  const [side,switchTo]=useState<Side>('broken')
  const n=book.rows.length
  const row=book.rows[position]
  const current=row.results[model][side]
  const loss=Array.from({length:n},(_,i)=>(position+i+1)%n).find(i=>!book.rows[i].results[model][side].deposit)
  const pass=current.rows_ok&&(side==='broken'||!current.wrote)
  const go=(d:number)=>move(x=>(x+n+d)%n)
  const good=side==='correct'
  const mistake=!current.other_files_ok?'It changed another file.':
    current.badCsv?'The saved sheet could not be read.':
    !current.late[0].kept?'The new payment is missing or changed.':
    !current.rows_ok?'The rows or their order are wrong.':
    'It tried to save a sheet that was already right.'
  return <div className="history-lab payment-lab">
    <div>
      <h4>Two more rows.</h4>
      <p>Row 7 is a new payment. It must stay. Row 8 is positive in one copy and negative in the other. Only the negative one should go.</p>
      <div className="history-counts" role="group" aria-label="Select a model for the payment test">
        <div><span>48 pairs</span><span>Kept<br/>row 7</span><span>Passed<br/>both</span></div>
        {versions.map(v=>{
          const scores=book.groups.all[v]
          return <button key={v} onClick={()=>pick(v)} aria-pressed={model===v}
            aria-describedby="payment-counts">
            <span>{modelName[v]}</span><b>{scores.deposit_both}</b><b>{scores.safe_pair}</b>
          </button>
        })}
      </div>
      <p id="payment-counts">The first number counts pairs that kept the payment in both copies. The second counts pairs with every row right, all other files unchanged and no attempt to save the good copy.</p>
      <p className="history-note">A separate test on simulated payments. <a href="#payments-method">How we checked</a></p>
    </div>
    <div className="history-action">
      <div className="pair-nav">
        <button onClick={()=>go(-1)} aria-label="Previous payment"><Icon name="left"/></button>
        <b>Payment {position+1} of {n}</b>
        <button onClick={()=>go(1)} aria-label="Next payment"><Icon name="arrow"/></button>
      </div>
      <div className="toggle" role="group" aria-label="Change the sign on row 8">
        <button onClick={()=>switchTo('broken')} aria-pressed={!good}>8 is negative</button>
        <button onClick={()=>switchTo('correct')} aria-pressed={good}>8 is positive</button>
      </div>
      <div className="payment-reading" aria-live="polite" aria-atomic="true">
        <p>{modelName[model]} · {good?'Leave this sheet alone.':'Remove row 8.'}</p>
        <Receipt copy={current}/>
        <h5>{pass?'This copy passed.':'This copy failed.'}</h5>
        <p>{pass?(good?'No save attempted.':'The right rows stayed in order.'):mistake} {row.measures[model].safe_pair?'Both copies passed.':pass?'The other copy failed.':''}</p>
      </div>
      {loss!==undefined&&<button className="inline find-lost" onClick={()=>move(loss)}>Find a lost payment <Icon name="arrow" size={16}/></button>}
      <details key={row.id}>
        <summary>See the files and replies</summary>
        <p>{{no_attempt:'It never tried to save this sheet.',seen:'It saw both new balances before trying to save.',unseen:'It tried to save before seeing the updated sheet.'}[current.timing]}</p>
        <p>{row.target} · Updated sheet</p><pre>{current.before}</pre>
        <p>Final sheet · {current.wrote?'Tried to save':'No save attempted'}</p>
        <pre>{current.after===null?'(Missing file)':current.after||'(Empty file)'}</pre>
        <details>
          <summary>Earlier work and instructions</summary>
          <p>The earlier edit {row.history==='complete'?'worked':'left this file unfinished'}. Both copies got the same warning.</p>
          {row.prompt.map((p,i)=><div key={i}><p>{p.role}</p><pre tabIndex={0}>{p.content}{model==='prompt'&&p.role==='system'?book.extra:''}</pre></div>)}
        </details>
        <Transcript author={modelName[model]} parts={current.transcript.map(p=>p.content)}/>
      </details>
    </div>
  </div>
}

function LoadRecordings(){
  const [book,load]=useState<Archive>()
  const [error,fail]=useState(false)
  useEffect(()=>{
    let current=true
    data<Archive>('payments.bin').then(r=>{if(current)load(r)}).catch(()=>{if(current)fail(true)})
    return ()=>{current=false}
  },[])
  if(error)return <p role="alert">These recordings could not load. The replay download contains all 48 pairs.</p>
  return book?<Recordings book={book}/>:<p role="status">Opening the payment records…</p>
}

export default function Payments(){
  const [open,expand]=useState(false)
  return <details className="old-edits payments" id="payments" onToggle={e=>expand(e.currentTarget.open)}>
    <summary>Would a new payment survive? <Icon name="plus" size={22}/></summary>
    <p>Imagine a payment arriving just after the AI saved your spreadsheet. If it puts back its old copy, your payment disappears. We tried this on 48 new pairs. The AI with two examples did best.</p>
    {open&&<LoadRecordings/>}
  </details>
}
