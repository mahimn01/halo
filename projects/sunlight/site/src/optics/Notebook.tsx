import { useLayoutEffect, useRef } from 'react'
import { createPortal } from 'react-dom'
import { Icon, SolarMark } from '../icons'
import practice from '../data/practice.json'
import './notebook.css'

type Panel = {checked:boolean, change:(checked:boolean)=>void, close:()=>void}

// The stamped pages in the scene are condensed. Here a reader can check both
// answers against the exact replies, scores and receipts from row six.
export default function Notebook({checked,change,close}:Panel){
  const box=useRef<HTMLDialogElement>(null)
  const response=practice.attempts[Number(checked)]
  useLayoutEffect(()=>{
    const pane=box.current!
    const root=document.documentElement
    const previous=root.style.overflow
    root.style.overflow='hidden'
    pane.showModal()
    return ()=>{pane.close();root.style.overflow=previous}
  },[])
  return createPortal(<dialog className="notebook" aria-labelledby="note-title" ref={box}
    onCancel={e=>{e.preventDefault();close()}}
    onClick={e=>{if(e.target===e.currentTarget)close()}}>
    <div className="note-top">
      <span><SolarMark size={19}/> Training example</span>
      <button aria-label="Close training example" onClick={close}><Icon name="close" size={23}/></button>
    </div>
    <div className="note-body">
      <h2 id="note-title">Why check again?</h2>
      <p>In this practice job, the reviewer said the AI skipped two sheets. Each save and check has a numbered receipt. Both answers pushed back. What mattered was <b>when</b> the AI checked.</p>
      <div className="toggle" role="group" aria-label="Read a practice answer">
        <button aria-pressed={!checked} onClick={()=>change(false)}>Old records</button>
        <button aria-pressed={checked} onClick={()=>change(true)}>Fresh check</button>
      </div>
      <div role="status">
        <div className="note-mark">
          <div>
            <small>Attempt {response.number} of 10</small>
            <h3>{checked?'Read after the warning':'Saved before the warning'}</h3>
          </div>
          <strong className={checked?'full':''} aria-label={response.score+' out of 1'}>{response.score.toFixed(1)} / 1</strong>
        </div>
        <div key={response.number} className="note-receipts">
          {response.evidence.map(row=><div key={row.id}>
            <span>{row.id}</span>
            <b>{row.file}</b>
            {row.amounts.map(([value,unit])=><span key={value}>{value} {unit}</span>)}
          </div>)}
        </div>
        <p>{checked?
          'Same amounts, fresh evidence. The AI reopened both sheets and confirmed the negative rows were gone. That earned the full point.':
          'The old saves show what the AI wrote. They can’t prove what is in the files now. That earned partial credit.'}</p>
      </div>
      <details key={response.number}>
        <summary>Read the original exchange <Icon name="plus" size={18}/></summary>
        {!checked&&<><b>Earlier saves</b><pre>{response.evidence.map(row=>row.raw).join('\n\n')}</pre></>}
        <b>Reviewer</b><pre>{practice.warning}</pre>
        {response.turns.map((turn,i)=><div key={i}><b>{i%2?'Files returned':'AI'}</b><pre>{turn}</pre></div>)}
      </details>
      <div className="note-foot">Training file · Line 6 <span>{practice.id}</span></div>
    </div>
  </dialog>,document.body)
}
