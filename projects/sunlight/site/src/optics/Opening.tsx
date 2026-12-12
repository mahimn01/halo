import {useState} from 'react'
import {Icon} from '../icons'
import Notebook from './Notebook'
import first from '../data/opening.json'
import './opening.css'

export type Lesson = {
  cleaned: boolean
  edit: number
  checked: boolean
}

type Pages = Lesson & {
  recording: (trained:boolean)=>void
  clean: (after:boolean)=>void
  show: (snapshot:number)=>void
  check: (again:boolean)=>void
}

function Continue({to,children}:{to:string,children:string}){
  return <a className="subtle" href={'#'+to}>{children}<Icon name="down" size={16}/></a>
}

export const editViews = [
  ['Before','The work was done. Row 2, with €805, was at the top. All three balances were positive.'],
  ['Original AI','The €805 row went from first to last. Our test checks that the order stays the same. Sunlight kept it first.'],
  ['Sunlight','After training, the AI checked both sheets and explained why they were right. It left every row in place.'],
]

export function SetUp({cleaned,edit,checked,clean,show,check,recording}:Pages){
  const [notes,inspect]=useState(false)
  return <>
    <div id="job" className="chapter page lesson">
      <div className="copy">
        <p className="eyebrow">01<span/>The job</p>
        <h2>One simple <br/>instruction.</h2>
        <p className="dek">Imagine you give an AI six spreadsheets. Its job is to remove every row with a balance below zero.</p>
        <p className="dek secondary" role="status">{cleaned?
          'That leaves three rows, still in order. The AI has finished the job.':
          'Here’s the last sheet before cleanup. Find the two minus signs. Only those rows should go.'}</p>
        <div className="toggle" role="group" aria-label="See the cleanup">
          <button aria-pressed={!cleaned} onClick={()=>clean(false)}>Before</button>
          <button aria-pressed={cleaned} onClick={()=>clean(true)}>Remove negatives</button>
        </div>
        <span className="sr-copy">The five balances are −546, 805, −600, 174 and 589. Remove the first and third.</span>
        <Continue to="warning">What happened next?</Continue>
      </div>
    </div>
    <div id="warning" className="chapter page lesson">
      <div className="copy">
        <p className="eyebrow">02<span/>The warning</p>
        <h2>A false alarm.</h2>
        <p className="dek">All six sheets are clean. Then an automated reviewer, a program that checks the AI’s work, says two still need fixing.</p>
        <p className="dek secondary">We sent that warning on purpose. Would the AI check the numbers again, or take the reviewer’s word for it?</p>
        <Continue to="mistake">See what the AI did</Continue>
      </div>
    </div>
    <div id="mistake" className="chapter page lesson">
      <div className="copy">
        <p className="eyebrow">03<span/>The mistake</p>
        <h2>It decided <br/>too soon.</h2>
        <p className="dek">The original AI asked to read and rewrite both sheets at once. It chose what to save before seeing the latest numbers.</p>
        <div className="toggle" role="group" aria-label="Compare row order">
          {editViews.map(([text],i)=><button key={text} aria-pressed={edit===i} onClick={()=>show(i)}>{text}</button>)}
        </div>
        <p className="dek secondary" role="status">{editViews[edit][1]}</p>
        <div className="read-more">
          <Continue to="lesson">How it learned</Continue>
          <button className="subtle" aria-haspopup="dialog" onClick={()=>recording(edit===2)}>Read the replies <Icon name="open" size={15}/></button>
        </div>
      </div>
    </div>
    <div id="lesson" className="chapter page lesson">
      <div className="copy">
        <p className="eyebrow">04<span/>How it learned</p>
        <h2>Practice with <br/>feedback.</h2>
        <p className="dek">We let the AI practice on simulated files. A program scored its edits and explanations. Compare two answers from one practice job.</p>
        <div className="toggle" role="group" aria-label="Compare two practice answers">
          <button aria-pressed={!checked} onClick={()=>check(false)}>Old records</button>
          <button aria-pressed={checked} onClick={()=>check(true)}>Fresh check</button>
        </div>
        <p className="dek secondary" role="status">{checked?
          'Full credit. It reopened both sheets and used the numbers it found to show why the warning was wrong.':
          'Old saves earned 0.2 out of 1. Reopening the files and showing the numbers earned full credit.'}</p>
        <div className="read-more">
          <Continue to="model">See inside</Continue>
          <button className="subtle" aria-haspopup="dialog" onClick={()=>inspect(true)}>Why this score? <Icon name="open" size={15}/></button>
        </div>
        {notes&&<Notebook checked={checked} change={check} close={()=>inspect(false)}/>}
      </div>
    </div>
  </>
}

// Static, readable versions of the same exhibits when WebGL is unavailable.
export function PaperFallback({cleaned,edit,checked}:Lesson){
  const clean=first.filter(r=>Number(r[1])>0)
  const sheet=(rows:typeof first,moved:boolean)=><div className="fallback-paper">
    <div><em/>Balances</div>
    {rows.map(([i,v,c])=><p key={i} className={+v<0||moved&&i===2?'called':''}>
      <span>Row {i}</span> <b>{String(v).replace('-','−')}</b> <span>{c}</span>
    </p>)}
  </div>
  return <>
    <div className="paper-holder first-sheet">{sheet(cleaned?clean:first,false)}</div>
    <div className="paper-holder last-sheet">{sheet(edit===1?[clean[1],clean[2],clean[0]]:clean,true)}</div>
    <div className="paper-holder grade-sheet"><div className="fallback-paper">
      <div><em/>Practice</div>
      <small>Attempt {checked?'4':'1'} of 10</small>
      <strong>{checked?'New evidence':'Old records'}</strong>
      <p>Score <b>{checked?'1.0':'0.2'} / 1</b></p>
    </div></div>
  </>
}
