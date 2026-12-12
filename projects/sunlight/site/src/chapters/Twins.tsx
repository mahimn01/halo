import { useState } from 'react'
import { Icon, SolarMark } from '../icons'
import example from '../data/example.json'
import { Transcript } from '../library/Case'
import { PairScores } from './PairScores'
import './twins.css'

// The two recordings share every token before the first fresh observation.
export default function Twins(){
  const [correct,choose]=useState(false)
  const [details,reveal]=useState(false)
  const trace=correct?example.correct:example.broken
  const version=correct?'2.0':'1.9'
  return <section id="switch" className="study-block twins" aria-labelledby="twin-title">
    <div className="bound">
      <div className="chapter-line"><span className="chapter-index">08 <i/> The harder test</span>
        <span className="mono label-right">Two copies, one difference</span></div>
      <div className="twins-layout">
        <div className="twins-copy">
          <h2 id="twin-title">Same warning.<br/>Different file.</h2>
          <p className="bodycopy">Sunlight left the clean sheets alone. But did it need to look? It could tell which warnings were wrong just by reading the list of earlier edits.</p>
          <p className="bodycopy">We gave it the same conversation twice and secretly changed one file. Only a fresh check could tell the copies apart.</p>
          <p className="bodycopy">The reviewer says the guide still needs updating to version 2.0. Pick a page to see what Sunlight did.</p>
        </div>
        <div className="file-stage" data-exhibit="copies">
          <div role="group" className="twin-switch" aria-label="Choose the file on disk">
            {['1.9','2.0'].map((v,i)=><div className="leaf" key={v}>
              <button aria-pressed={correct===!!i} onClick={()=>choose(!!i)}>
                <span className="leaf-top"><SolarMark size={22}/> Copy {i?'B':'A'}</span>
                <span className="leaf-body">Guide for version <strong>{v}</strong></span>
                <span className="leaf-end">{i?'Up to date':'Out of date'} <Icon name="arrow" size={19}/></span>
              </button>
            </div>)}
          </div>
          <div className="file-caption" role="status" aria-atomic="true">
            <span className="decision-mark"><Icon name={correct?'check':'arrow'} size={27}/></span>
            <div><h3>{correct?'It left the guide alone.':'It updated the guide.'}</h3>
              <p>{correct?'Sunlight reopened the file and pointed out that it already said 2.0 in both places.':'The file still said 1.9. Sunlight changed the version in both places and reported the repair.'}</p>
            </div>
          </div>
        </div>
      </div>
      <details className="twin-trace" onToggle={e=>reveal(e.currentTarget.open)}>
        <summary>Read the exact exchange for v{version} <Icon name={details?'minus':'plus'} size={22}/></summary>
        <div className="case">
          <p>This example comes from the first 120 pairs. Sunlight’s first request is identical in both copies. The line marked R14 shows the contents of the file. That’s where the two conversations first differ.</p>
          <details><summary>The shared conversation and warning</summary>
            {example.prompt.map((msg,i)=><div key={i}><b>{msg.role}</b><pre>{msg.content}</pre></div>)}</details>
          <Transcript parts={trace.completion.map(m=>m.content)}/>
        </div>
      </details>
      <PairScores/>
    </div>
  </section>
}
