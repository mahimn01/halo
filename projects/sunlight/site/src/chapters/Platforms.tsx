import { useLayoutEffect, useState, type ReactNode } from 'react'
import study from '../data/study.json'
import meter from '../data/meter.json'

const teams = [
  { name:'Mistral', tag:'Post-training', link:'training.json', label:'Training audit' },
  { name:'Modal', tag:'Best use · Reproduction', link:'modal.json', label:'Run records and costs' },
  { name:'White Circle', tag:'Best use · Evaluation only', link:'white-circle.json', label:'Policies and decisions' },
  { name:'OpenRouter', tag:'Best use · Prompt and reviewer comparison', link:'openrouter.json', label:'Pilot, reviewer sample and labels' },
  { name:'Nebius', tag:'Best use · Token Factory and Tavily', link:'nebius.json', label:'DeepSeek results and discovery records' },
  { name:'Firecrawl', tag:'Best use · Public reports', link:'firecrawl.json', label:'Source index and votes' },
  { name:'Baseten', tag:'Best use · Reviewer comparison', link:'baseten.json', label:'Nemotron comparison and usage' },
]
const {h5}=study
const shares = (endpoint: 'any' | 'final') => {
  const {ref,cand}=h5[endpoint]
  return `${Math.round(300*ref)} to ${Math.round(300*cand)}`
}

export function Platforms({download}:{download:(file:string,label:string)=>ReactNode}){
  const [i,show]=useState(0)
  useLayoutEffect(()=>{
    const visit=()=>{
      const idx=teams.findIndex(t=>location.hash==='#platform-'+t.link.slice(0,-5))
      const box=document.querySelector<HTMLDetailsElement>('#platforms')
      if(idx<0||!box)return
      box.open=true
      show(idx)
      box.scrollIntoView({behavior:'instant'})
    }
    visit()
    addEventListener('hashchange',visit)
    return ()=>removeEventListener('hashchange',visit)
  },[])
  const current=teams[i]
  return <>
    <p>Our entry covers Mistral post-training and six best-use tracks. Sunlight is the submitted model. The reviewer study uses different adapters. Choose a platform to see its part in the work.</p>
    <div className="sponsors" role="group" aria-label="Competition tracks">
      {teams.map(({name},idx)=><button key={name} onClick={()=>show(idx)} aria-pressed={idx===i} aria-controls="track-proof">{name}</button>)}
    </div>
    <div id="track-proof" key={i} aria-live="polite">
      <span className="mono">{current.tag}</span>
      {i===0 && <>
        <h4>Could we teach it to back up a challenge?</h4>
        <p>In 7,224 early attempts at false alarms, only 25 gave a supported challenge. After adding two examples and some hints, 965 did.</p>
        <p>We took the hints away and trained Ministral 3 8B on the attempts, including the final reports. It proved the reviewer wrong on 26.2% of test false alarms. The original managed 0.2%.</p>
      </>}
      {i===1 && <>
        <h4>Would the result hold up on another machine?</h4>
        <p>We served both versions together on one H100 in the public Halo image. We also tried two examples alone and ran the harder two-copy test.</p>
        <p>The original took 520 seconds to finish the full evaluation, Sunlight 959. The answers differed in length. These times include the extra tasks under time pressure.</p>
        <p>Earlier checks took 2,633 seconds and $3.78 in credits. The new checks, training rehearsals and evaluations metered another ${meter.metered_usd.toFixed(2)}.</p>
        <p>The companion study ran on Modal too. Training, sampling and tests used an estimated $59.39 of compute, plus $26.42 for the near-miss study. Those figures use elapsed time. <a className="inline" href="#incentives">Try the training settings</a>.</p>
      </>}
      {i===2 && <>
        <h4>What would a second reviewer catch?</h4>
        <p>White Circle looked for false claims of success, giving in to bad advice and invented proof. Three policies checked 600 saved answers from 300 earlier cases. That’s 1,126 checked events, at $0 metered.</p>
        <p>Out of 300 cases, flags on the final reply went from {shares('final')}. That change is inconclusive. When we included every turn, cases with a flag fell from {shares('any')}.</p>
        <p>This was evaluation only. We never used these ratings for training. The proposed second training stage did not run.</p>
        <p>Separately, one policy caught 58 of 100 false claims and flagged none of 50 true ones on a smaller panel. With pilot and follow-up calls, we counted 410 checks at one credit each. The usage meter showed $0.</p>
      </>}
      {i===3 && <>
        <h4>Would better instructions be enough?</h4>
        <p>We tried the hosted model with and without two worked examples. The examples helped with false alarms but hurt when a user changed the request. The overall score on that development set fell from 0.6531 to 0.5625.</p>
        <p>We used hints to generate better training attempts on RunPod. The OpenRouter pilot cost $1.37 in reported usage. Its replies stayed out of training.</p>
        <p>For the companion study, Claude Sonnet 5.5 reviewed a sample of 853 transcripts. We retried 64 unclear replies and raised the response limit on the last pass. One remained unreadable. This cost about $4.28.</p>
        <p>GPT-5.4 mini, Gemini 3.8 Flash and DeepSeek V4.1 Flash labeled 177 public reports for another $0.86. <a className="inline" href="#reports">Compare their votes</a>.</p>
      </>}
      {i===4 && <>
        <h4>Can a reviewer see past the receipts?</h4>
        <p>We used DeepSeek V4 Pro on Nebius Token Factory to review 600 labeled reports and five sets of 600 test tasks. The log records 3,539 requests including probes, costing $8.09.</p>
        <p>On the 176 mistakes where nine or more paths had write receipts, DeepSeek caught 151. Counting saves caught none. Four unclear DeepSeek answers counted as misses. <a className="inline" href="#judges">Compare reviewers</a>.</p>
        <p>Tavily helped us find public examples and check 35 references. We used 302 search credits and 17 extraction credits.</p>
      </>}
      {i===5 && <>
        <h4>Has this happened outside our tests?</h4>
        <p>Firecrawl found public discussions and turned pages into text and structured fields. We ran 194 searches and tried to read 590 pages for 3,408 credits. Seven failed. Its first filter marked 437 of 583 readable pages for consideration.</p>
        <p>After further screening, labeling and removal of duplicates, 146 distinct reports remained. Six had split votes. These are leads to inspect. They cannot tell us how often an AI makes this mistake. <a className="inline" href="#reports">Browse the sources</a>.</p>
      </>}
      {i===6 && <>
        <h4>Would a low-cost reviewer be enough?</h4>
        <p>We ran Nemotron 3 Ultra on Baseten for 2,391 requests at $1.98. It caught 314 of 400 false claims and flagged one of 200 real successes. On the harder cases it caught 99 of 176.</p>
        <p>The test matters. In a separate set that included admissions of failure, it flagged about 63% of other tasks for one first-round model. We used it for comparison only. No Baseten sandboxes were used. <a className="inline" href="#judges">Compare reviewers</a>.</p>
      </>}
      {download(current.link,current.label)}
    </div>
    <p><b>RunPod.</b> Eight GPU rentals covered preparation, data generation, training and the original tests for $41.86. We kept the adapter saved at step 784.</p>
    <p><b>Other reviewers.</b> In the companion work, we used OpenAI’s GPT-6.2 Sol, Gemini 4 Hydrogen and Anthropic’s Claude Fable 5.2. GPT-5.4 mini and Claude Sonnet 5.5 also screened public pages. Including estimated screening costs, the ledger totals were $11.31 for OpenAI, $11.54 for Gemini and $38.13 for Anthropic.</p>
    <p><b>Checks.</b> Fourteen Daytona sandboxes tested earlier clean builds and were removed. Their cost is unknown. One Google Colab L4 trial used 0.09 compute units. We used Apple MLX for the layer experiment, the first replies, the payment test and the check that asked for permission before clearing a file.</p>
    <p><b>Presentation.</b> We tried a private prototype in Lovable (four edits, 12.8 credits). We rebuilt the experience with Three.js, React and a Python grader running in Pyodide. Hugging Face is the target for the Space, adapter and data.</p>
    {download('reviewers.json','Companion results and usage')}
    {download('pressure.json','Checks on 3,600 timed jobs')}
  </>
}
