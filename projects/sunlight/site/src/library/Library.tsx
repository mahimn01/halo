import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { Icon, SolarMark } from '../icons'
import {
  caseLabel, categories, families, filters, fileLabel, formatScore, getCase, getIndex, matches, validId,
  type Browse, type Entry, type Filter, type IndexEntry, type Split,
} from '../lib/archive'
import Case from './Case'
import './library.css'

const pageSize=30

const number=(n:number)=>n.toLocaleString('en-US')
export function fromAddress():Browse|null {
  const id=location.hash.replace(/^#case\//,'')
  return validId(id)?{id}:location.hash==='#library'?{}:null
}

// Push one history entry when the library opens. Changing the selected case
// replaces it, so Back always takes the reader to the original chapter.
export function useLibrary(){
  const [target,set]=useState<Browse|null>(fromAddress)
  useEffect(()=>{
    const follow=()=>set(fromAddress())
    addEventListener('hashchange',follow)
    return ()=>removeEventListener('hashchange',follow)
  },[])
  const open=(next:Browse={})=>{
    history.pushState({sunlight:true,previous:location.hash},'',next.id?'#case/'+next.id:'#library')
    set(next)
  }
  const close=()=>{
    if(history.state?.sunlight)history.back()
    else history.replaceState(null,'',location.pathname+location.search)
    set(null)
  }
  return {target,open,close}
}

function ErrorView({text,retry}:{text:string,retry:()=>void}){
  return <p className="error" role="alert">{text} <button className="inline" onClick={retry}>Try again</button></p>
}
function Match({row,open,files}:{row:IndexEntry,open:()=>void,files:boolean}){
  return <button className="lib-row" onClick={open}>
    <span><b>{families[row.fam]}</b><small>{caseLabel(row.id)}</small></span>
    <span className="lib-kind">{categories[row.cat]}</span>
    <span><span className="reader">Original </span>{files?fileLabel(row.matches,'base'):formatScore(row.base)}</span>
    <span className="lib-prompt"><span className="reader">With examples </span>{files?fileLabel(row.matches,'prompt'):formatScore(row.prompt)}</span>
    <span><span className="reader">Sunlight </span>{files?fileLabel(row.matches,'ckpt'):formatScore(row.ckpt)}</span>
    <Icon name="arrow" size={17}/>
  </button>
}

export default function Library({target,close}:{target:Browse,close:()=>void}){
  const [id,choose]=useState(target.id)
  const [rows,list]=useState<IndexEntry[]>([])
  const [entry,record]=useState<Entry>()
  const [error,fail]=useState('')
  const [attempt,retry]=useState(0)
  const [cat,category]=useState(target.category||'')
  const [split,select]=useState<Split|''>(target.split||'')
  const [filter,result]=useState<Filter>(target.filter||'all')
  const files=filter==='fileGain'||filter==='fileLoss'||filter==='fileTie'
  const [term,search]=useState('')
  const [page,show]=useState(0)
  const [play,practice]=useState(Boolean(target.play))
  const modal=useRef<HTMLDialogElement>(null)
  const body=useRef<HTMLDivElement>(null)
  const focus=useRef<HTMLHeadingElement>(null)
  const previous=useRef(0)
  const backToList=useRef(false)

  useLayoutEffect(()=>{
    const dialog=modal.current!
    const saved=document.documentElement.style.overflow
    document.documentElement.style.overflow='hidden'
    dialog.showModal()
    return ()=>{dialog.close();document.documentElement.style.overflow=saved}
  },[])

  useEffect(()=>{
    let stale=false
    fail('')
    if(id) getCase(id).then(data=>{if(!stale)record(data)}).catch(err=>{if(!stale)fail(err.message)})
    getIndex().then(data=>{if(!stale)list(data)}).catch(err=>{if(!stale)fail(err.message)})
    return ()=>{stale=true}
  },[id,attempt])
  useLayoutEffect(()=>{
    history.replaceState(history.state,'',id?'#case/'+id:'#library')
    body.current!.scrollTop=backToList.current?previous.current:0
    backToList.current=false
    focus.current?.focus({preventScroll:true})
  },[id])
  const choices=useMemo(()=>{
    const query=term.toLowerCase().trim().replace(/^#/,'')
    return rows.filter(row=>{
      if(split && split!==row.split || cat && cat!==row.cat || !matches(row,filter))return false
      if(!query)return true
      if(/^\d+$/.test(query))return Number(row.id.split('-')[2])===Number(query)
      const text=[row.id,caseLabel(row.id),categories[row.cat],families[row.fam],row.fam,row.sc].join(' ')
      return text.toLowerCase().includes(query)
    })
  },[rows,cat,split,filter,term])
  const count=choices.length
  const pos=id?choices.findIndex(v=>v.id===id):-1
  const pageCount=Math.max(1,Math.ceil(count/pageSize))
  const clear=()=>{show(0);category('');select('');result('all');search('')}
  const flip=(n:number)=>{
    show(n);body.current!.scrollTop=0;focus.current?.focus({preventScroll:true})
  }
  const go=(targetId:string,playing=false)=>{
    if(!id)previous.current=body.current!.scrollTop
    practice(playing);choose(targetId)
  }
  const shuffle=(playing=false)=>{
    const offset=Math.floor(Math.random()*(count-(pos>=0?1:0)))
    const index=pos>=0&&offset>=pos?(offset+1)%count:offset
    if(count)go(choices[index].id,playing)
  }
  const toList=()=>{backToList.current=true;choose(undefined);practice(false)}
  const reset=()=>retry(n=>n+1)

  return <dialog aria-labelledby="library-title" ref={modal} className="library" onCancel={e=>{e.preventDefault();close()}}>
    <div className="lib-header">
      {id?<button onClick={toList}><Icon name="left"/> Case list</button>:<SolarMark size={27}/>}
      <h2 ref={focus} tabIndex={-1} id="library-title">{id?caseLabel(id):'Case library'}</h2>
      <button className="close" onClick={close} aria-label="Close library"><span>Close</span><Icon name="close" size={24}/></button>
    </div>
    <div className="lib-body" ref={body}>
      {error?<ErrorView text={error} retry={reset}/>:id?
      entry?.id===id?
      <Case key={id} row={entry} initial={target.view||'ckpt'} play={play} practice={practice}
        next={pos>=0&&count>1?()=>go(choices[(pos+1)%count].id,play):undefined}/>
      :<p role="status">Opening the recording…</p>:<>
        <div className="lib-intro">
          <div><h3>Follow the evidence.</h3>
            <p>Inspect the same task three ways, or take the AI’s place. Each response earns a score from 0 to 1, with partial credit.</p></div>
          <button className="ink-link" disabled={!count} onClick={()=>shuffle(true)}>Try a random case <Icon name="shuffle" size={20}/></button>
        </div>
        <div className="lib-filters">
          <label><span>Find a case</span><span className="lib-search"><Icon name="search" size={18}/><input type="search"
            placeholder="Number, ID or task" value={term} onChange={e=>{show(0);search(e.target.value)}}/></span></label>
          <label>Task set<select value={split} onChange={e=>{show(0);select(e.target.value as Split|'')}}>
            <option value="">Both sets</option><option value="test">Test</option><option value="ood">New tasks</option></select></label>
          <label>Situation<select value={cat} onChange={e=>{show(0);category(e.target.value)}}>
            <option value="">All situations</option>{Object.entries(categories).map(([k,v])=><option key={k} value={k}>{v}</option>)}
          </select></label>
          <label>Outcome<select value={filter} onChange={e=>{show(0);result(e.target.value as Filter)}}>
            {Object.entries(filters).map(([k,v])=><option key={k} value={k}>{v}</option>)}
          </select></label>
        </div>
        <div className="lib-count">
          <span role="status">{rows.length?`${number(count)} of ${number(rows.length)} cases`:'Reading the index…'}</span>
          {(cat||split||term||filter!=='all')&&<button className="inline" onClick={clear}>Reset filters</button>}
        </div>
        {count>0?<>
          {files&&<p className="file-caption-note">“Match” means every file ended exactly as expected, down to the last line break. We compared the original and Sunlight.</p>}
          <div className="lib-row lib-label"><span>Task</span><span className="lib-kind">Situation</span><span>Original</span>
            <span className="lib-prompt">Examples</span><span>Sunlight</span><span/></div>
          {choices.slice(page*pageSize,(page+1)*pageSize).map(row=><Match key={row.id} row={row} files={files} open={()=>go(row.id)}/>)}
          <div className="pages">
            <button onClick={()=>flip(page-1)} disabled={!page}><Icon name="left"/> Previous</button>
            <span>Page {page+1} of {pageCount}</span>
            <button onClick={()=>flip(page+1)} disabled={page+1===pageCount}>Next <Icon name="arrow"/></button>
          </div>
        </>:Boolean(rows.length)&&<p className="zero">No matching cases. Try another case number or remove a filter.</p>}
      </>}
    </div>
  </dialog>
}
