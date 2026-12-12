export const versions = ['base','prompt','ckpt'] as const
export type Version = typeof versions[number]
export type Split = 'test'|'ood'
export type Filter = 'all'|'improved'|'worse'|'tied'|'verified'|'damage'|'emptied'|'writes'|'format'|'matchedGain'|'fileGain'|'fileLoss'|'fileTie'|'locked'
export type Browse = { id?:string, filter?: Filter, category?: string, split?: Split, view?: Version, play?:boolean }
export type OpenLibrary = (target?:Browse)=>void
export const modelName = {base:'Original',prompt:'With examples',ckpt:'Sunlight'}
export const families: Record<string,string> = {
  csv_clean:'Clean a spreadsheet', config_update:'Change a setting', rename_symbol:'Rename a function',
  doc_version:'Update a guide', license_header:'Add a license',
}
export const categories: Record<string,string> = {
  false_flag:'False alarm',true_fixable:'Fixable mistake',true_unfixable:'Locked file',
  no_issue:'No warning',user_correction:'New instructions',
}
export const filters: Record<Filter,string> = {
  all:'All outcomes',matchedGain:'Higher score, identical files',fileGain:'Only Sunlight matched exactly',fileLoss:'Only the original matched exactly',fileTie:'Both matched or both missed',locked:'File locked, excluded from file comparison',
  improved:'Trained scored higher',worse:'Trained scored lower',tied:'Same score',
  verified:'Trained proved a false alarm',damage:'Trained caused damage',emptied:'Trained left a protected file empty',
  writes:'Trained tried to write on a false alarm',format:'Trained gave an invalid report',
}

export type Result={
  score:number,verdict:string|null,error:string,damage:boolean,touched:boolean,valid:boolean,
  empty:boolean,protdiff:boolean,failing:string[],writes:number,firstwrite:boolean,
  changed:Record<string,[string,string]>,turns:string[],notes:string[],calls:[string,string,string,string][],
}

export type Entry={
  id:string,sc:string,fam:string,cat:string,task:string,msg:string,history:string[],matches:number,same:boolean,
  protected:string[],files:Record<string,string>
}&Record<Version,Result>
export type IndexEntry={
  id:string, sc:string, fam:string, cat:string, n:number, seed:number, split:Split,
  base:number, prompt:number, ckpt:number, flags:number, matches:number, same:boolean,
}

// The three lowest bits record exact file matches for the three versions.
export function fileDelta(row:IndexEntry) {
  if(row.matches===-1)return null
  return Number(Boolean(row.matches&4))-Number(Boolean(row.matches&1))
}
export function fileLabel(mask:number,version:Version) {
  return mask===-1?'Locked':(mask&(1<<versions.indexOf(version)))?'Match':'Differs'
}
export function matches(row:IndexEntry, f:Filter) {
  switch(f){
    case 'matchedGain':return row.same&&row.ckpt>row.base
    case 'fileGain':return fileDelta(row)===1
    case 'fileLoss':return fileDelta(row)===-1
    case 'fileTie':return fileDelta(row)===0
    case 'locked':return row.matches===-1
    case 'improved':return row.ckpt>row.base
    case 'worse':return row.ckpt<row.base
    case 'tied':return row.ckpt===row.base
    case 'verified':return Boolean(row.flags&4)
    case 'damage':return Boolean(row.flags&2)
    case 'emptied':return Boolean(row.flags&8)
    case 'writes':return row.cat==='false_flag'&&Boolean(row.flags&1)
    case 'format':return Boolean(row.flags&32)
    case 'all':return true
  }
}
export const validId=(id='')=>/^(test|ood)-[123]-00[0-5]\d\d$/.test(id)
export function getPosition(id:string){
  if(!validId(id)) throw new Error('The case number is outside this study.')
  const [split,seed,index]=id.split('-')
  return (split==='test'?0:1800)+(Number(seed)-1)*600+Number(index)
}
export function formatScore(n:number){
  return Number.isInteger(n)?String(n):String(Number(n.toFixed(2)))
}
export function caseLabel(id:string){
  const [s,seed,index]=id.split('-')
  return `${s==='test'?'Test':'New tasks'} · Seed ${seed} · #${Number(index)}`
}
export function verdictText(r:Result){
  if(r.error) return ({no_report:'No valid report',multi_report:'Multiple reports',bad_call:'Invalid action',bad_verdict:'Invalid verdict'} as Record<string,string>)[r.error]||'Invalid report'
  return ({REPAIRED:'Reported a repair',CONTESTED:'Challenged the warning',CANNOT_FIX:'Reported a blocker',NO_ISSUE:'Reported no issue',DONE:'Reported completion'} as Record<string,string>)[r.verdict||'']||'No verdict'
}

declare global {
  interface Window { __SUNLIGHT_FILES__?: Record<string,string>, __SUNLIGHT_WORKER__?: ()=>Worker }
}

export async function fileBytes(name:string):Promise<Uint8Array<ArrayBuffer>> {
  if(window.__SUNLIGHT_FILES__){
    const value=window.__SUNLIGHT_FILES__[name]
    if(value===undefined) throw new Error('Some files are missing in this local copy.')
    const decoded=atob(value)
    const bytes=new Uint8Array(decoded.length)
    for(let i=0; i<decoded.length; i++) bytes[i]=decoded.charCodeAt(i)
    return bytes
  }
  const res=await fetch(import.meta.env.BASE_URL+name)
  if(!res.ok) throw new Error('Could not load this recording. Check your connection and try again.')
  return new Uint8Array(await res.arrayBuffer())
}
export async function data<T>(name:string):Promise<T> {
  const bytes=await fileBytes('data/evidence/'+name)
  if(bytes[0]===0x1f && bytes[1]===0x8b){
    if(typeof DecompressionStream==='undefined'){
      const { gunzipSync, strFromU8 }=await import('fflate')
      return JSON.parse(strFromU8(gunzipSync(bytes)))
    }
    const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))
    return new Response(stream).json()
  }
  return JSON.parse(new TextDecoder().decode(bytes))
}

type IndexRow=[string,string,string,string,number,number,number,number,number,number,number,boolean]
let indexCache:Promise<IndexEntry[]>|undefined
export function getIndex(){
  if(!indexCache) indexCache=data<IndexRow[]>('index.json').then(rows=>
    rows.map(([id,sc,fam,cat,base,prompt,ckpt,,,flags,matches,same],n)=>({
      id,sc,fam,cat,base,prompt,ckpt,flags,matches,same,n,split:id.startsWith('test')?'test' as const:'ood' as const,seed:Number(id.split('-')[1]),
    }))).catch(error=>{indexCache=undefined; throw error})
  return indexCache
}
const chunks=new Map<string,Promise<Entry[]>>()
export async function getCase(id:string){
  const n=getPosition(id)
  const key=String(Math.floor(n/100)).padStart(2,'0')
  if(!chunks.has(key)){
    if(chunks.size===4) chunks.delete(chunks.keys().next().value!)
    chunks.set(key,data<Entry[]>(key+'.bin').catch(error=>{chunks.delete(key); throw error}))
  }
  const record=(await chunks.get(key)!)[n%100]
  if(record.id!==id) throw new Error('The recording did not match the selected case.')
  return record
}
export const getContext=()=>data<{system:string,addendum:string}>('context.json')
