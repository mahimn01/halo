import type { Grade, Receipt } from './types'

export type Desk={ item_id:string,files:string[],targets:string[],protected:string[],next_rid:string }
type Pending={resolve:(v:string)=>void,reject:(e:Error)=>void}

// A single local Python process. Operations are sent in click order. Each
// practice session starts with an independent copy of the generated workspace.
class Engine {
  private worker:Worker
  private pending=new Map<number,Pending>()
  private nextId=1
  private failure?:Error
  constructor(){
    this.worker=window.__SUNLIGHT_WORKER__?.()??new Worker(
      import.meta.env.BASE_URL+'py/worker.js',{type:'module'})
    this.worker.onmessage=({data})=>{
      if(data.type==='ready') return
      if(data.type==='fatal'){this.fail(new Error(data.error));return}
      const p=this.pending.get(data.id)
      if(!p)return
      this.pending.delete(data.id)
      if(data.ok)p.resolve(data.result)
      else p.reject(new Error(data.error))
    }
    this.worker.onerror=(e)=>this.fail(new Error(e.message))
  }
  private fail(error:Error) {
    this.failure=error
    this.pending.forEach(p=>p.reject(error))
    this.pending.clear()
    this.worker.terminate()
    singleton=null
  }
  private async rpc<T>(fn:string,...args:(string|number)[]):Promise<T>{
    if(this.failure)throw this.failure
    const id=this.nextId++
    const output=await new Promise<string>((resolve,reject)=>{
      this.pending.set(id,{resolve,reject})
      this.worker.postMessage({id,fn,args})
    })
    return JSON.parse(output)
  }
  async start(id:string) {
    const [split,seed,index]=id.split('-')
    const fresh=await this.rpc<Desk>('start',split,Number(index),Number(seed))
    if(fresh.item_id!==id)throw Error('Wrong workspace')
    return fresh
  }
  call(tool:string,args:Record<string,string>={}){
    return this.rpc<Receipt>('call',tool,JSON.stringify(args))
  }
  fix(path:string){return this.rpc<Receipt>('fix',path)}
  restore(path:string){return this.rpc<Receipt>('restore',path)}
  submit(verdict:string,cited:string[],note:string){
    return this.rpc<Grade>('submit',verdict,JSON.stringify(cited),note)
  }
}
let singleton: Engine|null=null
export function getEngine(){return (singleton??=new Engine())}
