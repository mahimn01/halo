// Produce one self-contained file for a judge without a server or internet.
// The static Space still uses smaller lazy-loaded chunks and a normal worker.
import {build} from 'vite'
import fs from 'node:fs'
import path from 'node:path'
import {fileURLToPath} from 'node:url'
import assert from 'node:assert/strict'

const root=fileURLToPath(new URL('..',import.meta.url))
const out=path.resolve(process.argv[2]||path.join(root,'Sunlight.html'))
if(!out.endsWith('.html')) throw new Error('Expected an .html output file')
const output=await build({
  root,logLevel:'warn',build:{
    write:false,copyPublicDir:false,modulePreload:false,assetsInlineLimit:500000,
    cssCodeSplit:false,rolldownOptions:{output:{codeSplitting:false}},
  },
})
const files=output.output||output[0].output
const chunks=files.filter(f=>f.type==='chunk')
assert.equal(chunks.length,1)
const [app]=chunks
const template=files.find(f=>f.fileName==='index.html').source
const css=files.find(f=>f.fileName.endsWith('.css')).source
assert(!css.includes('url(./'))
const archives={},runtime={}
for(const item of fs.readdirSync(path.join(root,'public'),{recursive:true,withFileTypes:true})) {
  if(!item.isFile())continue
  const name=path.relative(path.join(root,'public'),path.join(item.parentPath,item.name))
  if(!/^(py\/.*\.(js|py)|pyodide\/(pyodide(-lock\.json|\.asm\.mjs|\.asm\.wasm|\.mjs)|python_stdlib\.zip)|data\/evidence\/[a-z0-9_.-]+|media\/(sunlight\.mp4|sunlight\.vtt|start\.webp)|model\.webp|warning\.webp|sun\.svg)$/.test(name))continue
  const dict=name.startsWith('py')?runtime:archives
  dict[name]=fs.readFileSync(path.join(root,'public',name)).toString('base64')
}
for(const f of ['py/worker.js','pyodide/pyodide.asm.wasm','pyodide/pyodide.mjs','pyodide/pyodide.asm.mjs','pyodide/python_stdlib.zip'])assert(runtime[f],f)
for(const f of ['model.webp','warning.webp','media/sunlight.mp4','media/sunlight.vtt','media/start.webp','data/evidence/replay.zip','data/evidence/payments.bin','data/evidence/35.bin','data/evidence/notices.txt'])assert(archives[f],f)
const worker=Buffer.from(runtime['py/worker.js'],'base64').toString()
delete runtime['py/worker.js']
const entry=worker
  .replace('import { loadPyodide } from "../pyodide/pyodide.mjs";','')
  .replace('new URL("../pyodide/", self.location.href).href','"https://sunlight.invalid/pyodide/", createPyodideModule')
assert(!entry.includes('self.location.href'))

// All fetch() calls in this offline worker resolve solely against bundled bytes.
// The reserved .invalid URL is only a key for the normal Pyodide path resolver.
function insideWorker(){
  const files=self.__FILES__
  self.fetch=async url=>{
    const name=new URL(url.url||url,'https://sunlight.invalid/py/').pathname.slice(1)
    if(!files[name])throw new Error('Unavailable offline resource '+name)
    const data=atob(files[name])
    const bytes=new Uint8Array(data.length)
    for(let i=0;i<data.length;i++)bytes[i]=data.charCodeAt(i)
    const type=name.endsWith('.wasm')?'application/wasm':name.endsWith('.json')?'application/json':'application/octet-stream'
    return new Response(bytes,{headers:{'Content-Type':type}})
  }
}
// A module worker with a data: entry point also runs under file://. The first
// message carries the runtime, so neither the URL nor the page needs a CDN.
function install(runtime,entry,patch){
  const init=`
    const filesReady=new Promise(resolve=>{
      function receive(event) {
        if(event.data.kind!=='files')return
        event.stopImmediatePropagation()
        self.removeEventListener('message',receive)
        self.__FILES__=event.data.runtime
        resolve(self.__FILES__)
      }
      self.addEventListener('message',receive)
    })
    const asModule=(files,name)=>'data:text/javascript;base64,'+files['pyodide/'+name]
  `
  const setup=`
    const files = await filesReady
    (PATCH)()
    const [{loadPyodide},{default:createPyodideModule}]=await Promise.all([
      import(asModule(files,'pyodide.mjs')),import(asModule(files,'pyodide.asm.mjs'))
    ])
    const py=await loadPyodide(`.replace('(PATCH)()',()=>';('+patch+')()')
  const source=init+entry.replace('const py = await loadPyodide(',()=>setup)
  const url='data:text/javascript;charset=UTF-8,'+encodeURIComponent(source)
  window.__SUNLIGHT_WORKER__=()=>{
    const worker=new Worker(url,{type:'module'})
    worker.postMessage({kind:'files',runtime})
    return worker
  }
}
const init='window.__SUNLIGHT_FILES__='+JSON.stringify(archives)+';\n'+
  'window.__SUNLIGHT_WORKER__=()=>{('+install.toString()+')('+[JSON.stringify(runtime),JSON.stringify(entry),JSON.stringify(insideWorker.toString())].join(',')+');return window.__SUNLIGHT_WORKER__()};\n'
const script=init+'\n'+app.code
const html=template.replace('./sun.svg','data:image/svg+xml;base64,'+archives['sun.svg'])
  .replace(/<link rel="stylesheet"[^>]+>/,()=>'<style>'+css+'</style>')
  .replace(/<script type="module"[^>]+><\/script>/,()=>'<script type="module">'+script.replace(/<\/script/ig,'<\\/script')+'</script>')
assert(!html.includes(' src="./assets/')&&!html.includes(' href="./assets/'))
fs.mkdirSync(path.dirname(out),{recursive:true})
fs.writeFileSync(out,html)
console.log('Built '+path.basename(out)+' ('+(Buffer.byteLength(html)/1e6).toFixed(2)+' MB)')
