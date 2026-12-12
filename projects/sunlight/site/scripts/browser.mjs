import { chromium } from 'playwright'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const site = fileURLToPath(new URL('../dist/',import.meta.url))
export async function start(withGL=true){
  return chromium.launch({headless:true,args:[...(withGL?['--enable-unsafe-swiftshader','--use-angle=swiftshader']:['--disable-webgl']),'--hide-scrollbars']})
}
export async function open(browser, { width=1440,height=900, mobile=false, motion=false, base=site, dpr=1, host='https://sunlight.test/embed/', target='', dark=false }={}) {
  const context=await browser.newContext({viewport:{width,height},deviceScaleFactor:dpr,hasTouch:mobile,isMobile:mobile,reducedMotion:motion?'no-preference':'reduce',colorScheme:dark?'dark':'light'})
  const page=await context.newPage()
  const problems=[],requests=[]
  page.on('pageerror', e=>problems.push(String(e)))
  page.on('console', msg=>{ if(msg.type()==='error') problems.push(msg.text()) })
  await page.route('**/*',async r=>{
    const addr=r.request().url()
    if(addr.startsWith('blob:'+new URL(host).origin+'/'))return r.continue()
    requests.push(addr)
    if(!addr.startsWith(host)){problems.push('unexpected request '+addr);return r.abort()}
    const rel=decodeURIComponent(addr.slice(host.length).split('?')[0].split('#')[0]||'index.html')
    const file=path.resolve(base,rel)
    if(!file.startsWith(path.resolve(base)+path.sep)||!fs.existsSync(file)){
      problems.push('missing '+rel)
      return r.fulfill({status:404,body:'not found'})
    }
    return r.fulfill({path:file,...(file.endsWith('.wasm')?{contentType:'application/wasm'}:{})})
  })
  await page.goto(host+target,{waitUntil:'load'})
  await page.waitForSelector('.rig.lit,.rig.static',{timeout:10000})
  await page.evaluate(()=>document.fonts.ready)
  return {page,context,problems,requests}
}
