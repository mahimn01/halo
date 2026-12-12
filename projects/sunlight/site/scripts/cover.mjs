// Render a full-resolution cover from the actual scene and local typefaces.
import {start,open} from './browser.mjs'
import fs from 'node:fs'
import path from 'node:path'
import {fileURLToPath} from 'node:url'
const root=fileURLToPath(new URL('../',import.meta.url))
const base=fs.existsSync(path.join(root,'../sunlight/runner.py'))?path.join(root,'..'):path.join(root,'../sunlight')
const out=path.resolve(process.argv[2]||path.join(base,'docs'))
const browser=await start(true)
try{
  fs.mkdirSync(out,{recursive:true})
  const chunk=fs.readdirSync(path.join(root,'dist/assets')).find(n=>/^scene-[.\w-]+\.js$/.test(n))
  if(!chunk)throw Error('Build the site before generating covers')
  for(const kind of ['sunlight','social']){
    const width=1600,height=kind==='social'?900:654
    const {page,problems}=await open(browser,{width,height,motion:false})
    await page.evaluate(async ({width,height,kind,chunk})=>{
      const tag=document.querySelector('.intro-tag').cloneNode(true)
      const logo=document.querySelector('.wordmark').cloneNode(true)
      const title=document.querySelector('h1').cloneNode(true)
      const c=document.createElement('canvas')
      const {buildScene}=await import('./assets/'+chunk)
      const scene=buildScene(c)
      scene.resize(width,height,1)
      const social=kind==='social'
      c.style.transformOrigin='75% 48%'
      c.style.transform=social?'translate(-105px,-16px) scale(.886)':'translate(-60px,-37px) scale(.94)'
      const top=document.createElement('section')
      const line=document.createElement('hr')
      const foot=document.createElement('p')
      tag.innerText='White Circle Halo Competition'
      foot.innerText=social?'When should a coding AI push back?':'Ministral 3 8B    /    34 layers    /    File editing'
      top.append(logo,tag,title,line,foot)
      top.style.cssText='position:absolute;inset:0;padding:0 6%;display:flex;align-items:flex-start;justify-content:center;flex-direction:column'
      title.style.cssText='font-size:'+(social?102:91)+'px;line-height:1.025;letter-spacing:-.045em;word-spacing:.04em;font-stretch:97%;font-weight:595;margin:0'
      tag.style.cssText='font:18px/1.4 var(--mono);margin-bottom:'+(social?41:24)+'px;letter-spacing:.04em'
      line.style.cssText='margin:'+(social?48:34)+'px 0 23px;width:'+(social?739:667)+'px;border:0;border-top:2px solid'
      foot.style.cssText=social?'font-size:33px;letter-spacing:-.02em':'font:18px/1.2 var(--mono);white-space:pre'
      logo.style.cssText='font-size:'+(social?49:44)+'px;margin-bottom:'+(social?115:60)+'px;gap:13px;letter-spacing:-.059em'
      logo.querySelector('svg').style.cssText='width:1.08em;height:1.08em'
      document.body.replaceChildren(c,top)
      document.body.style.cssText='background:var(--paper);width:100%;height:100%;overflow:hidden'
      await document.fonts.ready
      scene.render({time:.12,travel:social?0:1,space:1,header:0,initial:1,paused:true,narrow:false,pointerX:0,pointerY:0,spin:0,tilt:0,dose:34,layer:31,trained:1})
    },{width,height,kind,chunk})
    if(problems.length)throw Error(problems.join(', '))
    await page.screenshot({path:path.join(out,kind+'.png')})
    await page.close()
  }
}finally{await browser.close()}
