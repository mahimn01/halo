// Capture the same WebGL geometry used in the story for browsers without WebGL.
// Run after the first build, then build again to copy these local posters.
import {start,open} from './browser.mjs'
import fs from 'node:fs'
const root=new URL('../',import.meta.url)
const browser=await start()
try {
  const {page,problems}=await open(browser,{width:1120,height:800})
  const chunk=fs.readdirSync(new URL('dist/assets/',root)).find(n=>/^scene-\w[.\w-]+\.js$/.test(n))
  if(!chunk) throw Error('Build the site before running the poster renderer.')
  const frames=await page.evaluate(async source=>{
    const {buildScene}=await import(source)
    const canvas=document.createElement('canvas')
    const scene=buildScene(canvas)
    scene.resize(864,864)
    const images=[]
    for(const travel of [0,1]){
      const space=.8834
      scene.render({time:0,dose:34,travel,pointerX:0,pointerY:0,spin:0,tilt:0,layer:31,trained:1,
        narrow:true,space,header:.5-space*.484,initial:1,paused:true})
      images.push(canvas.toDataURL('image/webp',.905).split(',')[1])
    }
    scene.dispose()
    return images
  },'./assets/'+chunk)
  for(const [i,name] of ['model','warning'].entries()){
    const bytes=Buffer.from(frames[i],'base64')
    if(bytes.length<12000)throw Error('Empty poster')
    fs.writeFileSync(new URL('public/'+name+'.webp',root),bytes)
    console.log(name,bytes.length)
  }
  if(problems.length) throw Error(problems.join('\n'))
} finally {await browser.close()}
