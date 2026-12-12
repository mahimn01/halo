import {start,open} from './browser.mjs'
import fs from 'node:fs'
import path from 'node:path'
const dir=process.env.SHOTS||'./captures'
fs.mkdirSync(dir,{recursive:true})
const w=Number(process.argv[2]||1440),h=Number(process.argv[3]||900)
const scenes=(process.argv[4]||'0,1,2').split(',')
const browser=await start(!process.env.FLAT)
try{
  const {page,problems}=await open(browser,{width:w,height:h,mobile:w<800,motion:!!process.env.MOVE,target:process.env.TARGET||'',dpr:Number(process.env.DPR||1)})
  await page.addStyleTag({content:'html{scroll-behavior:auto!important}'+(process.env.EXTRA||'')})
  await page.evaluate(()=>document.fonts.ready)
  if (process.env.MOVE) await page.waitForTimeout(1800)
  for (const s of scenes) {
    await page.evaluate(x=>{
      if (isFinite(+x)) window.scrollTo(0,+x*document.querySelector('.rig').clientHeight)
      else document.querySelector(x).scrollIntoView()
    },s)
    await page.waitForTimeout(230)
    await page.screenshot({path:path.resolve(dir,(process.env.PREFIX||'')+w+'-'+s.replace(/[^\w.-]/g,'')+'.png')})
    console.log(s,await page.evaluate(()=>[scrollY,document.documentElement.scrollWidth,document.querySelector('.rig').className]))
  }
  if(problems.length) {console.error(problems.join('\n').slice(0,2000)); process.exitCode=1}
}finally{await browser.close()}
