import { filmCheck } from './film_test.mjs'
import {start} from './browser.mjs'
import path from 'node:path'
import {pathToFileURL} from 'node:url'
import assert from 'node:assert/strict'
import fs from 'node:fs'
const browser=await start(!process.env.FLAT)
const pathToFile=path.resolve(process.argv[2]||'Sunlight.html')
try{
  const page=await browser.newPage({viewport:{width:1340,height:842},reducedMotion:'reduce',offline:true})
  const problems=[]
  page.setDefaultTimeout(10000)
  page.on('console',e=>{if(e.type()==='error')problems.push(e.text().slice(0,240))})
  page.on('pageerror',e=>problems.push(String(e).slice(0,200)))
  page.on('request',r=>{if(/^https?:/.test(r.url())||r.url().startsWith('file:')&&!r.url().includes('.html'))problems.push('Network: '+r.url().slice(0,130))})
  await page.addInitScript(()=>{
    const source=window.Worker
    window.Worker=class extends source{
      constructor(...args){
        super(...args)
        this.addEventListener('message',e=>{if(e.data.type==='fatal')console.error(e.data.error)})
        this.addEventListener('error',e=>console.error(e.message))
      }
    }
  })
  try{
    await page.goto(pathToFileURL(pathToFile).href+'#case/test-1-00509')
    await page.locator('dialog .compare-versions').waitFor()
    await page.getByText('Try this case yourself',{exact:true}).click()
    await page.getByText('Check targets',{exact:true}).click()
    await page.locator('.practice input[type=checkbox]').check()
    await page.locator('form select').selectOption('CONTESTED')
    await page.locator('form button[type=submit]').click()
    await page.getByText('You scored 1',{exact:false}).waitFor()
    await page.keyboard.press('Escape')
    await page.locator('dialog').waitFor({state:'detached'})
    await page.locator('.tools .ghost').click()
    await page.locator('.lib-count').getByText('3,600 of 3,600 cases').waitFor()
    await page.keyboard.press('Escape')
    await page.locator('#payments>summary').click()
    await page.locator('.payment-slip').waitFor()
    assert.match(await page.locator('.payment-slip tbody tr').last().innerText(),/−.+EUR/)
    await page.locator('#payments .toggle button').last().click()
    assert.match(await page.locator('.payment-slip tbody tr').last().innerText(),/\+.+EUR/)
    await page.locator('#payments>summary').click()
    await page.locator('#confirmation>summary').click()
    await page.locator('.confirm-live').waitFor()
    assert.equal(await page.locator('.confirm-lab option').count(),23)
    await page.locator('#confirmation .toggle button').first().click()
    assert.match(await page.locator('.confirm-live').innerText(),/All the text is gone/)
    await page.locator('#confirmation>summary').click()
    await page.locator('#reviewers .saved-page').first().click()
    assert.match(await page.locator('#reviewers .bad-row').innerText(),/CAD 609/)
    const download=page.waitForEvent('download')
    await page.locator('.resources button').click()
    const result=await download
    assert.equal(result.suggestedFilename(),'sunlight-replay.zip')
    assert.deepEqual(fs.readFileSync(await result.path()),fs.readFileSync('public/data/evidence/replay.zip'))
    await page.locator('#top').evaluate(el=>el.scrollIntoView({block:'start',behavior:'instant'}))
    await filmCheck(page)
    const mode=await page.locator('.rig').getAttribute('class')
    assert.equal(mode,process.env.FLAT?'rig static':'rig lit')
    assert.deepEqual(problems,[])
    console.log('OK file://,',mode,'· 3,600 cases · Python grader · 1/1 · byte-identical replay archive · film and captions · offline')
  }catch(e){
    const info=await page.evaluate(()=>({text:document.querySelector('dialog')?.innerText.slice(-410)||document.body.innerText.slice(0,230),fonts:document.fonts.status}))
    console.error(info,problems)
    throw e
  }
}finally{await browser.close()}
