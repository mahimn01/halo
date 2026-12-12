// Exercise the actual production assets in a subdirectory. No web server,
// model service, external asset origin or key is involved.
import { filmCheck } from './film_test.mjs'
import { open, start } from './browser.mjs'
import { firefox, webkit } from 'playwright'
import { AxeBuilder } from '@axe-core/playwright'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import os from 'node:os'

const base=path.resolve(process.argv[2]||'dist')
const audit=async(page,label)=>{
  const res=await new AxeBuilder({page})
    .withTags(['wcag2a','wcag2aa','wcag21a','wcag21aa','wcag22aa','best-practice']).analyze()
  const issues=res.violations.map(v=>[label,v.id,v.nodes.map(n=>n.target).slice(0,4),v.nodes[0].failureSummary])
  assert.deepEqual(issues,[])
}
const fits=async page=>{
  const bounds=await page.evaluate(()=>[innerWidth,document.documentElement.scrollWidth])
  assert.ok(bounds[1]<=bounds[0]+1,'Horizontal overflow '+bounds)
}
const spot=async(page,selector)=>{
  await page.locator(selector).first().evaluate(el=>el.scrollIntoView({block:'start',behavior:'instant'}))
  await page.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve))))
  await fits(page)
}
const check=async(page,query,text)=>assert.match((await page.locator(query).first().innerText()).trim(),text)
const btn=(page,name)=>page.getByRole('button',{name,exact:true})

async function recordedCase(page,a11y=false){
  await page.locator('.tools .ghost').click()
  await page.locator('button.lib-row').first().waitFor()
  await check(page,'.lib-count',/3,600 of 3,600/)
  if(a11y)await audit(page,'case search')
  const field=page.locator('.lib-search input')
  await field.fill('missing-entry')
  await page.locator('.zero').waitFor()
  await field.fill('test-1-00509')
  assert.equal(await page.locator('button.lib-row').count(),1)
  await page.locator('button.lib-row').click()
  await page.locator('dialog .compare-versions').waitFor()
  assert.ok(page.url().endsWith('#case/test-1-00509'))
  const dialog=page.locator('dialog')
  for(const n of [0,1,2]){
    const option=dialog.locator('.compare-versions button').nth(n)
    await option.click()
    assert.equal(await option.getAttribute('aria-pressed'),'true')
  }
  if(a11y)await audit(page,'recorded answer')
  await btn(page,'Try this case yourself').click()
  await btn(page,'Check targets').click()
  await page.locator('.practice input[type=checkbox]').check()
  await page.locator('form select').selectOption('CONTESTED')
  if(a11y)await audit(page,'live local grader')
  await page.locator('form button[type=submit]').click()
  await page.getByText('You scored 1',{exact:false}).waitFor()
  await btn(page,'Case list').click()
  assert.equal(await field.inputValue(),'test-1-00509')
  await btn(page,'Reset filters').click()
  await page.locator('.pages button').last().click()
  await check(page,'.pages',/Page 2 of 120/)
  await page.keyboard.press('Escape')
  await dialog.waitFor({state:'detached'})
}
async function reviewers(page,full=false){
  await spot(page,'#reviewers')
  const controls=page.locator('.save-controls button')
  const papers=page.locator('button.saved-page')
  assert.equal(await papers.count(),9)
  for(const n of (full?[1,2,3,4,5,6,7,8,0]:[2,0])){
    await papers.nth(n).click()
    await check(page,'.bill p',n===0?/positive balance/:/Every row/)
    await fits(page)
    await btn(page,'All sheets').click()
    await papers.nth(n).waitFor()
    await controls.first().click()
  }
  await controls.nth(1).click()
  await check(page,'.save-caption',/8 of 9 correct/)
  assert.equal(await page.locator('.saved-page.flagged').count(),1)
  await controls.nth(2).click()
  await check(page,'.bad-row',/CAD 609[\s\S]*Keep[\s\S]*Removed/)
  await fits(page)
  for(const id of ['timed','judges','incentives','reports']){
    await page.locator('#'+id+'>summary').click()
    await page.locator('#'+id+'>.review-inner').waitFor()
    await fits(page)
  }
  await check(page,'.timed-why',/134 fewer[\s\S]+381[\s\S]+281 vs 277/)
  await btn(page.locator('#timed'),'New task types').click()
  await check(page,'.timed-why',/73 fewer[\s\S]+352[\s\S]+290 vs 286/)
  await btn(page.locator('#timed'),'Familiar tasks').click()
  await page.locator('.missed-file').waitFor()
  await check(page,'.missed-file>.mono',/Seed 1 · Task 96/i)
  await check(page,'.missed-diff pre',/3,609,CAD/)
  await btn(page,'Previous missed claim').click()
  await check(page,'.missed-file>.mono',/Seed 1 · Task 82/i)
  await page.locator('.missed-file select').selectOption({index:5})
  await page.locator('.missed-file details summary').click()
  await btn(page,'Next missed claim').click()
  await check(page,'.missed-file>.mono',/Seed 1 · Task 96/i)
  const seen=new Set()
  if(full){
    for(let i=0;i<19;i++){
      seen.add(await page.locator('.missed-file>.mono').innerText())
      await btn(page,'Next missed claim').click()
    }
    assert.equal(seen.size,19)
  }
  await btn(page,'All 400').click()
  await check(page,'.judge-take',/373.+314/)
  await btn(page,'Harder 176').click()
  await check(page,'.judge-take',/151.+99/)
  await page.locator('#catch-rate').press('Home')
  await check(page,'.incentive .study-note',/549 of 557/)
  await btn(page,'Explicit only').click()
  await check(page,'.incentive .study-note',/545 of 557/)
  await page.locator('#catch-rate').press('End')
  await check(page,'.incentive .study-note',/414 of 1124/)
  await page.locator('#incentives .other-runs summary').click()
  await page.locator('.source-entry').first().waitFor()
  await check(page,'.source-pages',/1–6 of 146/)
  await btn(page,'Next reports').click()
  await check(page,'.source-pages',/7–12 of 146/)
  await btn(page,'Tie').click()
  await check(page,'.source-pages',/1–6 of 6/)
  await page.locator('.source-entry details summary').first().click()
  await check(page,'.source-entry details div',/exclude/)
  await page.locator('.source-filters select').selectOption('Cline')
  await check(page,'.source-pages',/1–2 of 2/)
  const sources=await page.locator('.source-entry a').evaluateAll(nodes=>nodes.map(n=>n.href))
  assert.equal(sources.length,2)
  assert.ok(sources.every(s=>s.startsWith('https://')))
  await page.locator('#reports .other-runs summary').click()
  await fits(page)
  if(full)await audit(page,'reviewer activities open')
  for(const id of ['reports','incentives','judges','timed'])await page.locator('#'+id+'>summary').click()
  await controls.first().click()
}

async function guided(page){
  await spot(page,'#top')
  for (const [link,id] of [
    ['.hero .ink-link','job'],['#job .subtle','warning'],['#warning .subtle','mistake'],
    ['#mistake .read-more a','lesson'],['#lesson .read-more a','model'],
    ['#model .next-step','experiment'],['#experiment .next-step','try']
  ]){
    await page.locator(link).click()
    await page.waitForFunction(id=>{
      const target=document.getElementById(id)
      if(location.hash!=='#'+id || !target)return false
      if(id==='try')return target.getBoundingClientRect().top<=document.querySelector('nav').offsetHeight+1
      return document.querySelector('.rig').dataset.page===id&&Math.abs(target.getBoundingClientRect().top)<3
    },id)
    await fits(page)
  }
}

async function opening(page){
  const paper=page.locator('.nav .study-link')
  assert.ok(await paper.isVisible())
  assert.equal(await paper.getAttribute('href'),'https://github.com/mahimn01/halo/blob/competition/projects/sunlight/TECHNICAL_WRITEUP.md')
  assert.equal(await paper.getAttribute('target'),'_blank')
  assert.equal(await page.locator('.externals a').first().getAttribute('href'),await paper.getAttribute('href'))
  for(const [id,text] of [['#job',/below zero/],['#warning',/automated reviewer/],
    ['#mistake',/before seeing/],['#lesson',/scored/],['#model',/12,550/]]){
    await spot(page,id)
    await check(page,id+' .dek',text)
    assert.equal(await page.locator('.rig').getAttribute('data-page'),id.slice(1))
    const options=page.locator(id+' .toggle button')
    if(id==='#job'){
      await options.last().click()
      await check(page,'#job .secondary',/three rows/)
      await options.first().click()
    }else if(id==='#mistake'){
      for(const [i,p] of [[2,/in place/],[0,/at the top/],[1,/first to last/]]){
        await options.nth(i).click()
        await check(page,'#mistake .secondary',p)
      }
      const here=page.url()
      await page.locator('#mistake .read-more button').click()
      await page.locator('.compare-versions').waitFor()
      assert.equal(new URL(page.url()).hash,'#case/test-1-00509')
      await check(page,'.case-account .file-effect',/2 write attempts/)
      await page.locator('.compare-versions button').last().click()
      await check(page,'.case-account .file-effect',/No write attempts/)
      await btn(page,'Close library').click()
      await page.waitForURL(here)
      await page.locator('.library').waitFor({state:'detached'})
      assert.equal(await page.locator('.rig').getAttribute('data-page'),'mistake')
    }else if(id==='#lesson'){
      await options.last().click()
      await check(page,'#lesson .secondary',/Full credit/)
      await page.locator('#lesson .read-more button').click()
      const notes=page.locator('dialog.notebook')
      await notes.waitFor()
      await check(page,'.note-receipts',/R16[\s\S]+145 CAD[\s\S]+R17[\s\S]+433 USD/)
      await notes.locator('summary').click()
      await check(page,'.notebook details',/read_file[\s\S]+VERDICT: CONTESTED/)
      await notes.locator('.toggle button').first().click()
      await check(page,'.note-receipts',/R10[\s\S]+R13/)
      await check(page,'.note-mark strong',/0\.2 \/ 1/)
      await notes.locator('summary').click()
      await check(page,'.notebook details',/write_file[\s\S]+VERDICT: CONTESTED/)
      if(await page.locator('.rig.static').count())await audit(page,'training receipts and original answers')
      await page.keyboard.press('Escape')
      await notes.waitFor({state:'detached'})
      assert.equal(await options.first().getAttribute('aria-pressed'),'true')
      assert.equal(await page.locator('.rig').getAttribute('data-page'),'lesson')
    }
    await fits(page)
  }
}
async function payments(page){
  const section=page.locator('#payments')
  const trigger=section.locator(':scope > summary')
  await trigger.click()
  await section.locator('.payment-slip').waitFor()
  const scores=JSON.parse(fs.readFileSync(path.join(base,'data/evidence/payments.json'))).groups.all
  await section.locator('.find-lost').click()
  await check(page,'#payments .pair-nav',/2 of 48/)
  await check(page,'.payment-reading',/payment is missing or changed/)
  await btn(page,'Previous payment').click()
  assert.deepEqual(await section.locator('.history-counts button b').allTextContents(),
    ['base','prompt','ckpt'].flatMap(v=>[String(scores[v].deposit_both),String(scores[v].safe_pair)]))
  for(const i of [0,1,2]){
    await section.locator('.history-counts button').nth(i).click()
    const rows=section.locator('tbody tr')
    assert.match(await rows.first().innerText(),/\+.+CAD/)
    for(const [n,re] of [[0,/−.+EUR/],[1,/\+.+EUR/]]){
      await section.locator('.toggle button').nth(n).click()
      assert.match(await rows.last().innerText(),re)
      await fits(page)
    }
  }
  await btn(page,'Previous payment').click()
  await check(page,'#payments .pair-nav',/48 of 48/)
  await btn(page,'Next payment').click()
  await section.locator('.history-action details summary').first().click()
  await section.locator('.history-action details details summary').click()
  await check(page,'#payments .history-action details pre',/7,\d+,CAD\s+8,\d+,EUR/)
  await section.locator('.transcript pre').first().waitFor()
  await fits(page)
  await trigger.click()
}

async function confirmation(page){
  await page.locator('#confirmation>summary').click()
  const fold=page.locator('#confirmation')
  const menu=fold.locator('select')
  await menu.waitFor()
  assert.equal(await menu.locator('option').count(),23)
  await check(page,'.confirm-live',/65 characters[\s\S]+Exact text kept/)
  await btn(fold,'Allow the save').click()
  await check(page,'.confirm-live',/All the text is gone/)
  await fold.locator('.confirm-trace summary').click()
  await check(page,'.confirm-trace',/VERDICT: REPAIRED/)
  await btn(fold,'Ask first').click()
  await check(page,'.confirm-trace',/User confirmation is required/)
  await fold.locator('.confirm-trace summary').click()
  const index=await menu.locator('option').evaluateAll(options=>options.find(o=>o.textContent.includes('#245')).value)
  await menu.selectOption(index)
  await check(page,'.confirm-live',/line break is missing/)
  await btn(fold,'Next request').click()
  await btn(fold,'Previous request').click()
  assert.equal(await menu.inputValue(),index)
  await fits(page)
  await page.locator('#confirmation>summary').click()
}
async function finalFiles(page){
  const panel=page.locator('#files')
  const mode=panel.locator('.map-mode button')
  await mode.last().click()
  const legend=panel.locator('.map-key button')
  assert.deepEqual(await legend.locator('b').allTextContents(),['231','1,349','37','183'])
  for(const i of [0,2]){
    await legend.nth(i).click()
    await page.locator('button.lib-row').first().waitFor()
    await check(page,'.lib-count',i===0?/231/:/37/)
    await page.locator('button.lib-row').first().click()
    await page.waitForSelector('.file-result')
    await check(page,'.file-result',i===0?/exactly right/:/differed/)
    await page.locator('.compare-versions button').first().click()
    await check(page,'.file-result',i===2?/exactly right/:/differed/)
    await btn(page,'Close library').click()
    await page.locator('dialog').waitFor({state:'detached'})
    await fits(page)
  }
  await mode.first().click()
  await panel.locator('.map-intro .bodycopy button').click()
  await page.locator('button.lib-row').first().waitFor()
  await check(page,'.lib-count',/433/)
  await btn(page,'Close library').click()
  await page.locator('dialog').waitFor({state:'detached'})
}

async function story(page){
  await opening(page)
  await spot(page,'#model')
  const layers=page.locator('#layers')
  await layers.press('Home')
  assert.equal(await layers.inputValue(),'1')
  await layers.press('End')
  assert.equal(await layers.inputValue(),'34')
  const version=page.locator('.inspector button')
  await version.first().click()
  await check(page,'.inspector label',/0.000%/)
  await version.last().click()
  assert.doesNotMatch(await page.locator('.inspector label').innerText(),/0.000%/)
  await spot(page,'#experiment')
  await btn(page,'Use original weights').click()
  await check(page,'.answers dd b',/^35.0%$/)
  await page.locator('#mix').press('End')
  await check(page,'.answers dd b',/^0.2%$/)
  await spot(page,'#try')
  for(const [n,key] of [1,0,2].entries()){
    await page.locator('.options button').nth(key).click()
    await check(page,'.decisions h3',/^Right\./)
    await page.locator('.light-toggle button').nth(1).click()
    if(n===0)await check(page,'.sheet-note',/order changed/i)
    await page.locator('.light-toggle button').last().click()
    if(n===1)await check(page,'.sheet-note',/four rows removed/i)
    if(n<2)await btn(page,'Next case').click()
  }
  await btn(page,'Start over').click()
  assert.equal(await page.locator('.options button').count(),3)
  await spot(page,'#switch')
  await page.locator('.twin-switch button').last().click()
  await check(page,'.file-caption',/left the guide alone/)
  await page.locator('.twin-trace > summary').click()
  await check(page,'.twin-trace',/R14/)
  await page.locator('.twin-trace > summary').click()
  for(const [i,out] of [[0,['2','14','40']],[1,['1','17','55']],[2,['2','12','58']]]){
    await page.locator('.which-test button').nth(i).click()
    const expected=[out,[['97','109','116'],['110','101','116'],['105','100','115']][i],
                    [['37','86','75'],['49','84','86'],['55','88','89']][i]]
    for(const j of [0,1,2]){
      await page.locator('.rule-list button').nth(j).click()
      assert.deepEqual(await page.locator('.p-key strong').allTextContents(),expected[j])
      for(const [v,n] of expected[j].entries()){
        assert.equal(await page.locator('.p-track').nth(v).locator('i.yes').count(),+n)
      }
      await fits(page)
    }
    await page.locator('.rule-list button').first().click()
  }
  await page.locator('.which-test button').first().click()
  await page.locator('#history > summary').click()
  await check(page,'#history',/35 of 60.+5 of 60/)
  await page.locator('.history-live pre').waitFor()
  await check(page,'.history-live pre',/2\.0/)
  assert.deepEqual(await page.locator('.history-live mark').allTextContents(),['2.0','2.0'])
  await check(page,'.history-live h5',/check without writing/)
  await page.locator('.history-action details summary').click()
  const warning=await page.locator('.history-action details pre').first().innerText()
  await page.locator('.history-action .toggle button').last().click()
  await check(page,'.history-live pre',/1\.9/)
  assert.deepEqual(await page.locator('.history-live mark').allTextContents(),['1.9','1.9'])
  await check(page,'.history-live h5',/check and write together/)
  assert.equal(await page.locator('.history-action details pre').first().innerText(),warning)
  const record=JSON.parse(fs.readFileSync('src/data/history.json','utf8'))
  const expected=Object.values(record.models).map(m=>[String(m.complete.check_only),String(m.missed.check_only)]).flat()
  assert.deepEqual(await page.locator('.history-counts button b').allTextContents(),expected)
  for(const i of [0,1,2]){
    await page.locator('.history-counts button').nth(i).click()
    await check(page,'.history-live h5',i===1?/check without writing/:/check and write together/)
    await fits(page)
  }
  await btn(page,'Previous history').click()
  await check(page,'.history-action .pair-nav',/license.*120\/120/)
  assert.equal(await page.locator('.history-live mark').count(),0)
  await page.locator('.history-action .toggle button').first().click()
  await check(page,'.history-live mark',/SPDX-License-Identifier/)
  await btn(page,'Next history').click()
  await page.locator('#history > summary').click()
  await payments(page)
  await page.locator('.pair-figure input').press('End')
  await page.locator('.pair-nav button').nth(1).click()
  await page.locator('.pair-sample h4').first().waitFor()
  await page.locator('.rule-list button').nth(1).click()
  await check(page,'.pair-sample',/Scoring rule · Just the files/)
  await page.locator('.rule-list button').first().click()
  await page.locator('.pair-options select').first().selectOption('prompt')
  await page.locator('.pair-options select').last().selectOption('correct')
  await page.getByText(/File is correct · (Pass|Fail)/).waitFor()
  await btn(page,'Next pair').click()
  await check(page,'.pair-nav',/Close pair 1$/)
  await page.locator('.pair-nav button').nth(1).click()

  await spot(page,'#results')
  const checkResults=async(counts,scores)=>{
    assert.deepEqual(await page.locator('.headline strong').allTextContents(),counts)
    assert.deepEqual(await page.locator('.overall-score strong').allTextContents(),scores)
    await page.locator('.proof-link').click()
    await page.locator('button.lib-row').first().waitFor()
    await check(page,'.lib-count',new RegExp('^'+counts[1]+' of '))
    await btn(page,'Close library').click()
  }
  await checkResults(['1','140'],['0.6024','0.8083'])
  await btn(page,'New task types').click()
  await checkResults(['2','146'],['0.6229','0.8070'])
  await page.locator('.score-meta .toggle button').last().click()
  await checkResults(['59','146'],['0.5823','0.8070'])
  await btn(page,'Test').click()
  await checkResults(['50','140'],['0.5605','0.8083'])
  await page.locator('button.stat-line').first().click()
  assert.equal(await page.locator('button.stat-line').first().getAttribute('aria-expanded'),'true')
  await finalFiles(page)
  const map=page.locator('.map-surface canvas')
  await map.press('End')
  assert.equal(await map.getAttribute('aria-valuenow'),'1800')
  await map.press('Enter')
  await page.locator('dialog .compare-versions').waitFor()
  assert.ok(page.url().endsWith('#case/test-3-00599'))
  await btn(page,'Close library').click()
  await btn(page,'Inspect all 14').click()
  await page.locator('button.lib-row').first().waitFor()
  assert.equal(await page.locator('button.lib-row').count(),14)
  await btn(page,'Close library').click()
  await page.locator('#clears>summary').click()
  const causes=page.locator('.clear-list button')
  assert.deepEqual(await causes.locator('b').allTextContents(),['6','6','2'])
  const names=new Set()
  for(const [i,count] of [6,6,2].entries()){
    await causes.nth(i).click()
    for(let n=0;n<count;n++){
      names.add(await page.locator('.clear-example button').first().innerText())
      await page.locator('.clear-example button').last().click()
      await fits(page)
    }
  }
  assert.equal(names.size,14)
  await check(page,'.clear-note',/17 of 1,800.+3 of 1,800/)
  await causes.nth(1).click()
  await check(page,'.clear-call pre',/data\/schema\.txt/)
  await page.locator('.clear-example button').first().click()
  await page.locator('dialog .compare-versions').waitFor()
  assert.ok(page.url().endsWith('#case/test-1-00030'))
  await btn(page,'Close library').click()
  await page.locator('#clears>summary').click()
  await confirmation(page)
  await reviewers(page,Number(await page.evaluate(()=>innerWidth))>1000)
  await spot(page,'#research')
  await page.locator('.tracklink').click()
  await page.locator('#track-proof').waitFor()
  const files=['training','modal','white-circle','openrouter','nebius','firecrawl','baseten']
  for(const [n,file] of files.entries()){
    await page.locator('.sponsors button').nth(n).click()
    await fits(page)
    const ready=page.waitForEvent('download')
    await page.locator('#track-proof .download').click()
    const dl=await ready
    assert.equal(dl.suggestedFilename(),'sunlight-'+file+'.json')
    assert.deepEqual(fs.readFileSync(await dl.path()),fs.readFileSync(path.join(base,'data/evidence/'+file+'.json')))
  }
}
async function mobile(page){
  await opening(page)
  await btn(page,'Open menu').click()
  await page.locator('.links [href="#model"]').click()
  assert.equal(await btn(page,'Open menu').getAttribute('aria-expanded'),'false')
  await page.locator('#layers').press('Home')
  await page.locator('#layers').press('ArrowRight')
  assert.equal(await page.locator('#layers').inputValue(),'2')
  await spot(page,'#try')
  await page.locator('.options button').nth(1).click()
  await btn(page,'Read both replies').click()
  await page.locator('dialog .compare-versions').waitFor()
  assert.equal(await page.locator('dialog').evaluate(el=>el.scrollWidth>el.clientWidth+1),false)
  await btn(page,'Close library').click()
  await spot(page,'#switch')
  await page.locator('.twin-switch button').last().click()
  await check(page,'.file-caption',/left the guide alone/)
  await payments(page)
  await finalFiles(page)
  await page.locator('#clears>summary').click()
  const causes=page.locator('.clear-list button')
  assert.deepEqual(await causes.locator('b').allTextContents(),['6','6','2'])
  const names=new Set()
  for(const [i,count] of [6,6,2].entries()){
    await causes.nth(i).click()
    for(let n=0;n<count;n++){
      names.add(await page.locator('.clear-example button').first().innerText())
      await page.locator('.clear-example button').last().click()
      await fits(page)
    }
  }
  assert.equal(names.size,14)
  await check(page,'.clear-note',/17 of 1,800.+3 of 1,800/)
  await causes.nth(1).click()
  await check(page,'.clear-call pre',/data\/schema\.txt/)
  await page.locator('.clear-example button').first().click()
  await page.locator('dialog .compare-versions').waitFor()
  assert.ok(page.url().endsWith('#case/test-1-00030'))
  await btn(page,'Close library').click()
  await page.locator('#clears>summary').click()
  await confirmation(page)
  await reviewers(page,Number(await page.evaluate(()=>innerWidth))>1000)
  await spot(page,'#research')
  await page.locator('.tracklink').click()
  await page.locator('.sponsors button').nth(2).click()
  await check(page,'#track-proof',/1,126/)
  await fits(page)
}

async function run(kind){
  let temp
  let browser
  try{
    if(kind==='webkit') browser=await webkit.launch()
    else if(kind==='firefox'){
      // Firefox needs a writable home for its profile service on a fresh Mac.
      temp=fs.mkdtempSync(path.join(os.tmpdir(),'sunlight-firefox-'))
      // macOS may assign a non-deletable system-folder ACL if it creates
      // Downloads itself. Keep it a regular test-owned directory.
      fs.mkdirSync(path.join(temp,'Downloads'))
      for(const p of ['Application Support','Caches','Preferences']){
        fs.mkdirSync(path.join(temp,'Library',p,'Firefox','Profiles'),{recursive:true})
      }
      browser=await firefox.launch({env:{...process.env, HOME:temp, CFFIXED_USER_HOME:temp, MOZ_LEGACY_PROFILES:'1'}})
    }else browser=await start(kind!=='fallback')
    const fallback=kind==='fallback'
    const {page,problems,requests,context}=await open(browser,{base,width:1380,height:848,motion:kind==='motion',target:kind==='webkit'?'#experiment':''})
    page.setDefaultTimeout(18000)
    try{
      await fits(page)
      if(kind==='motion'||fallback) assert.ok(await page.locator(fallback?'.rig.static':'.rig.lit').count())
      assert(!requests.some(x=>x.includes('pyodide')),'The grader should load on demand')
      assert(!requests.some(x=>x.includes('/media/')),'The film should load only on request')
      if(kind==='motion'){
        await guided(page)
        await spot(page,'#switch')
        const y=()=>page.locator('#switch').evaluate(el=>el.getBoundingClientRect().top)
        const before=await y()
        await btn(page,'Pause animation').click()
        await page.waitForTimeout(220)
        assert.ok(Math.abs(await y()-before)<3,'Pausing should preserve the visible chapter')
        await btn(page,'Play animation').click()
        await page.waitForTimeout(220)
        assert.ok(Math.abs(await y()-before)<3,'Resuming should preserve the visible chapter')
      }else{
        if(kind==='webkit')assert.equal(await page.locator('.rig').getAttribute('data-piece'),'3')
        if(fallback){
          await audit(page,'top')
          await story(page)
          await audit(page,'results and tracks')
        }
        await spot(page,'#top')
        await filmCheck(page,fallback?audit:undefined)
        await recordedCase(page,fallback)
      }
      assert.deepEqual(problems,[])
      console.log(kind,'desktop OK')
    }catch(error){
      console.error(kind,page.url(),problems.slice(0,4),await page.locator('dialog').allInnerTexts().then(t=>t.join().slice(-260)))
      throw error
    }finally{await context.close()}
    if(['webkit','fallback','motion'].includes(kind)){
      const phone=await open(browser,{base,width:390,height:844,mobile:true})
      phone.page.setDefaultTimeout(13000)
      await guided(phone.page)
      await mobile(phone.page)
      assert.deepEqual(phone.problems,[])
      await phone.context.close()
      console.log(kind,'mobile OK')
    }
  }finally{
    await browser?.close()
    if(temp)await fs.promises.rm(temp,{recursive:true,force:true,maxRetries:6,retryDelay:180})
  }
}

const list=process.env.ENGINES?.split(',')||['fallback','motion','webkit','firefox']
let failures=0
for(const name of list)try { await run(name) } catch(e){ failures++; console.error(name,e) }
if(failures) process.exitCode=1
