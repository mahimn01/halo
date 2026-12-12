import assert from 'node:assert/strict'

// Play, seek across the reveal, load English captions and return to the page.
export async function filmCheck(page,audit){
  await page.evaluate(()=>{
    document.addEventListener('loadstart',event=>{
      if(event.target instanceof HTMLVideoElement)event.target.muted=true
    },true)
  })
  const open=page.locator('.watch')
  await open.click()
  const player=page.locator('dialog.film video')
  await player.waitFor()
  await page.waitForFunction(()=>document.querySelector('.film video')?.readyState>=1)
  const info=await player.evaluate(v=>[v.duration,v.videoWidth/v.videoHeight,v.autoplay,v.hasAttribute('playsinline')])
  assert(Math.abs(info[0]-60)<.09)
  assert.deepEqual(info.slice(1),[2,true,true])
  await player.evaluate(async v=>{
    v.muted=true
    v.textTracks[0].mode='hidden'
    v.currentTime=22
    await v.play()
  })
  await page.waitForFunction(()=>{
    const v=document.querySelector('.film video')
    return v?.currentTime>22.04&&v.textTracks[0]?.cues?.length===17&&v.textTracks[0].activeCues.length>0
  })
  assert.match(await player.evaluate(v=>v.textTracks[0].activeCues[0].text),/still need fixing/)
  await player.evaluate(v=>{v.currentTime=52})
  await page.waitForFunction(()=>{
    const v=document.querySelector('.film video')
    return v?.currentTime>52.04&&!v.seeking&&v.textTracks[0]?.activeCues?.length>0
  })
  await player.evaluate(v=>v.pause())
  assert.match(await player.evaluate(v=>v.textTracks[0].activeCues[0].text),/paper planes/)
  if(audit)await audit(page,'film')
  await page.locator('.film-story summary').click()
  assert.match(await page.locator('.film-story').innerText(),/leaves the files alone/)
  assert.equal(await page.locator('.film-story a').getAttribute('href'),'#case/test-1-00509')
  await player.evaluate(async v=>{v.currentTime=59.82;await v.play()})
  await page.locator('.film-next[href="#job"]').waitFor()
  await page.keyboard.press('Escape')
  await page.locator('dialog.film').waitFor({state:'detached'})
  await page.waitForFunction(()=>document.activeElement?.classList.contains('watch'))
}
