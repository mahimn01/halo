// Assemble only the local static output. Refuse an existing Space repository.
import { cpSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import path from 'node:path'

const root = fileURLToPath(new URL('../', import.meta.url))
const dist = path.join(root, 'dist')
const out = path.join(root, 'space')
for(const file of ['index.html','media/sunlight.mp4','media/sunlight.vtt','media/start.webp','pyodide/pyodide.asm.wasm','data/evidence/replay.zip','data/evidence/payments.bin','data/evidence/payments.json','data/evidence/endings.json','data/evidence/35.bin','data/evidence/notices.txt']){
  if(!existsSync(path.join(dist,file))) throw Error('Missing build artifact '+file+'. Run npm run setup and npm run build first.')
}
if(existsSync(out)){
  if(!existsSync(path.join(out,'README.md')) || !/^---\s+title: (?:SUNLIGHT|Sunlight)/.test(readFileSync(path.join(out,'README.md'),'utf8'))
     || existsSync(path.join(out,'.git')) || readdirSync(out).some(x=>!['index.html','assets','data','media','py','pyodide','sun.svg','model.webp','warning.webp','README.md','LICENSE','.DS_Store','.gitattributes'].includes(x))){
    throw Error('space/ has other work in it. Keep the output directory separate from your Space checkout.')
  }
  rmSync(out,{recursive:true})
}
mkdirSync(out)
cpSync(dist,out,{recursive:true,filter:f=>!f.includes('__pycache__')&&!f.includes('.DS_Store')})
const project = existsSync(path.join(root,'../sunlight/runner.py'))? path.resolve(root,'..') : path.resolve(root,'../sunlight')
cpSync(path.join(project,'LICENSE'),path.join(out,'LICENSE'))
// prepare_links.py adds these fields to the public checkout. A rebuild
// should preserve the card links even without the original environment.
const markup = readFileSync(path.join(dist,'index.html'),'utf8')
const links = new Map(Array.from(markup.matchAll(/<meta name="sunlight-(code|model|data|post|study)" content="(https:\/\/[^"]+)"/g), match=>[match[1],match[2]]))
const writeup = process.env.VITE_STUDY_URL || links.get('study')
const refs = [['GitHub','code'],['Model','model'],['Training data','data'],['Project post','post']]
  .map(([label,key])=>[label, process.env['VITE_'+key.toUpperCase()+'_URL'] || links.get(key)])
  .filter(([,url])=>url?.startsWith('https://')).map(([label,url])=>`[${label}](${url})`).join(' · ')
writeFileSync(path.join(out,'README.md'),`---
title: Sunlight
emoji: ☀️
colorFrom: red
colorTo: yellow
sdk: static
app_file: index.html
fullWidth: true
header: default
pinned: false
license: apache-2.0
short_description: Can a coding AI learn when to push back?
tags:
  - halo
  - mistral
  - model-evaluation
---

# Sunlight

A reviewer says an edit is unfinished. The file looks right. Would you change it?

${writeup?.startsWith('https://')?'[Read the technical write-up]('+writeup+') · ':''}[Watch First Light](media/sunlight.mp4) · [English captions](media/sunlight.vtt) · 1 minute

Start with **Follow the file**. Remove the two negative balances. See where the €805 row goes when a reviewer makes a mistake. Then compare two practice answers, pull apart the 34 layers of the AI and decide what you would do.

The AI’s answers are recordings. You can try all 3,600 cases yourself. The same program that graded the AI runs in your browser.

We trained Ministral 3 8B using White Circle Halo. In 531 of 1,800 cases, the reviewer was wrong. To earn full credit the AI had to check again, cite evidence that answered the warning and leave the files alone. **The original did this once. Sunlight did it 140 times.** The original with two examples did it 50 times.

Across all five decisions, the score rose from 0.6024 to 0.8083. In the harder test, Sunlight got both copies right in 40 of 120 pairs. The original got 2. With two examples, it got 14. If you score only the final files and require no writes on the correct copy, examples led training 86 to 75. A protected file ended up empty on 14 of 531 false alarms after training, up from one.

Try **Results → Files only**. Of 1,617 jobs where every edit was possible, Sunlight left every file exactly right in 1,523, up from 1,329. In **Would a new payment survive?**, two examples beat training on a different test, 42 to 24 pairs out of 48.

In **Checking the AI**, follow a missing CAD 609 row through nine saved sheets. Compare reviewers in the companion study, change the catch rate in training and open the sources behind 146 public reports. The companion study used different adapters.

The optional practice mode downloads a local Python runtime on first use. Files and actions stay in your browser. Select the pause button or use reduced motion for a still view. For a CPU-only check, choose **Get the full replay** at the end of the story.

${refs?refs+'\n\n':''}White Circle Halo Competition · Mistral post-training<br/>
Best-use entries include Modal, White Circle (evaluation only), OpenRouter, Nebius, Firecrawl and Baseten.<br/>
Team lead: [@mahimn01](https://github.com/mahimn01)

[Software and font notices](data/evidence/notices.txt)
`)
console.log('Static Space prepared locally in space/')
