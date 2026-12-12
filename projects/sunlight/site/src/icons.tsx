import type { CSSProperties } from 'react'

export function SolarMark({size=26}: {size?:number}) {
  return <svg width={size} height={size} viewBox="0 0 32 32" fill="none" aria-hidden="true">
    <g transform="rotate(-18 16 16)" fill="currentColor">
      {Array.from({length:9},(_,i)=>{
        const y=(i-4)*3.23, half=Math.sqrt(15*15-y*y)
        return <rect key={i} x={16-half} width={2*half} y={16+y-1.08} height="2.16" rx="1.08" />
      })}
    </g>
  </svg>
}

export function Icon({name,size=18,style}:{name:'arrow'|'down'|'open'|'left'|'close'|'pause'|'play'|'menu'|'plus'|'minus'|'copy'|'check'|'search'|'drag'|'shuffle'|'expand'|'lock'|'download',size?:number,style?:CSSProperties}) {
  const paths = {
    arrow:'M4 12h16m-7-7 7 7-7 7',down:'M12 4v16m-7-7 7 7 7-7',
    open:'M5 19 19 5M6 5h13v13',left:'M20 12H4m7-7-7 7 7 7',
    close:'M5 5l14 14M5 19 19 5',pause:'M8 5v14M16 5v14',play:'M7 4l13 8-13 8Z',
    menu:'M3 8h18M3 16h18',plus:'M12 4v16M4 12h16',minus:'M4 12h16',
    copy:'M6 7h13v14H6zM10 3H2v13',check:'M4 13l5 5L20 6',
    search:'M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0Zm-2 5 6 6',
    drag:'M3 12c0-3 4-5 9-5s9 2 9 5-4 5-9 5-8-2-9-4m4-3-4 3-2-4',
    shuffle:'M3 6h2c5 0 7 12 13 12h3l-3-3m3 3-3 3M3 18h2c2 0 3-1 4-3m5-6c2-3 3-3 7-3l-3-3m3 3-3 3',
    expand:'M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6',
    lock:'M5 10h14v11H5zM8 10V7a4 4 0 0 1 8 0v3M12 14v3',
    download:'M4 15v5h16v-5M12 3v12m-5-5 5 5 5-5',
  }
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={name==='pause'?2.8:1.65} strokeLinecap="round" strokeLinejoin="round" style={style} aria-hidden="true"><path d={paths[name]} /></svg>
}
