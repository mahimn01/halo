// Public links are optional until publication. An export can supply them in the
// HTML head so the Space, single-file copy and JS bundle stay in sync.
const env = import.meta.env
function address(key:string, value?:string){
  const url=value || document.querySelector<HTMLMetaElement>('meta[name="sunlight-'+key+'"]')?.content
  return url?.startsWith('https://')?url:undefined
}
export const writeup = address('study',env.VITE_STUDY_URL)
export const links = [
  ['Technical write-up', writeup],
  ['GitHub', address('code',env.VITE_CODE_URL)],
  ['Model', address('model',env.VITE_MODEL_URL)],
  ['Training data', address('data',env.VITE_DATA_URL)],
  ['Project post', address('post',env.VITE_POST_URL)],
] as const
export const team = '@mahimn01'
