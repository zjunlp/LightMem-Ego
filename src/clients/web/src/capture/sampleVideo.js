import { sharedCaptureManager } from './captureManager.js'

export async function sampleVideo(el, label) {
  if (!el || el.readyState < 2) return null
  const canvas = document.createElement('canvas')
  const {width,height}=sharedCaptureManager.getState().profile
  const scale=Math.min(1,width/el.videoWidth,height/el.videoHeight)
  canvas.width = Math.max(1,Math.round(el.videoWidth*scale))
  canvas.height = Math.max(1,Math.round(el.videoHeight*scale))
  canvas.getContext('2d').drawImage(el,0,0,canvas.width,canvas.height)
  // Keep camera provenance visible to providers that flatten image arrays.
  if (label) {
    const ctx=canvas.getContext('2d')
    const size=Math.max(10,Math.round(canvas.width/45))
    ctx.font='600 '+size+'px sans-serif'
    ctx.fillStyle='#071528bb'
    ctx.fillRect(0,0,ctx.measureText(label).width+size,1.65*size)
    ctx.fillStyle='white'
    ctx.fillText(label,size*.5,size*1.17)
  }
  return new Promise(resolve=>canvas.toBlob(resolve,'image/jpeg',sharedCaptureManager.getState().profile.quality))
}
