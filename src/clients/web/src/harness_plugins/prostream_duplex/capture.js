import { sharedCaptureManager } from '../../capture/captureManager.js'

export async function captureImage(video) {
  if (!video || video.readyState < 2 || !video.videoWidth || video.seeking) return null
  const { width, height, quality } = sharedCaptureManager.getState().profile
  const canvas = document.createElement('canvas')
  // The local V4.3 vision encoder uses a maximum long side of 504 pixels.
  const ratio = Math.min(1, width / video.videoWidth, height / video.videoHeight,
    504 / Math.max(video.videoWidth, video.videoHeight))
  canvas.width = Math.round(video.videoWidth * ratio)
  canvas.height = Math.round(video.videoHeight * ratio)
  canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height)
  const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', quality))
  return blob?.arrayBuffer()
}

export async function camera(source) {
  if (source === 'screen') return navigator.mediaDevices.getDisplayMedia({ video: true, audio: false })
  const { width, height } = sharedCaptureManager.getState().profile
  return navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: width }, height: { ideal: height } }, audio: false,
  })
}
