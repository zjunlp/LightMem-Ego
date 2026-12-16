/**
 * Shared CaptureManager decoupled from any specific Harness or page route.
 * Keeps active camera capture alive across tab switches until explicitly stopped.
 */
export class CaptureManager {
  constructor() {
    this.mediaStream = null
    this.canvas = null
    this.video = null
    this.sequenceId = 0
    this.listeners = new Set()
    this.profile = {
      targetFps: 1,
      width: 1280,
      height: 720,
      quality: 0.8
    }
  }

  subscribe(listener) {
    this.listeners.add(listener)
    return () => this.listeners.delete(listener)
  }

  notify() {
    const state = this.getState()
    for (const fn of this.listeners) {
      fn(state)
    }
  }

  getState() {
    return {
      active: Boolean(this.mediaStream),
      profile: { ...this.profile },
      sequenceId: this.sequenceId
    }
  }

  updateProfile(patch = {}) {
    this.profile = { ...this.profile, ...patch }
    this.notify()
  }

  async startCamera(videoElement = null) {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('Browser camera capture requires HTTPS or localhost.')
    }
    if (!this.mediaStream) {
      this.mediaStream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: this.profile.width },
          height: { ideal: this.profile.height }
        },
        audio: false
      })
    }
    if (videoElement) {
      this.attachVideo(videoElement)
    }
    this.notify()
    return this.mediaStream
  }

  attachVideo(videoElement) {
    this.video = videoElement
    if (videoElement && this.mediaStream) {
      videoElement.srcObject = this.mediaStream
      videoElement.play?.().catch(() => {})
    }
  }

  async captureFrameBlob() {
    if (!this.video || !this.mediaStream || this.video.readyState < 2) {
      return null
    }
    if (!this.canvas) {
      this.canvas = document.createElement('canvas')
    }
    const width = this.video.videoWidth || this.profile.width
    const height = this.video.videoHeight || this.profile.height
    this.canvas.width = width
    this.canvas.height = height
    const ctx = this.canvas.getContext('2d')
    ctx.drawImage(this.video, 0, 0, width, height)
    const seq = ++this.sequenceId
    const blob = await new Promise((resolve) =>
      this.canvas.toBlob((b) => resolve(b), 'image/jpeg', this.profile.quality)
    )
    if (!blob) return null
    return {
      blob,
      sequenceId: seq,
      sourceTimestampNs: Math.round(performance.now() * 1e6),
      width,
      height
    }
  }

  stopCamera() {
    if (this.mediaStream) {
      for (const track of this.mediaStream.getTracks()) {
        track.stop()
      }
      this.mediaStream = null
    }
    if (this.video) {
      this.video.srcObject = null
    }
    this.notify()
  }
}

export const sharedCaptureManager = new CaptureManager()
