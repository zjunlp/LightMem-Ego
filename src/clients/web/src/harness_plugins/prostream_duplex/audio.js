import worklet from '../../capture/pcm.worklet.js?url'

export class DuplexAudio {
  constructor(onPlaying) {
    this.onPlaying = onPlaying
    this.nodes = new Set()
    this.next = 0
    this.enabled = false
    this.microphone = null
  }

  async enable() {
    this.context ??= new AudioContext()
    await this.context.resume()
    this.enabled = true
  }

  play({ pcm, rate }) {
    if (!this.enabled || !this.context) return
    const bytes = Uint8Array.from(atob(pcm), c => c.charCodeAt(0))
    const samples = new Int16Array(bytes.buffer)
    if (!samples.length) return
    const audio = this.context.createBuffer(1, samples.length, rate)
    const out = audio.getChannelData(0)
    for (let i = 0; i < samples.length; ++i) out[i] = samples[i] / 32768
    const node = this.context.createBufferSource()
    node.buffer = audio
    node.connect(this.context.destination)
    this.nodes.add(node)
    node.onended = () => {
      node.disconnect()
      if (this.nodes.delete(node) && !this.nodes.size) this.onPlaying(false)
    }
    const start = Math.max(this.next, this.context.currentTime + 0.012)
    this.next = start + audio.duration
    node.start(start)
    this.onPlaying(true)
  }

  cut() {
    for (const node of this.nodes) { node.onended = null; node.stop(); node.disconnect() }
    this.nodes.clear()
    this.next = 0
    this.onPlaying(false)
  }

  async listen(send, onStop) {
    if (this.microphone) return
    const mic = this.microphone = {}
    try {
      const context = mic.context = new AudioContext({ sampleRate: 16000 })
      await context.audioWorklet.addModule(worklet)
      if (this.microphone !== mic) return
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      })
      if (this.microphone !== mic) {
        stream.getTracks().forEach(track => track.stop())
        return
      }
      mic.media = stream
      stream.getAudioTracks()[0].onended = () => onStop(false)
      // Send a 32 ms VAD window per packet, independent of video sampling.
      const node = mic.node = new AudioWorkletNode(context, 'pcm-capture', {
        numberOfOutputs: 0, processorOptions: { samples: 512 },
      })
      node.port.onmessage = ({ data }) => {
        if (this.microphone === mic && !send(context.currentTime, data)) onStop(true)
      }
      context.createMediaStreamSource(stream).connect(node)
      await context.resume()
    } catch (error) {
      this.stopListening()
      throw error
    }
  }

  stopListening() {
    const mic = this.microphone
    this.microphone = null
    if (mic?.node) { mic.node.port.onmessage = null; mic.node.disconnect() }
    mic?.media?.getTracks().forEach(track => track.stop())
    mic?.context?.close()
  }

  dispose() {
    this.enabled = false
    this.cut()
    this.stopListening()
    this.context?.close()
    this.context = null
  }
}
