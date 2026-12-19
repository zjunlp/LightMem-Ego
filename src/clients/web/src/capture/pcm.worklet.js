// Capture mono PCM16 in 250 ms packets or 32 ms VAD windows at the AudioContext sample rate.
class PcmCapture extends AudioWorkletProcessor {
  constructor(options) {
    super()
    this.samples = options?.processorOptions?.samples === 512 ? 512 : 4000
    this.buffer = new Int16Array(this.samples)
  }
  offset = 0

  process(inputs) {
    const samples = inputs[0]?.[0]
    if (!samples) return true
    for (const sample of samples) {
      this.buffer[this.offset++] = Math.max(-32768, Math.min(32767, Math.round(sample * 32768)))
      if (this.offset === this.buffer.length) {
        this.port.postMessage(this.buffer.buffer, [this.buffer.buffer])
        this.buffer = new Int16Array(this.samples)
        this.offset = 0
      }
    }
    return true
  }
}
registerProcessor('pcm-capture', PcmCapture)
