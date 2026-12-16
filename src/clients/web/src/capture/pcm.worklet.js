// Capture mono PCM16 in 250 ms packets at the AudioContext sample rate.
class PcmCapture extends AudioWorkletProcessor {
  buffer = new Int16Array(4000)
  offset = 0

  process(inputs) {
    const samples = inputs[0]?.[0]
    if (!samples) return true
    for (const sample of samples) {
      this.buffer[this.offset++] = Math.max(-32768, Math.min(32767, Math.round(sample * 32768)))
      if (this.offset === this.buffer.length) {
        this.port.postMessage(this.buffer.buffer, [this.buffer.buffer])
        this.buffer = new Int16Array(4000)
        this.offset = 0
      }
    }
    return true
  }
}
registerProcessor('pcm-capture', PcmCapture)
