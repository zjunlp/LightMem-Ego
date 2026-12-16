import { useEffect, useRef, useState } from 'react'
import { Mic, MicOff } from 'lucide-react'
import processorUrl from './pcm.worklet.js?url'
import { ingestAudioObservation } from '../api/platformApi.js'
import { useLanguage } from '../i18n.jsx'

export default function LiveMicrophone({ sessionId, onError }) {
  const { t } = useLanguage()
  const current = useRef(null)
  const [active, setActive] = useState(false)
  const sequence = useRef(Date.now())

  function stop() {
    const capture = current.current
    current.current = null
    capture?.abort.abort()
    capture?.node?.disconnect()
    capture?.media?.getTracks().forEach(track => track.stop())
    capture?.context?.close()
    setActive(false)
  }

  useEffect(() => stop, [sessionId])

  async function start() {
    if (current.current) return
    const capture = { abort: new AbortController() }
    current.current = capture
    try {
      const context = capture.context = new AudioContext({ sampleRate: 16000 })
      await context.audioWorklet.addModule(processorUrl)
      if (current.current !== capture) return
      const media = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1 } })
      if (current.current !== capture) {
        media.getTracks().forEach(track => track.stop())
        return
      }
      capture.media = media
      const node = capture.node = new AudioWorkletNode(context, 'pcm-capture', { numberOfOutputs: 0 })
      let pending = false
      node.port.onmessage = async ({ data }) => {
        if (current.current !== capture) return
        if (pending) {
          stop()
          onError(t('Microphone paused. Audio uploads are too slow.'))
          return
        }
        pending = true
        try {
          const file = new File([data], 'chunk.pcm', { type: 'audio/pcm' })
          await ingestAudioObservation(sessionId, file, ++sequence.current, capture.abort.signal)
        } catch (err) {
          if (current.current === capture) { stop(); onError(err.message) }
        } finally {
          pending = false
        }
      }
      context.createMediaStreamSource(media).connect(node)
      await context.resume()
      if (current.current === capture) setActive(true)
    } catch (err) {
      if (current.current === capture) { stop(); onError(err.message) }
    }
  }

  return <button type="button" className="platform-btn secondary" onClick={active ? stop : start}>
    {active ? <MicOff size={14} /> : <Mic size={14} />}
    {active ? t('Stop microphone') : t('Stream microphone')}
  </button>
}
