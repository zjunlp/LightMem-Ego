import { useEffect, useRef, useState } from 'react'
import { buildPlatformUrl } from '../../api/platformApi.js'
import { sharedCaptureManager } from '../../capture/captureManager.js'
import { camera, captureImage } from './capture.js'

export function useVideo(source, duplex) {
  const live = source === 'camera' || source === 'screen'
  const video = useRef(null)
  const [url, setUrl] = useState(source === 'sample' ? buildPlatformUrl('/v2/duplex/sample') : '')
  const [active, setActive] = useState(false)
  const [target, setFps] = useState(sharedCaptureManager.getState().profile.targetFps)
  const fps = Math.min(5, Math.max(0.2, target))
  const state = useRef({ version: 0, last: -1 })
  const media = useRef(null)
  const running = useRef(false)

  function reset() {
    state.current = { version: state.current.version + 1, last: -1 }
    duplex.reset()
  }

  function pause() {
    running.current = false
    setActive(false)
    video.current?.pause()
    if (media.current) {
      media.current.getTracks().forEach(track => track.stop())
      media.current = null
      if (video.current) video.current.srcObject = null
    }
  }

  useEffect(() => {
    const unsubscribe = sharedCaptureManager.subscribe(({ profile }) => setFps(profile.targetFps))
    return () => { unsubscribe(); pause() }
  }, [])
  useEffect(() => () => { if (url.startsWith('blob:')) URL.revokeObjectURL(url) }, [url])
  useEffect(() => {
    if (duplex.phase !== 'idle') return
    pause()
    state.current = { version: state.current.version + 1, last: -1 }
  }, [duplex.phase])

  async function sample(client, snapshot = false) {
    const cur = state.current
    if (cur.pending) return cur.pending
    const el = video.current
    if (!el || !client) return
    const seconds = el.currentTime
    if (seconds <= cur.last || el.seeking || (snapshot && cur.last >= 0 && seconds - cur.last < 0.5)) return
    cur.pending = captureImage(el).then(bytes => {
      if (!bytes || cur !== state.current || !video.current || el.seeking) return
      if (client.media(snapshot ? 4 : 1, seconds, bytes)) cur.last = seconds
    }).finally(() => { cur.pending = null })
    return cur.pending
  }

  useEffect(() => {
    if (!active) return
    const send = () => {
      if (!running.current || video.current?.paused) return
      sample(duplex.socket.current).catch(error => duplex.setError(error.message))
    }
    send()
    const timer = setInterval(send, 1000 / fps)
    return () => clearInterval(timer)
  }, [active, fps])

  async function run() {
    if (active) return pause()
    // Display capture must be requested directly in the click gesture.
    if (live && !media.current) {
      const stream = await camera(source)
      if (!video.current) { stream.getTracks().forEach(track => track.stop()); return }
      media.current = stream
      stream.getVideoTracks()[0].onended = pause
      video.current.srcObject = stream
      if (state.current.last >= 0) reset()
    }
    try {
      await duplex.connect()
      if (!video.current || (live && !media.current)) return
      if (video.current.ended) video.current.currentTime = 0
      await video.current.play()
      running.current = true
      setActive(true)
    } catch (error) {
      pause()
      throw error
    }
  }

  function load(file) {
    if (!file) return
    pause(); reset()
    setUrl(URL.createObjectURL(file))
  }

  async function ask(text) {
    const client = await duplex.connect()
    await sample(client, true)
    client.send('query', { text })
  }

  return { active, live, video, url, fps, run, load, ask, reset,
    onPause: () => { if (!live) setActive(false) },
    onPlay: () => { if (running.current) setActive(true) },
    onSeek: () => {
      if (live) return
      if (state.current.last >= 0 && video.current.currentTime <= state.current.last) reset()
      if (active) sample(duplex.socket.current).catch(error => duplex.setError(error.message))
    },
    ended: () => { running.current = false; setActive(false) } }
}
