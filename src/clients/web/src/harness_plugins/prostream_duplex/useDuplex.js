import { useEffect, useRef, useState } from 'react'
import { connectDuplex } from '../../transport/duplexClient.js'
import { stopPlatformSession } from '../../api/platformApi.js'
import { DuplexAudio } from './audio.js'
import { TRACE_LIMIT } from './Decisions.jsx'

export function updateConversation(rows, kind, payload) {
  if (kind === 'duplex.interrupt') {
    return rows.map(row => payload.turns.includes(row.turn) ? { ...row, interrupted: true } : row)
  }
  if (kind === 'duplex.question') {
    return [...rows.slice(-99), { ...payload, question: payload.text, lane: 'query', text: '' }]
  }
  if (kind !== 'agent.response.delta' && kind !== 'duplex.turn') return rows
  if (payload.muted || (payload.lane === 'watch' && ['silence', 'suppress'].includes(payload.action))) return rows
  const current = rows.find(row => row.turn === payload.turn)
  if (current?.interrupted) return rows
  const text = kind === 'agent.response.delta' ? (current?.text || '') + payload.text : payload.text
  const entry = { ...current, ...payload, text, final: kind === 'duplex.turn' }
  return current ? rows.map(row => row === current ? entry : row) : [...rows.slice(-99), entry]
}

const EMPTY = { frames: 0, skipped: 0, first: null, control: null, context: 0 }

export function useDuplex({ initialSession, ensureSession, onDisconnect }, watch, zh) {
  const [phase, setPhase] = useState('idle')
  const [error, setError] = useState('')
  const [rows, setRows] = useState([])
  const [decisions, setDecisions] = useState([])
  const [metrics, setMetrics] = useState(EMPTY)
  const [memoryRevision, setMemoryRevision] = useState('')
  const [speaking, setSpeaking] = useState(false)
  const [listening, setListening] = useState(false)
  const [transcript, setTranscript] = useState('')
  const [mic, setMic] = useState(false)
  const [voice, setVoice] = useState(false)
  const audio = useRef(null)
  if (!audio.current) audio.current = new DuplexAudio(setSpeaking)
  const socket = useRef(null)
  const cutting = useRef(false)
  const mounted = useRef(true)
  const instruction = useRef(watch)
  const activeRule = useRef(watch)
  instruction.current = watch
  const sessionId = initialSession?.session_id

  function onEvent(event) {
    const kind = event.event_type || event.type
    const p = event.payload || event
    if (kind === 'duplex.audio') {
      if (!cutting.current) audio.current.play(p)
      return
    }
    if (kind === 'duplex.interrupt') {
      audio.current.cut()
      cutting.current = false
      setListening(false)
      setTranscript('')
    }
    if (kind === 'duplex.watch') {
      activeRule.current = p.instruction
      setMemoryRevision(p.generation)
    }
    if (kind === 'duplex.turn' && p.action === 'answer') setMemoryRevision(p.turn)
    if (kind === 'duplex.speech') setListening(p.active)
    if (kind === 'duplex.transcript') setTranscript(p.final ? '' : p.text)
    if (kind === 'duplex.error' || kind === 'control.error') setError(p.message || p.error)
    if (kind === 'ingest.ack') {
      if (!p.accepted) setError(p.reason || p.status)
      else setMetrics(old => ({ ...old, frames: old.frames + 1, skipped: old.skipped + Number(p.status === 'coalesced') }))
    }
    if (kind === 'agent.response.delta') setMetrics(old => ({ ...old, first: p.first_ms }))
    if (kind === 'duplex.turn' && p.lane === 'watch') {
      const item = { ...p, watch: activeRule.current }
      setDecisions(old => [...old.slice(1 - TRACE_LIMIT), item])
      setMetrics(old => ({ ...old, context: p.metrics.kv_tokens, control: p.metrics.control_ms }))
    }
    if (kind === 'duplex.turn' && !p.muted && ['invalid_action', 'truncated_action'].includes(p.action)) {
      audio.current.cut()
    }
    setRows(old => updateConversation(old, kind, p))
  }

  function close() {
    const old = socket.current
    socket.current = null
    old?.close()
    audio.current.dispose()
    cutting.current = false
    setRows([]); setDecisions([]); setMetrics(EMPTY); setMemoryRevision('')
    setVoice(false); setMic(false); setListening(false); setTranscript('')
    setPhase('idle')
  }

  function attach(session) {
    if (socket.current?.id === session.session_id) return socket.current
    if (socket.current) close()
    setPhase('connecting')
    setMetrics(EMPTY); setRows([]); setDecisions([])
    const client = connectDuplex(session.session_id, event => {
      if (client !== socket.current) return
      if (event.event_type === 'stream.status' && event.payload.status === 'stopped') client.stopped = true
      if (event.type === 'ready') {
        setPhase('ready')
        client.send('watch', { text: instruction.current })
      }
      onEvent(event)
    }, () => {
      if (client !== socket.current) return
      close()
      onDisconnect()
      if (!client.stopped) setError(zh ? '实时会话已结束。可重新连接。' : 'Live session ended. You can reconnect.')
    })
    socket.current = client
    return client
  }

  useEffect(() => {
    mounted.current = true
    return () => { mounted.current = false; close() }
  }, [])
  useEffect(() => {
    if (!sessionId) {
      close()
      return
    }
    // Also handle a session created from the existing Settings drawer.
    attach(initialSession).ready.catch(() => {})
  }, [sessionId])

  async function connect() {
    setError('')
    if (!socket.current) {
      setPhase('connecting')
      let session
      try { session = await ensureSession() } catch (err) {
        setPhase('idle')
        throw err
      }
      if (!mounted.current) {
        await stopPlatformSession(session.session_id)
        throw new Error('Closed')
      }
      attach(session)
    }
    const client = socket.current
    await client.ready
    if (socket.current !== client) throw new Error('Closed')
    return client
  }

  function interrupt() {
    audio.current.cut()
    cutting.current = !!socket.current?.send('interrupt')
  }

  function stopMic(slow = false) {
    audio.current.stopListening()
    socket.current?.send('mic.stop')
    setMic(false)
    if (slow) setError(zh ? '音频链路拥塞，已暂停麦克风。' : 'Audio transport is congested. Microphone paused.')
  }

  async function toggleMic() {
    if (mic) return stopMic()
    const client = await connect()
    await audio.current.listen((t, bytes) => client.media(2, t, bytes), stopMic)
    setMic(!!audio.current.microphone)
  }

  async function toggleVoice() {
    if (!voice) await audio.current.enable()
    else { audio.current.enabled = false; audio.current.cut() }
    try {
      const client = await connect()
      client.send('voice', { enabled: !voice })
      setVoice(!voice)
    } catch (error) {
      audio.current.dispose()
      throw error
    }
  }

  function reset() {
    audio.current.cut()
    setRows([]); setDecisions([]); setMetrics(EMPTY); setError('')
    cutting.current = !!socket.current?.send('watch', { text: instruction.current, reset: true })
  }

  return { phase, rows, decisions, metrics, error, setError, speaking, listening, transcript, mic, voice,
    socket, connect, interrupt, toggleMic, toggleVoice, reset, memoryRevision }
}
