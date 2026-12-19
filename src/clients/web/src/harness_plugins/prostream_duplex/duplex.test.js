import { describe, expect, it, vi } from 'vitest'
import { mediaPacket } from '../../transport/duplexClient.js'
import { modelsFor, sourcesFor, transportFor } from '../../pages/playground/catalog.js'
import { updateConversation } from './useDuplex.js'
import { DuplexAudio } from './audio.js'
import manifest from './manifest.jsx'

describe('private duplex workspace', () => {
  it('offers only the local compatible model and uses one full-duplex transport', () => {
    const h = { id: manifest.id, supported_transports: ['duplex_ws'], metadata: {
      providers: ['prostream'], model_ids: ['v43'], native_streaming: true, full_duplex: true,
    } }
    const local = { id: 'v43', native_streaming: true, provider: 'prostream' }
    expect(modelsFor({ models: [local, { id: 'other', native_streaming: true, metadata: { planned: true } }] }, h)).toEqual([local])
    const sources = sourcesFor(h, manifest, 'zh')
    expect(sources.map(x => x[0])).toEqual(['sample', 'file', 'camera', 'screen'])
    for (const [id] of sources) expect(transportFor(id, manifest)).toBe('duplex_ws')
  })

  it('encodes a network-order header without changing PCM bytes', () => {
    const data = new Uint8Array([0, 255, 2, 160])
    const frame = new DataView(mediaPacket(2, 65539, 3.125, data.buffer))
    expect(frame.getUint8(0)).toBe(2)
    expect(frame.getUint32(1)).toBe(65539)
    expect(frame.getFloat64(5)).toBe(3.125)
    expect(new Uint8Array(frame.buffer, 13)).toEqual(data)
  })

  it('does not resurrect interrupted replies or render muted watcher turns', () => {
    let rows = updateConversation([], 'duplex.question', { turn: 'q', text: 'What?' })
    rows = updateConversation(rows, 'agent.response.delta', { turn: 'q', text: 'I saw' })
    rows = updateConversation(rows, 'duplex.turn', { turn: 't', muted: true, text: 'motion' })
    rows = updateConversation(rows, 'duplex.interrupt', { turns: ['q'] })
    rows = updateConversation(rows, 'agent.response.delta', { turn: 'q', text: ' stale' })
    expect(rows).toHaveLength(1)
    expect(rows[0]).toMatchObject({ question: 'What?', text: 'I saw', interrupted: true })
  })

  it('preserves identical announcements and the exact raw decision for each turn', () => {
    let rows = []
    for (const turn of ['t1', 't2', 't3']) {
      const p = { turn, lane: 'watch', action: 'answer', text: 'opened', raw: '</response>opened<|im_end|>' }
      rows = updateConversation(rows, 'agent.response.delta', p)
      rows = updateConversation(rows, 'duplex.turn', p)
    }
    expect(rows.map(r => r.turn)).toEqual(['t1', 't2', 't3'])
    expect(rows.every(r => r.text === 'opened' && r.raw === '</response>opened<|im_end|>')).toBe(true)
  })

  it('stops all scheduled audio on a barge-in, even queued nodes', () => {
    const state = vi.fn()
    const audio = new DuplexAudio(state)
    const nodes = Array.from({ length: 2 }, () => ({ stop: vi.fn(), disconnect: vi.fn() }))
    nodes.forEach(n => audio.nodes.add(n))
    audio.next = 100
    audio.cut()
    for (const n of nodes) expect(n.stop).toHaveBeenCalledOnce()
    expect(audio.next).toBe(0)
    expect(audio.nodes.size).toBe(0)
    expect(state).toHaveBeenCalledWith(false)
  })
})
