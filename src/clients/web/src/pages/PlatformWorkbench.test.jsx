// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import PlaygroundPage from './playground/PlaygroundPage.jsx'
import SessionWorkbench from './playground/SessionWorkbench.jsx'
import { sharedCaptureManager } from "../capture/captureManager.js"
import SettingsPage from './playground/RuntimeSettings.jsx'
import { LanguageContext, translateText } from '../i18n.jsx'

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  window.localStorage.clear()
})

const en = { language: 'en', t: (text, params) => translateText('en', text, params) }
const wrap = (el) => <LanguageContext.Provider value={en}>{el}</LanguageContext.Provider>

describe('LightMem-Ego Platform v2 Workbench UI', () => {
  it('shows a composer before creating a session and keeps hosted models keyless', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (url) => {
      const target = String(url)
      if (target.endsWith('/v2/capabilities')) {
        return new Response(JSON.stringify({
          status: 'ok',
          harnesses: [
            { id: 'em2mem_online', name: 'EM²Mem Online', version: '1.0.0', description: 'Three-tier memory', supports_memory_graph: true },
            { id: 'streamharness', name: 'StreamHarness', version: '0.1.0', description: 'Proactive agent', supports_proactive: true, supports_tasks: true }
          ],
          models: [{ id: 'gpt-4o-mini', name: 'GPT-4o Mini', provider: 'openai_compatible', available: true }],
          transports: [{ id: 'http_frame_audio', name: 'HTTP Frame + Audio' }],
          devices: [{ id: 'browser', name: 'Web Browser Client' }],
          profiles: [
            { id: 'streaming_agent', name: 'Streaming Proactive Agent', harness: 'streamharness', model: 'gpt-4o-mini', description: 'Proactive profile', source: { device: 'browser', transport: 'http_frame_audio' }, runtime: { proactive: true } }
          ]
        }))
      }
      if (target.endsWith('/v2/sessions')) {
        return new Response(JSON.stringify({ status: 'ok', sessions: [] }))
      }
      if (target.endsWith('/v2/models/check')) {
        return new Response(JSON.stringify({ status: 'ok', compatible: true, errors: [], warnings: [] }))
      }
      return new Response(JSON.stringify({ status: 'ok' }))
    })

    render(wrap(<PlaygroundPage onLaunchHarness={vi.fn()} onOpenSession={vi.fn()} />))
    expect(await screen.findByRole('option', {name:'StreamHarness'})).toBeTruthy()
    expect(screen.getByRole('button',{name:'Ask'})).toBeTruthy()
    expect(screen.getByLabelText('Harness').value).toBe('em2mem_online')
    fireEvent.click(screen.getByRole('button',{name:'Settings'}))
    expect(screen.queryByLabelText('Session API key')).toBeNull()
    expect(screen.getByLabelText('Backbone Model').value).toBe('gpt-4o-mini')
  })

  it('opens a StreamHarness session from Playground and answers a query', async () => {
    let tasks = []
    let events = []
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (url, opts = {}) => {
      const target = String(url)
      const method = opts.method || 'GET'
      if (target.endsWith('/v2/models/check')) return Response.json({ compatible: true })
      if (target.endsWith('/v2/capabilities')) {
        return new Response(JSON.stringify({
          harnesses: [{ id: 'streamharness', name: 'StreamHarness' }],
          models: [{ id: 'gpt-4o-mini', name: 'GPT-4o Mini', provider: 'openai_compatible', available: true }]
        }))
      }
      if (target.endsWith('/v2/sessions') && method === 'POST') {
        return new Response(JSON.stringify({
          status: 'ok',
          session: { session_id: 'sess_ligh_test01', harness_id: 'streamharness', model_id: 'gpt-4o-mini',
            capabilities: { name: 'StreamHarness', supports_tasks: true, supports_memory_read: true } }
        }))
      }
      if (target.includes('/tasks') && method === 'POST') {
        const body = JSON.parse(opts.body)
        const task = { task_id: 'task_1', status: 'active', trigger_count: 0, ...body }
        tasks = [task]
        return new Response(JSON.stringify({ status: 'ok', task }))
      }
      if (target.includes('/tasks')) {
        return new Response(JSON.stringify({ status: 'ok', tasks }))
      }
      if (target.includes('/memories')) {
        return new Response(JSON.stringify({ status: 'ok', memories: [{ memory_id: 'm1', tier: 'evidence', content: 'Keys on desk' }] }))
      }
      if (target.includes('/events')) {
        return new Response(JSON.stringify({ status: 'ok', events }))
      }
      if (target.includes('/stream/metrics')) {
        return new Response(JSON.stringify({ status: 'ok', runtime: { metrics: { observations_received: 1, observations_dropped: 0, proactive_alerts_emitted: 1, ingest_latency_p95_ms: 12, queries_answered: 1, query_latency_p95_ms: 210 } } }))
      }
      if (target.includes('/query') && method === 'POST') {
        return new Response(JSON.stringify({
          status: 'ok',
          answer: 'Your keys are on the wooden desk.',
          model_used: 'gpt-4o-mini',
          latency_ms: 210,
          evidence: [{ evidence_id: 'm1', summary: 'Keys on desk' }],
          metadata: { sent_image_count: 1, evidence_frames: [{ path: 'current/frames/test 1.jpg', timestamp: 1 }] }
        }))
      }
      return new Response(JSON.stringify({ status: 'ok' }))
    })

    const open = vi.fn()
    render(wrap(<PlaygroundPage onOpenSession={open} />))
    await screen.findByRole('option',{name:'StreamHarness'})
    expect(open).not.toHaveBeenCalled()
    const qInput = screen.getByPlaceholderText(/Ask about recent scenes/i)
    fireEvent.change(qInput, { target: { value: 'Where are my keys?' } })
    fireEvent.click(screen.getByRole('button', { name: /^Ask$/i }))
    expect(await screen.findByText('Your keys are on the wooden desk.')).toBeTruthy()
    expect(open).toHaveBeenCalledOnce()
    expect(screen.getByAltText('Evidence frame').getAttribute('src')).toBe('/api/v2/sessions/sess_ligh_test01/media/current/frames/test%201.jpg')
  })

  it('applies sampling settings without exposing endpoint or credential controls', () => {
    const original = sharedCaptureManager.getState().profile
    const {container} = render(wrap(<SettingsPage />))
    expect(container.querySelector('input:not([type=number])')).toBeNull()
    fireEvent.change(screen.getByLabelText('Target FPS'), {target: {value:'1.5'}})
    fireEvent.click(screen.getByText('Apply Capture Profile'))
    expect(sharedCaptureManager.getState().profile.targetFps).toBe(1.5)
    expect(screen.getByText('Capture settings applied.')).toBeTruthy()
    sharedCaptureManager.updateProfile(original)
  })
})

it('limits a direct streaming session to its negotiated controls and subscribes to partial replies', async () => {
  const calls = []
  const handlers = {}
  const source = globalThis.EventSource
  globalThis.EventSource = class {
    addEventListener(name, fn) { handlers[name] = fn }
    close() {}
  }
  vi.spyOn(globalThis, 'fetch').mockImplementation(async url => {
    calls.push(String(url))
    return new Response(JSON.stringify({ models: [], events: [] }))
  })
  try {
    const session = { session_id: 'live-1', harness_id: 'api_stream', model_id: 'test',
      capabilities: { name: 'Streaming API', supports_tasks: false, supports_memory_read: false,
        modalities: ['text', 'image', 'audio'], metadata: { native_streaming: true } } }
    render(wrap(<SessionWorkbench initialSession={session} />))
    expect(await screen.findByText('Stream microphone')).toBeTruthy()
    expect(screen.queryByText('Session Memories')).toBeNull()
    expect(screen.queryByText('Evaluate Proactive')).toBeNull()
    expect(calls.filter(path => /\/(tasks|memories)$/.test(path))).toEqual([])
    expect(handlers['agent.response.delta']).toBeTypeOf('function')
  } finally {
    globalThis.EventSource = source
  }
})

it('limits Streaming API to native models and starts a hosted Live session without credentials', async () => {
  const onOpen = vi.fn()
  const caps = {
    harnesses: [{ id: 'api_stream', name: 'Streaming API', metadata: { providers: ['openai_compatible', 'gemini_live'] } }],
    models: [{ id: 'gpt-4o-mini', name: 'GPT', provider: 'openai_compatible' },
      { id: 'live-test', name: 'Live', provider: 'gemini_live', native_streaming: true, available: true },
      { id: 'future', name: 'MiniCPM', provider: 'minicpm', native_streaming: true, metadata:{planned:true}, available:false }],
    transports: [{ id: 'http_frame_audio', name: 'Frame' }], devices: [{ id: 'browser', name: 'Browser' }]
  }
  let created
  vi.spyOn(globalThis, 'fetch').mockImplementation(async (url, opts) => {
    let data = { compatible: true, sessions: [] }
    if (url.endsWith('/capabilities')) data = caps
    if (url.endsWith('/sessions') && opts.method === 'POST') {
      created = JSON.parse(opts.body)
      data = { session: { ...created, session_id: 'live-2' } }
    }
    return new Response(JSON.stringify(data))
  })
  render(wrap(<PlaygroundPage onOpenSession={onOpen} />))
  await screen.findByRole('option',{name:'Streaming API'})
  fireEvent.click(screen.getByRole('button',{name:'Settings'}))
  expect(screen.queryByLabelText('Session API key')).toBeNull()
  expect(screen.getByLabelText('Backbone Model').value).toBe('live-test')
  expect(screen.getByRole('option', {name:'MiniCPM · Planned'}).disabled).toBe(true)
  expect(screen.queryByRole('option', {name:'GPT'})).toBeNull()
  fireEvent.click(screen.getByText('Create & Open Session'))
  await waitFor(() => expect(onOpen).toHaveBeenCalledOnce())
  expect(created).toMatchObject({ harness_id: 'api_stream', model_id: 'live-test',
    runtime: { proactive: false, memory: false } })
  expect(created).not.toHaveProperty('api_key')
  expect(created).not.toHaveProperty('base_url')
})

it('selects cockpit replay for simulated Auto and accepts a single camera', async () => {
  const caps = {
    harnesses: [
      {id:'streamharness',name:'StreamHarness'},
      {id:'streamharness_auto', name:'StreamHarness-Auto', supported_transports:['http_frame_audio'],
        metadata:{simulation:true,default_source:'cockpit'}}
    ],
    models:[{id:'gpt-4o-mini',name:'GPT',provider:'openai_compatible',available:true}]
  }
  vi.spyOn(globalThis,'fetch').mockImplementation(async url=>Response.json(url.endsWith('/capabilities')?caps:{}))
  const create = vi.fn(()=>'blob:example')
  const revoke = vi.fn()
  vi.stubGlobal('URL',class extends URL {
    static createObjectURL = create
    static revokeObjectURL = revoke
  })
  vi.spyOn(HTMLMediaElement.prototype,'pause').mockImplementation(()=>{})
  const {container} = render(wrap(<PlaygroundPage/>))
  await screen.findByRole('option',{name:/StreamHarness-Auto/})
  fireEvent.change(screen.getByLabelText('Harness'), {target:{value:'streamharness_auto'}})
  expect(screen.getByLabelText('Input Source').value).toBe('cockpit')
  expect(container.querySelectorAll('.feed-add input')).toHaveLength(3)
  fireEvent.change(screen.getByLabelText('Front camera'),{target:{files:[new File(['test'],'test.mp4')]}})
  expect(create).toHaveBeenCalledOnce()
  expect(container.querySelectorAll('.views-1 video')).toHaveLength(1)
  fireEvent.click(screen.getByLabelText('Remove Front camera'))
  expect(revoke).toHaveBeenCalledWith('blob:example')
  expect(container.querySelectorAll('.feed-add input')).toHaveLength(3)
})

it('uses the server model list and reports local unavailability only on use', async () => {
  const caps = {
    harnesses: [{id:'streamharness',name:'StreamHarness',default_model:'qwen3-vl-plus',
      metadata:{model_ids:['qwen3-vl-plus','local']}}],
    models:[
      {id:'gpt-4o-mini',name:'GPT',provider:'openai_compatible',available:true},
      {id:'qwen3-vl-plus',name:'Qwen3-VL Plus',provider:'openai_compatible',available:true},
      {id:'local',name:'Qwen · Local',provider:'qwen_vl',available:false}
    ]
  }
  vi.spyOn(globalThis,'fetch').mockImplementation(async url=>Response.json(url.endsWith('/capabilities')?caps:{}))
  render(wrap(<PlaygroundPage/>))
  await screen.findByRole('option',{name:'StreamHarness'})
  fireEvent.click(screen.getByRole('button',{name:'Settings'}))
  const choice=screen.getByLabelText('Backbone Model')
  expect(choice.value).toBe('qwen3-vl-plus')
  expect(screen.queryByRole('option',{name:'GPT'})).toBeNull()
  expect(screen.getByRole('option',{name:'Qwen · Local'}).disabled).toBe(false)
  fireEvent.change(choice,{target:{value:'local'}})
  expect(screen.queryByText(/model is unavailable/i)).toBeNull()
  fireEvent.click(screen.getByText('Create & Open Session'))
  expect((await screen.findAllByText(/model is unavailable/i)).length).toBeGreaterThan(0)
  expect(fetch.mock.calls.some(([url,opt])=>url.endsWith('/sessions') && opt?.method==='POST')).toBe(false)
})

it('shows EM²Mem tokens before HTTP completion and clears a failed attempt', async () => {
  const handlers = {}
  vi.stubGlobal('EventSource', class {
    addEventListener(name, fn) { handlers[name] = fn }
    close() {}
  })
  let complete
  vi.spyOn(globalThis, 'fetch').mockImplementation(async url => {
    if (String(url).includes('/query')) {
      return new Promise(resolve => { complete = resolve })
    }
    return new Response(JSON.stringify({ models: [], events: [] }))
  })
  const session = { session_id: 'test', harness_id: 'em2mem_online',
    capabilities: { name: 'EM²Mem', modalities: ['text'] } }
  render(wrap(<SessionWorkbench initialSession={session} source="text" />))
  fireEvent.change(screen.getByPlaceholderText(/Ask about recent scenes/i), { target: { value: 'What happened?' } })
  fireEvent.click(screen.getByRole('button', { name: 'Ask' }))
  await waitFor(() => expect(complete).toBeTypeOf('function'))
  const delta = (id, text, reset=false) => act(() => {
    const event_type = 'agent.response.delta'
    handlers[event_type]({ data: JSON.stringify({event_id:id, event_type, payload:{text, reset}}) })
  })
  delta('a', 'First attempt')
  expect(screen.getByText('First attempt')).toBeTruthy()
  delta('b', 'Fresh', true)
  delta('c', ' evidence')
  expect(screen.queryByText('First attempt')).toBeNull()
  expect(screen.getByText('Fresh evidence')).toBeTruthy()
  complete(new Response(JSON.stringify({answer:'Final answer',latency_ms:200})))
  expect(await screen.findByText('Final answer')).toBeTruthy()
  expect(screen.queryByText('Fresh evidence')).toBeNull()
})
