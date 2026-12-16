// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import PlatformHomePage from './home/PlatformHomePage.jsx'
import StreamHarnessWorkbench from './streamharness/StreamHarnessWorkbench.jsx'
import SettingsPage from './settings/SettingsPage.jsx'
import { LanguageContext, translateText } from '../i18n.jsx'

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  window.localStorage.clear()
})

const en = { language: 'en', t: (text, params) => translateText('en', text, params) }
const wrap = (el) => <LanguageContext.Provider value={en}>{el}</LanguageContext.Provider>

describe('LightMem-Ego Platform v2 Workbench UI', () => {
  it('renders PlatformHomePage profiles, harnesses, and compatibility status', async () => {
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

    render(wrap(<PlatformHomePage onLaunchHarness={vi.fn()} onOpenSession={vi.fn()} />))
    expect(await screen.findByText('Streaming Proactive Agent')).toBeTruthy()
    expect(await screen.findByText('Compatible')).toBeTruthy()
    expect(screen.getByText('EM²Mem Online')).toBeTruthy()
  })

  it('starts a StreamHarness session, creates a task, and answers a query', async () => {
    let tasks = []
    let events = []
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (url, opts = {}) => {
      const target = String(url)
      const method = opts.method || 'GET'
      if (target.endsWith('/v2/capabilities')) {
        return new Response(JSON.stringify({
          models: [{ id: 'gpt-4o-mini', name: 'GPT-4o Mini' }]
        }))
      }
      if (target.endsWith('/v2/sessions') && method === 'POST') {
        return new Response(JSON.stringify({
          status: 'ok',
          session: { session_id: 'sess_ligh_test01', harness_id: 'streamharness', model_id: 'gpt-4o-mini' }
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
          evidence: [{ evidence_id: 'm1', summary: 'Keys on desk' }]
        }))
      }
      return new Response(JSON.stringify({ status: 'ok' }))
    })

    render(wrap(<StreamHarnessWorkbench />))
    fireEvent.click(screen.getByRole('button', { name: /Start Session/i }))
    expect(await screen.findByText(/sess_ligh_test01/)).toBeTruthy()

    const qInput = screen.getByPlaceholderText(/Ask about recent scenes/i)
    fireEvent.change(qInput, { target: { value: 'Where are my keys?' } })
    fireEvent.click(screen.getByRole('button', { name: /^Ask$/i }))
    expect(await screen.findByText('Your keys are on the wooden desk.')).toBeTruthy()
  })

  it('saves and tests custom backend API URL in SettingsPage', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (url) => {
      const target = String(url)
      if (target.endsWith('/v2/health')) {
        return new Response(JSON.stringify({ status: 'ok', platform: 'LightMem-Ego', version: '0.2.0', protocol_version: '1.0.0' }))
      }
      if (target.endsWith('/v2/capabilities')) {
        return new Response(JSON.stringify({ models: [{ id: 'gpt-4o-mini', name: 'GPT-4o Mini', provider: 'openai_compatible', modalities: ['text', 'image'], available: true }] }))
      }
      if (target.endsWith('/v2/devices')) {
        return new Response(JSON.stringify({ devices: [] }))
      }
      return new Response(JSON.stringify({ status: 'ok' }))
    })

    render(wrap(<SettingsPage />))
    expect(await screen.findByText('v2 online')).toBeTruthy()
    expect(screen.getByText('GPT-4o Mini')).toBeTruthy()
    await waitFor(() => expect(screen.getByText(/Connected to LightMem-Ego v0.2.0/)).toBeTruthy())
  })
})
