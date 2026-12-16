// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import { usePanelData } from './usePanelData.js'
import { modelsFor, sourcesFor } from './catalog.js'

const caps = { supports_memory_read: true, supports_tasks: true }
const onError = vi.fn()

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.unstubAllGlobals()
  vi.clearAllMocks()
})

it('selects native streaming and custom inputs by descriptor', () => {
  const harness = { id: 'third-party', metadata: { native_streaming: true, providers: ['new'] },
    supported_transports: ['my-source'] }
  const models = [{ id: 'one', provider: 'new' }, { id: 'two', native_streaming: true, provider: 'new' }]
  expect(modelsFor({ models }, harness)).toEqual([models[1]])
  const plugin = { InputPanel: true, inputs: { 'my-source': { en: 'Custom' }, hidden: { en: 'Hidden' } } }
  expect(sourcesFor(harness, plugin, 'en')).toEqual([['my-source', 'Custom']])
})

it('reads only the visible resource and coalesces event bursts', async () => {
  vi.useFakeTimers()
  const fetch = vi.fn(async () => new Response('{"memories":["a"]}'))
  vi.stubGlobal('fetch', fetch)
  const hook = renderHook(tab => usePanelData('sid', tab, caps, onError), { initialProps: 'chat' })
  hook.result.current.invalidate('sid', 'memory.updated')
  await act(() => vi.advanceTimersByTimeAsync(500))
  expect(fetch).not.toHaveBeenCalled()
  hook.rerender('memory')
  await act(() => vi.advanceTimersByTimeAsync(1))
  expect(hook.result.current.memories).toEqual(['a'])
  for (let i = 0; i < 50; i++) hook.result.current.invalidate('sid', 'memory.updated')
  await act(() => vi.advanceTimersByTimeAsync(500))
  expect(fetch).toHaveBeenCalledTimes(2)
  expect(fetch.mock.calls.every(([url]) => url.endsWith('/memories'))).toBe(true)
})

it('aborts stale reads on session changes and discards late results', async () => {
  let finish
  const fetch = vi.fn().mockReturnValueOnce(new Promise(r => { finish = r }))
    .mockResolvedValueOnce(new Response('{"memories":["new"]}'))
  vi.stubGlobal('fetch', fetch)
  const hook = renderHook(id => usePanelData(id, 'memory', caps, onError), { initialProps: 'a' })
  await act(async () => hook.rerender('b'))
  expect(fetch.mock.calls[0][1].signal.aborted).toBe(true)
  await act(async () => finish(new Response('{"memories":["old"]}')))
  expect(hook.result.current.memories).toEqual(['new'])
  expect(onError).not.toHaveBeenCalled()
})
