// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import {AdminModeProvider} from '../components/AdminMode.jsx'
import SessionMemories from '../features/memory/SessionMemories.jsx'
import HomePage from './home/HomePage.jsx'
import ScenariosPage from './scenarios/ScenariosPage.jsx'
import PlaygroundPage from './playground/PlaygroundPage.jsx'
import ActiveMemories from './memory_studio/ActiveMemories.jsx'

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

it('links four modules from Home without requiring any session or credentials', () => {
  const fetch = vi.spyOn(globalThis, 'fetch')
  const { container } = render(<HomePage/>)
  expect([...container.querySelectorAll('.module')].map(a => a.hash))
    .toEqual(['#/playground', '#/memory', '#/scenarios', '#/devices'])
  expect(fetch).not.toHaveBeenCalled()
})

it('applies a scenario to the shared composer and lets the user change harness independently', async () => {
  const registry = {
    harnesses: [{ id: 'em2mem_online', name: 'Built in' }, { id: 'streamharness', name: 'Installed' }],
    profiles: [{ id: 'ego_memory', name: 'Recall', harness: 'em2mem_online', model: 'mock-vlm' }],
    models: [{ id: 'mock-vlm', name: 'Mock', provider: 'mock', available: true }],
    devices: [{ id: 'browser', name: 'Browser' }, { id: 'rokid', name: 'Glasses' }]
  }
  vi.spyOn(globalThis, 'fetch').mockImplementation(async url =>
    new Response(JSON.stringify(url.endsWith('capabilities') ? registry : { compatible: true })))
  const { rerender } = render(<ScenariosPage/>)
  const card = (await screen.findAllByText('Ask about this clip'))[0]
  expect(screen.queryByText('Live reminders')).toBeNull()
  const params = new URLSearchParams(card.closest('a').hash.split('?')[1])
  rerender(<PlaygroundPage params={params}/>)
  const harness = await screen.findByLabelText('Harness')
  await waitFor(()=>expect(harness.value).toBe('em2mem_online'))
  expect(screen.getByLabelText('Input Source').value).toBe('sample')
  fireEvent.change(harness, { target: { value: 'streamharness' } })
  expect(harness.value).toBe('streamharness')
  expect(screen.getByLabelText('Input Source').value).toBe('sample')
})

it('loads protected memory records only on demand and respects read-only capabilities', async () => {
  const sessions = [{ session_id: 'a', active: true, capabilities: { supports_memory_read: true } },
    { session_id: 'b', active: false, capabilities: { supports_memory_read: true } }]
  const fetch = vi.spyOn(globalThis, 'fetch').mockImplementation(async url => new Response(JSON.stringify(
    url.endsWith('/sessions') ? { sessions } : { memories: [{ memory_id: '1', content: 'Notebook', editable: true }] }
  )))
  const { container } = render(<ActiveMemories/>)
  expect(fetch).not.toHaveBeenCalled()
  fireEvent.click(container.querySelector('summary'))
  await waitFor(() => expect(screen.getByText('Notebook')).toBeTruthy())
  expect(container.querySelectorAll('option')).toHaveLength(1)
  expect(screen.queryByText('Edit')).toBeNull()
  expect(screen.queryByTitle('Delete memory')).toBeNull()
})

it('keeps editing and deletion behind the admin UI even for writable active records', () => {
  const props = { session:{session_id:'guest-1',capabilities:{supports_memory_edit:true}},
    memories:[{memory_id:'m1',editable:true,content:'Notebook'}] }
  const first = render(<AdminModeProvider><SessionMemories {...props}/></AdminModeProvider>)
  expect(screen.getByText('Notebook')).toBeTruthy()
  expect(screen.queryByText('Edit')).toBeNull()
  expect(screen.queryByTitle('Delete memory')).toBeNull()
  first.unmount()
  sessionStorage.setItem('lightmem-history.admin-mode.v1','unlocked')
  try {
    render(<AdminModeProvider><SessionMemories {...props}/></AdminModeProvider>)
    expect(screen.getByText('Edit')).toBeTruthy()
    expect(screen.getByTitle('Delete memory')).toBeTruthy()
  } finally { sessionStorage.clear() }
})
