// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import Decisions from './Decisions.jsx'

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

it('keeps repeated, silent and background decisions in the trace and exports them in time order', async () => {
  const rows = ['answer', 'answer', 'silence', 'suppress', 'invalid_action'].map((action, i) => ({
    turn: String(i), sequence: i, seconds: i / 5, muted: i === 1, action, ids: [i],
    text: i === 0 ? '开始了' : '',
    raw: ['</response>开始了', '</response>开始了', '</silence>', '</response>', '?'][i],
    metrics: { kv_tokens: i + 200, control_ms: 58.4, rolled: i === 3 },
  }))
  const view = render(<Decisions zh rows={rows}/>)
  expect(view.container.querySelectorAll('details')).toHaveLength(5)
  expect(screen.getAllByText('</response>开始了')).toHaveLength(2)
  expect(screen.getByText('上下文滚动')).toBeTruthy()
  expect(screen.getByText('后台观测')).toBeTruthy()
  const url = { createObjectURL: vi.fn(() => 'blob:trace'), revokeObjectURL: vi.fn() }
  vi.stubGlobal('URL', url)
  const click = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {})
  vi.useFakeTimers()
  fireEvent.click(screen.getByRole('button', { name: '导出原始决策' }))
  expect(click).toHaveBeenCalledOnce()
  vi.runAllTimers()
  expect(url.revokeObjectURL).toHaveBeenCalledWith('blob:trace')
  vi.useRealTimers()
  const reader = new FileReader()
  const result = new Promise((resolve, reject) => {
    reader.onload = () => resolve(reader.result)
    reader.onerror = reject
  })
  reader.readAsText(url.createObjectURL.mock.calls[0][0])
  expect((await result).trim().split('\n').map(JSON.parse)).toEqual(rows)
})
