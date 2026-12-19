
import { useState } from 'react'
import { ChevronRight, Download, ListVideo } from 'lucide-react'

export const TRACE_LIMIT = 1024

const names = {
  answer: ['响应', 'Answer'],
  silence: ['沉默', 'Silence'],
  suppress: ['空响应', 'Empty response'],
  truncated_action: ['已截断', 'Truncated'],
  invalid_action: ['无效输出', 'Invalid'],
}

export function downloadTrace(rows) {
  const jsonl = rows.map(row => JSON.stringify(row) + '\n')
  const url = URL.createObjectURL(new Blob(jsonl, { type: 'application/x-ndjson' }))
  const link = document.createElement('a')
  link.href = url
  link.download = 'prostream-decisions-' + Date.now() + '.jsonl'
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export default function Decisions({ rows, zh }) {
  const [count, setCount] = useState(48)
  if (!rows.length) return <div className="dx-log">
    <div className="dx-empty">
      <ListVideo size={32}/>
      <p>{zh ? '开始主动观测后，这里会显示模型的每次决策。' :
        'Start proactive observation to inspect each model decision.'}</p>
    </div>
  </div>
  const answers = rows.reduce((n, row) => n + Number(row.action === 'answer'), 0)
  return <div className="dx-trace">
    <div className="dx-trace-head">
      <div><strong>{rows.length}</strong> {zh ? '次决策' : rows.length === 1 ? 'decision' : 'decisions'}
        <span> · </span><strong>{answers}</strong> {zh ? '次响应' : answers === 1 ? 'answer' : 'answers'}</div>
      <button type="button" onClick={() => downloadTrace(rows)} aria-label={zh ? '导出原始决策' : 'Export decisions'}>
        <Download size={14}/>JSONL
      </button>
    </div>
    <p className="pg-hint">{zh ?
      '保留最近 ' + TRACE_LIMIT + ' 次决策，断开后清空。展开查看原始输出和 token ID。' :
      'Last ' + TRACE_LIMIT + ' decisions, cleared on disconnect. Expand to see raw output and token IDs.'}</p>
    <div className="dx-log">
      {rows.slice(-count).reverse().map(row => <details key={row.turn} data-action={row.action}>
        <summary>
          <ChevronRight size={14}/>
          <time>{row.seconds.toFixed(2)}s</time>
          <b>{names[row.action]?.[zh ? 0 : 1] || row.action}</b>
          {row.metrics.rolled && <small>{zh ? '上下文滚动' : 'KV reset'}</small>}
          {row.muted && <small>{zh ? '后台观测' : 'Background'}</small>}
          <span>{Math.round(row.metrics.control_ms)} ms</span>
        </summary>
        {row.text && <p>{row.text}</p>}
        <code>{row.raw}</code>
        <code>ID · {row.ids?.join(' ')}</code>
        <small>{row.metrics.kv_tokens} KV · #{row.sequence}</small>
      </details>)}
      {rows.length > count && <button className="dx-earlier" onClick={() => setCount(n => n + 48)}>
        {zh ? '加载更早的决策' : 'Load earlier decisions'}
      </button>}
    </div>
  </div>
}
