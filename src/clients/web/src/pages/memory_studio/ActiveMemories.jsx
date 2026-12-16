import { useEffect, useState } from 'react'
import { listPlatformSessions, listSessionMemories } from '../../api/platformApi.js'
import { useLanguage } from '../../i18n.jsx'
import SessionMemories from '../../features/memory/SessionMemories.jsx'

function ActiveSession({ session }) {
  const [records, setRecords] = useState(null)
  const [error, setError] = useState('')
  const zh = useLanguage().language === 'zh'
  async function refresh() {
    try {
      setError('')
      setRecords((await listSessionMemories(session.session_id)).memories)
    } catch (err) { setError(err.message) }
  }
  useEffect(() => { refresh() }, [])
  return <>
    <button type="button" className="platform-btn secondary" onClick={refresh}>{zh ? '刷新记录' : 'Refresh records'}</button>
    {error ? <p role="alert">{error}</p> : records &&
      <SessionMemories session={session} memories={records} refreshSessionData={refresh}/>}
  </>
}

export default function ActiveMemories() {
  const [sessions, setSessions] = useState(null)
  const [selected, setSelected] = useState('')
  const [error, setError] = useState('')
  const zh = useLanguage().language === 'zh'
  const current = sessions?.find(s => s.session_id === selected)
  async function load() {
    try {
      setError('')
      const active = (await listPlatformSessions()).sessions.filter(s => s.active && s.capabilities?.supports_memory_read)
      setSessions(active)
      setSelected(active[0]?.session_id || '')
    } catch (err) { setError(err.message) }
  }
  return <details className="platform-page active-memories" onToggle={e => {
    if (e.currentTarget.open) load()
  }}>
    <summary>{zh ? '查看实验台运行中会话的记忆' : 'Explore memories from active Playground sessions'}</summary>
    <p className="platform-muted">{zh ? '此处只列出支持记忆的运行中会话。下方为已归档的长期记忆。' :
      'Only running sessions with memory support appear here. The catalog below lists archived long-term memories.'}</p>
    {error && <p role="alert">{error}</p>}
    {sessions?.length === 0 && <p>{zh ? '没有符合条件的会话。' : 'No active sessions with memory support.'}</p>}
    {current && <div className="platform-column">
      <label className="platform-field">
        {zh ? '会话' : 'Session'}
        <select value={selected} onChange={event => setSelected(event.target.value)}>
          {sessions.map(s => <option value={s.session_id} key={s.session_id}>{s.title} · {s.harness_id} · {s.session_id}</option>)}
        </select>
      </label>
      <ActiveSession session={current} key={selected}/>
    </div>}
  </details>
}
