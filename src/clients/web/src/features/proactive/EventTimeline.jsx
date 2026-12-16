import { BellRing, CheckCircle2, Database, MessageSquare, Radio } from 'lucide-react'
import { useLanguage } from '../../i18n.jsx'

const TYPE_META = {
  'agent.proactive_alert': { label: 'Proactive Alert', icon: BellRing, tone: 'alert' },
  'agent.response': { label: 'Agent Response', icon: MessageSquare, tone: 'response' },
  'task.updated': { label: 'Task Updated', icon: CheckCircle2, tone: 'task' },
  'memory.updated': { label: 'Memory Updated', icon: Database, tone: 'memory' },
  'stream.status': { label: 'Stream Status', icon: Radio, tone: 'status' }
}

function formatEventTime(ns) {
  if (!ns) return '—'
  const ms = Math.floor(ns / 1e6)
  try {
    return new Date(ms).toLocaleTimeString()
  } catch {
    return '—'
  }
}

function summarizePayload(evt) {
  const p = evt.payload || {}
  if (evt.event_type === 'agent.proactive_alert') return p.message || JSON.stringify(p)
  if (evt.event_type === 'agent.response') return p.answer || p.question || JSON.stringify(p)
  if (evt.event_type === 'task.updated') {
    const task = p.task || {}
    return `${p.action || 'updated'}: ${task.title || task.task_id || ''}`
  }
  if (evt.event_type === 'memory.updated') {
    if (p.modality) return [p.modality, p.stream_id, p.action].filter(Boolean).join(' · ')
    const mem = p.memory || {}
    return `${p.action || 'updated'} [${mem.tier || 'memory'}]: ${mem.content || p.memory_id || ''}`
  }
  if (evt.event_type === 'stream.status') {
    return `status=${p.status || 'ok'}${p.model_id ? ` · model=${p.model_id}` : ''}`
  }
  return JSON.stringify(p)
}

export default function EventTimeline({ events = [], connectionState = 'idle' }) {
  const { t } = useLanguage()
  return (
    <section className="platform-card" aria-label={t('Event Timeline')}>
      <header className="platform-card-head">
        <div>
          <p className="platform-eyebrow">{t('Session Event Bus')}</p>
          <h3>{t('Event Timeline')}</h3>
        </div>
        <span className={`platform-pill status-${connectionState}`}>
          {connectionState} · {events.length}
        </span>
      </header>
      {events.length === 0 ? (
        <p className="platform-muted">{t('No events yet. Ingest observations, create tasks, or ask a question.')}</p>
      ) : (
        <ul className="event-timeline-list">
          {[...events].reverse().map((evt) => {
            const meta = TYPE_META[evt.event_type] || TYPE_META['stream.status']
            const Icon = meta.icon
            return (
              <li key={evt.event_id} className={`event-timeline-item tone-${meta.tone}`}>
                <div className="event-item-head">
                  <span className="event-type-badge">
                    <Icon size={14} />
                    <span>{t(meta.label)}</span>
                  </span>
                  <span className="event-meta-time">{formatEventTime(evt.timestamp_ns)}</span>
                </div>
                <p className="event-item-body">{summarizePayload(evt)}</p>
                <small className="event-item-id">{evt.event_id}</small>
              </li>
            )
          })}
        </ul>
      )}
    </section>
  )
}
