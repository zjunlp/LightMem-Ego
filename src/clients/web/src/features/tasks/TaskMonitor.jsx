import { useState } from 'react'
import { ListChecks, Plus, XCircle } from 'lucide-react'
import { useLanguage } from '../../i18n.jsx'

export default function TaskMonitor({
  tasks = [],
  disabled = false,
  onCreateTask,
  onCancelTask
}) {
  const { t } = useLanguage()
  const [title, setTitle] = useState('')
  const [instruction, setInstruction] = useState('')
  const [keywords, setKeywords] = useState('')
  const [busy, setBusy] = useState(false)

  const handleSubmit = async (event) => {
    event.preventDefault()
    if (!title.trim() || !instruction.trim() || disabled || busy) return
    setBusy(true)
    try {
      const parsedKeywords = keywords
        .split(/[,，\s]+/)
        .map((s) => s.trim())
        .filter(Boolean)
      await onCreateTask({
        title: title.trim(),
        instruction: instruction.trim(),
        trigger_keywords: parsedKeywords
      })
      setTitle('')
      setInstruction('')
      setKeywords('')
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="platform-card" aria-label={t('Task Monitor')}>
      <header className="platform-card-head">
        <div>
          <p className="platform-eyebrow">{t('Proactive Ledger')}</p>
          <h3><ListChecks size={16} /> {t('Task Monitor')}</h3>
        </div>
        <span className="platform-pill">
          {tasks.filter((item) => item.status === 'active').length} {t('active')}
        </span>
      </header>

      <form className="platform-form-grid" onSubmit={handleSubmit}>
        <input
          type="text"
          value={title}
          disabled={disabled || busy}
          onChange={(e) => setTitle(e.target.value)}
          placeholder={t('Task title (e.g. Keys reminder)')}
          required
        />
        <input
          type="text"
          value={instruction}
          disabled={disabled || busy}
          onChange={(e) => setInstruction(e.target.value)}
          placeholder={t('Instruction (e.g. Alert me when keys appear on the desk)')}
          required
        />
        <div className="platform-form-row">
          <input
            type="text"
            value={keywords}
            disabled={disabled || busy}
            onChange={(e) => setKeywords(e.target.value)}
            placeholder={t('Trigger keywords (comma-separated, e.g. keys, table)')}
          />
          <button className="platform-btn primary" type="submit" disabled={disabled || busy}>
            <Plus size={15} /> {t('Add Task')}
          </button>
        </div>
      </form>

      {tasks.length === 0 ? (
        <p className="platform-muted">{t('No monitoring tasks yet.')}</p>
      ) : (
        <ul className="task-monitor-list">
          {tasks.map((task) => (
            <li key={task.task_id} className={`task-item status-${task.status}`}>
              <div className="task-item-main">
                <div className="task-item-title">
                  <strong>{task.title}</strong>
                  <span className={`platform-pill status-${task.status}`}>{task.status}</span>
                </div>
                <p>{task.instruction}</p>
                <small>
                  {t('Triggers')}: {task.trigger_count || 0}
                  {task.trigger_keywords?.length ? ` · keywords: ${task.trigger_keywords.join(', ')}` : ''}
                </small>
              </div>
              {task.status === 'active' && (
                <button
                  type="button"
                  className="platform-btn subtle"
                  onClick={() => onCancelTask(task.task_id)}
                  title={t('Cancel task')}
                >
                  <XCircle size={15} /> {t('Cancel')}
                </button>
              )}
            </li>
          ))}
        </ul>
      )}
    </section>
  )
}
