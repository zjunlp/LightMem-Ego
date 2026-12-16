import { useAdminMode } from '../../components/AdminMode.jsx'
import { useEffect, useState } from 'react'
import { Database, Download, Trash2 } from 'lucide-react'
import { updateSessionMemory, deleteSessionMemory } from '../../api/platformApi.js'
import EvidenceFrame from '../../components/EvidenceFrame.jsx'
import { useLanguage } from '../../i18n.jsx'

export default function SessionMemories({ session, memories, refreshSessionData }) {
  const { t, language } = useLanguage()
  const caps = session.capabilities
  const unlocked = useAdminMode()?.unlocked
  const canEdit = unlocked && caps?.supports_memory_edit
  const [error, setError] = useState('')
  const [editing, setEditing] = useState(null)

  useEffect(() => { setEditing(null) }, [unlocked, session.session_id])

  const exportVisible = () => {
    const link = document.createElement('a')
    const blob = new Blob([JSON.stringify(memories, null, 2)], { type: 'application/json' })
    link.download = session.session_id + '-records.json'
    link.href = URL.createObjectURL(blob)
    link.click()
    setTimeout(() => URL.revokeObjectURL(link.href), 1000)
  }

  const handleDeleteMemory = async (memoryId) => {
    if (!window.confirm(language === 'zh' ? '删除这条记忆？' : 'Delete this memory?')) return
    setError('')
    try {
      await deleteSessionMemory(session.session_id, memoryId)
      await refreshSessionData(session.session_id)
    } catch (err) {
      setError(err?.message || 'Failed to delete memory.')
    }
  }

  return (
    <section className="platform-card">
      <header className="platform-card-head">
        <div>
          <p className="platform-eyebrow">{t('Evidence & Interaction Store')}</p>
          <h3><Database size={16} /> {t('Session Memories')}</h3>
        </div>
        <span className="platform-pill">{memories.length}</span>
      </header>
      {error && <p role="alert">{error}</p>}
      {!unlocked && caps?.supports_memory_edit && memories.some(m => m.editable) &&
        <p className="platform-muted">{t('Enter admin mode to edit memories.')}</p>}
      {memories.length > 0 && <button type="button" className="platform-btn secondary" onClick={exportVisible}>
        <Download size={15}/>{language === 'zh' ? '导出当前记录 (JSON)' : 'Export visible records (JSON)'}
      </button>}
      {memories.length === 0 ? (
        <p className="platform-muted">{t('Ingested observations and interactions will populate here.')}</p>
      ) : (
        <ul className="memory-mini-list">
          {memories.map((mem) => (
            <li key={mem.memory_id} className="memory-mini-item">
              <div>
                <span className="platform-tag">{mem.tier}</span>
                {canEdit && editing?.memory_id === mem.memory_id ? (
                  <form className="platform-form-row" onSubmit={async e => {
                    e.preventDefault()
                    try {
                      setError('')
                      await updateSessionMemory(session.session_id, mem.memory_id, editing.content.trim())
                      setEditing(null)
                      await refreshSessionData(session.session_id)
                    } catch (err) { setError(err.message) }
                  }}>
                    <input type="text" value={editing.content}
                      onChange={e => setEditing({ ...editing, content: e.target.value })} />
                    <button type="submit" className="platform-btn primary" disabled={!editing.content.trim()}>{t('Save')}</button>
                    <button type="button" className="platform-btn subtle" onClick={() => setEditing(null)}>{t('Cancel')}</button>
                  </form>
                ) : mem.payload_ref && mem.payload_ref === mem.content ? (
                  <EvidenceFrame sessionId={session?.session_id} path={mem.payload_ref} timestamp={mem.timestamp_ns / 1e9} />
                ) : <p>{mem.content}</p>}
                {canEdit && mem.editable && !editing && <button type="button" className="platform-btn subtle"
                  onClick={() => setEditing(mem)}>{t('Edit')}</button>}
              </div>
              {canEdit && mem.editable !== false && <button
                type="button"
                className="platform-btn subtle"
                onClick={() => handleDeleteMemory(mem.memory_id)}
                title={t('Delete memory')}
              >
                <Trash2 size={14} />
              </button>}
            </li>
          ))}
        </ul>
      )}
    </section>
  )
}
