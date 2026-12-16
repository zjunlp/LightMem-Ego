import { useEffect, useState } from 'react'
import { ArrowRight, CheckCircle2, Cpu, Layers, Play, RefreshCw, ShieldAlert, Sparkles } from 'lucide-react'
import {
  checkCompatibility,
  createPlatformSession,
  fetchPlatformCapabilities,
  listPlatformSessions,
  stopPlatformSession
} from '../../api/platformApi.js'
import { useLanguage } from '../../i18n.jsx'

export default function PlatformHomePage({ onLaunchHarness, onOpenSession }) {
  const { t } = useLanguage()
  const [caps, setCaps] = useState(null)
  const [sessions, setSessions] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  const [harnessId, setHarnessId] = useState('streamharness')
  const [modelId, setModelId] = useState('gpt-4o-mini')
  const [transportId, setTransportId] = useState('http_frame_audio')
  const [deviceType, setDeviceType] = useState('browser')
  const [proactive, setProactive] = useState(true)
  const [compat, setCompat] = useState(null)
  const [launching, setLaunching] = useState(false)

  const refresh = async () => {
    setLoading(true)
    setError('')
    try {
      const [capRes, sessRes] = await Promise.all([
        fetchPlatformCapabilities(),
        listPlatformSessions().catch(() => ({ sessions: [] }))
      ])
      setCaps(capRes)
      setSessions(sessRes.sessions || [])
    } catch (err) {
      setError(err?.message || 'Platform v2 API is not available on the current backend.')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    refresh()
  }, [])

  useEffect(() => {
    if (!caps) return
    let active = true
    checkCompatibility({
      harness_id: harnessId,
      model_id: modelId,
      transport_id: transportId,
      device_type: deviceType,
      proactive_requested: proactive
    })
      .then((res) => { if (active) setCompat(res) })
      .catch(() => { if (active) setCompat(null) })
    return () => { active = false }
  }, [caps, harnessId, modelId, transportId, deviceType, proactive])

  const launchProfile = async (profile) => {
    if (profile.harness === 'em2mem_online') {
      onLaunchHarness?.('em2mem', null)
      return
    }
    setLaunching(true)
    setError('')
    try {
      const res = await createPlatformSession({ profile_id: profile.id })
      onOpenSession?.(res.session)
    } catch (err) {
      setError(err?.message || 'Failed to launch profile.')
    } finally {
      setLaunching(false)
    }
  }

  const launchCustom = async (event) => {
    event.preventDefault()
    setLaunching(true)
    setError('')
    try {
      const res = await createPlatformSession({
        harness_id: harnessId,
        model_id: modelId,
        transport_id: transportId,
        device_type: deviceType,
        runtime: { proactive, memory: true }
      })
      onOpenSession?.(res.session)
    } catch (err) {
      setError(err?.message || 'Failed to create session.')
    } finally {
      setLaunching(false)
    }
  }

  const handleStop = async (sessionId) => {
    try {
      await stopPlatformSession(sessionId)
      await refresh()
    } catch (err) {
      setError(err?.message || 'Failed to stop session.')
    }
  }

  return (
    <div className="platform-page">
      <header className="platform-hero">
        <div>
          <p className="platform-eyebrow">{t('Unified Multimodal Agent Platform · v2')}</p>
          <h1>{t('LightMem-Ego Platform')}</h1>
          <p className="platform-muted">
            {t('Choose a preset profile or compose a pluggable Harness × Backbone Model × Transport session with capability validation.')}
          </p>
        </div>
        <div className="platform-hero-actions">
          <button type="button" className="platform-btn subtle" onClick={refresh} disabled={loading}>
            <RefreshCw size={15} /> {t('Refresh')}
          </button>
          <button type="button" className="platform-btn secondary" onClick={() => onLaunchHarness?.('em2mem')}>
            {t('Open EM²Mem Workbench')} <ArrowRight size={15} />
          </button>
          <button type="button" className="platform-btn primary" onClick={() => onLaunchHarness?.('streamharness')}>
            <Sparkles size={15} /> {t('Open StreamHarness')}
          </button>
        </div>
      </header>

      {error && (
        <div className="platform-banner warning" role="status">
          <ShieldAlert size={16} />
          <span>{error}</span>
          <span className="platform-muted">
            {t('Existing EM²Mem, Memories, and Video & Ask pages remain fully usable. You can switch backend URL in Settings.')}
          </span>
        </div>
      )}

      {caps && (
        <>
          <section className="platform-section">
            <h2 className="platform-section-title"><Sparkles size={17} /> {t('Preset Profiles')}</h2>
            <div className="platform-grid three-col">
              {(caps.profiles || []).map((profile) => (
                <article key={profile.id} className="platform-card interactive">
                  <div className="platform-card-head">
                    <div>
                      <p className="platform-eyebrow">{profile.harness}</p>
                      <h3>{profile.name}</h3>
                    </div>
                    <span className="platform-pill">{profile.model}</span>
                  </div>
                  <p className="platform-muted">{profile.description}</p>
                  <div className="platform-tag-row">
                    <span className="platform-tag">{profile.source?.device || 'browser'}</span>
                    <span className="platform-tag">{profile.source?.transport || 'http_frame_audio'}</span>
                    {profile.runtime?.proactive && <span className="platform-tag accent">proactive</span>}
                  </div>
                  <button
                    type="button"
                    className="platform-btn primary wide"
                    disabled={launching}
                    onClick={() => launchProfile(profile)}
                  >
                    <Play size={15} /> {t('Launch Profile')}
                  </button>
                </article>
              ))}
            </div>
          </section>

          <section className="platform-grid two-col">
            <form className="platform-card" onSubmit={launchCustom}>
              <header className="platform-card-head">
                <div>
                  <p className="platform-eyebrow">{t('Registry Composer')}</p>
                  <h3><Layers size={16} /> {t('Custom Agent Session')}</h3>
                </div>
                {compat && (
                  <span className={`platform-pill ${compat.compatible ? 'status-connected' : 'status-error'}`}>
                    {compat.compatible ? t('Compatible') : t('Incompatible')}
                  </span>
                )}
              </header>

              <div className="platform-form-grid">
                <label className="platform-field">
                  <span>{t('Harness')}</span>
                  <select value={harnessId} onChange={(e) => {
                    const next = e.target.value
                    setHarnessId(next)
                    if (next === 'em2mem_online') setProactive(false)
                  }}>
                    {(caps.harnesses || []).map((h) => (
                      <option key={h.id} value={h.id}>{h.name} (v{h.version})</option>
                    ))}
                  </select>
                </label>

                <label className="platform-field">
                  <span>{t('Backbone Model')}</span>
                  <select value={modelId} onChange={(e) => setModelId(e.target.value)}>
                    {(caps.models || []).map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.name} {m.available ? '' : '(API key not set)'}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="platform-field">
                  <span>{t('Input Transport')}</span>
                  <select value={transportId} onChange={(e) => setTransportId(e.target.value)}>
                    {(caps.transports || []).map((tr) => (
                      <option key={tr.id} value={tr.id}>{tr.name}</option>
                    ))}
                  </select>
                </label>

                <label className="platform-field">
                  <span>{t('Device')}</span>
                  <select value={deviceType} onChange={(e) => setDeviceType(e.target.value)}>
                    {(caps.devices || []).map((d) => (
                      <option key={d.id} value={d.id}>{d.name}</option>
                    ))}
                  </select>
                </label>

                <label className="platform-checkbox">
                  <input
                    type="checkbox"
                    checked={proactive}
                    onChange={(e) => setProactive(e.target.checked)}
                  />
                  <span>{t('Enable proactive monitoring (SILENCE / RESPONSE / DELEGATE)')}</span>
                </label>
              </div>

              {compat && !compat.compatible && (
                <div className="platform-banner error">
                  {(compat.errors || []).join(' ')}
                </div>
              )}
              {compat && compat.warnings?.length > 0 && (
                <div className="platform-banner warning">
                  {compat.warnings.join(' ')}
                </div>
              )}

              <button
                type="submit"
                className="platform-btn primary wide"
                disabled={launching || (compat && !compat.compatible)}
              >
                <Play size={15} /> {launching ? t('Creating session...') : t('Create & Open Session')}
              </button>
            </form>

            <section className="platform-card">
              <header className="platform-card-head">
                <div>
                  <p className="platform-eyebrow">{t('Registered Runtimes')}</p>
                  <h3><Cpu size={16} /> {t('Harnesses & Sessions')}</h3>
                </div>
                <span className="platform-pill">{sessions.length} {t('sessions')}</span>
              </header>

              <div className="platform-capability-list">
                {(caps.harnesses || []).map((h) => (
                  <div key={h.id} className="capability-row">
                    <div>
                      <strong>{h.name}</strong>
                      <p className="platform-muted">{h.description}</p>
                    </div>
                    <div className="platform-tag-row">
                      {h.supports_proactive && <span className="platform-tag accent">proactive</span>}
                      {h.supports_tasks && <span className="platform-tag">tasks</span>}
                      {h.supports_memory_edit && <span className="platform-tag">memory-edit</span>}
                      {h.supports_memory_graph && <span className="platform-tag">graph</span>}
                    </div>
                  </div>
                ))}
              </div>

              <h4 className="platform-subhead">{t('Recent Platform Sessions')}</h4>
              {sessions.length === 0 ? (
                <p className="platform-muted">{t('No v2 sessions created yet.')}</p>
              ) : (
                <ul className="session-mini-list">
                  {sessions.slice(0, 8).map((sess) => (
                    <li key={sess.session_id} className="session-mini-item">
                      <div>
                        <strong>{sess.title}</strong>
                        <small>{sess.harness_id} · {sess.model_id} · {sess.status}</small>
                      </div>
                      <div className="platform-btn-group">
                        {sess.active && (
                          <button type="button" className="platform-btn subtle" onClick={() => onOpenSession?.(sess)}>
                            <CheckCircle2 size={14} /> {t('Open')}
                          </button>
                        )}
                        {sess.active && (
                          <button type="button" className="platform-btn subtle" onClick={() => handleStop(sess.session_id)}>
                            {t('Stop')}
                          </button>
                        )}
                      </div>
                    </li>
                  ))}
                </ul>
              )}
            </section>
          </section>
        </>
      )}
    </div>
  )
}
