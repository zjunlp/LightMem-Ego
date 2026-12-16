import { useCallback, useEffect, useRef, useState } from 'react'
import {
  Activity,
  Camera,
  Database,
  Play,
  Send,
  Sparkles,
  Square,
  Trash2,
  Upload,
  Zap
} from 'lucide-react'
import {
  cancelSessionTask,
  createPlatformSession,
  createSessionTask,
  deleteSessionMemory,
  fetchPlatformCapabilities,
  fetchStreamMetrics,
  ingestFrameObservation,
  ingestTextObservation,
  listSessionMemories,
  listSessionTasks,
  queryPlatformSession,
  stopPlatformSession,
  triggerProactiveTick
} from '../../api/platformApi.js'
import { sharedCaptureManager } from '../../capture/captureManager.js'
import { subscribeSessionEvents } from '../../transport/eventStreamClient.js'
import EventTimeline from '../../components/EventTimeline/EventTimeline.jsx'
import TaskMonitor from '../../components/TaskMonitor/TaskMonitor.jsx'
import { useLanguage } from '../../i18n.jsx'

export default function StreamHarnessWorkbench({ initialSession = null, onSessionChange }) {
  const { t } = useLanguage()
  const [session, setSession] = useState(initialSession)
  const [models, setModels] = useState([
    { id: 'gpt-4o-mini', name: 'GPT-4o Mini (OpenAI-Compatible)' },
    { id: 'gpt-4o', name: 'GPT-4o (OpenAI-Compatible)' },
    { id: 'mock-vlm', name: 'Mock VLM (Offline Deterministic)' }
  ])
  const [selectedModel, setSelectedModel] = useState('gpt-4o-mini')
  const [proactiveEnabled, setProactiveEnabled] = useState(true)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  const [events, setEvents] = useState([])
  const [eventConnState, setEventConnState] = useState('idle')
  const [tasks, setTasks] = useState([])
  const [memories, setMemories] = useState([])
  const [metrics, setMetrics] = useState(null)

  const [obsText, setObsText] = useState('')
  const [question, setQuestion] = useState('')
  const [qaHistory, setQaHistory] = useState([])
  const [asking, setAsking] = useState(false)

  const [cameraActive, setCameraActive] = useState(() => sharedCaptureManager.getState().active)
  const [autoStreamFrames, setAutoStreamFrames] = useState(false)
  const videoRef = useRef(null)
  const seqRef = useRef(0)

  useEffect(() => {
    if (initialSession && initialSession.session_id !== session?.session_id) {
      setSession(initialSession)
    }
  }, [initialSession])

  useEffect(() => {
    fetchPlatformCapabilities()
      .then((res) => {
        if (Array.isArray(res.models) && res.models.length) {
          setModels(res.models)
        }
      })
      .catch(() => {})
  }, [])

  useEffect(() => {
    const unsub = sharedCaptureManager.subscribe((state) => setCameraActive(state.active))
    if (videoRef.current && sharedCaptureManager.getState().active) {
      sharedCaptureManager.attachVideo(videoRef.current)
    }
    return unsub
  }, [])

  const refreshSessionData = useCallback(async (sid) => {
    if (!sid) return
    try {
      const [taskRes, memRes, metricRes] = await Promise.all([
        listSessionTasks(sid).catch(() => ({ tasks: [] })),
        listSessionMemories(sid).catch(() => ({ memories: [] })),
        fetchStreamMetrics(sid).catch(() => null)
      ])
      setTasks(taskRes.tasks || [])
      setMemories(memRes.memories || [])
      setMetrics(metricRes)
    } catch {
      // Non-fatal refresh error
    }
  }, [])

  useEffect(() => {
    if (!session?.session_id) return undefined
    setEvents([])
    setQaHistory([])
    refreshSessionData(session.session_id)
    const unsubscribe = subscribeSessionEvents(session.session_id, {
      onStatus: setEventConnState,
      onEvent: (evt) => {
        setEvents((prev) => (prev.some((e) => e.event_id === evt.event_id) ? prev : [...prev.slice(-199), evt]))
        if (evt.event_type === 'task.updated' || evt.event_type === 'memory.updated' || evt.event_type === 'agent.proactive_alert') {
          refreshSessionData(session.session_id)
        }
      }
    })
    return unsubscribe
  }, [session?.session_id, refreshSessionData])

  useEffect(() => {
    if (!autoStreamFrames || !cameraActive || !session?.session_id) return undefined
    const fps = Math.max(0.2, Math.min(2, sharedCaptureManager.getState().profile.targetFps || 1))
    const timer = window.setInterval(async () => {
      try {
        const frame = await sharedCaptureManager.captureFrameBlob()
        if (!frame) return
        await ingestFrameObservation(session.session_id, frame.blob, {
          sequenceId: frame.sequenceId,
          sourceTimestampNs: frame.sourceTimestampNs,
          sourceId: 'web_camera',
          streamId: 'camera/ego'
        })
      } catch {
        // Ignore transient frame upload errors during live loop
      }
    }, Math.round(1000 / fps))
    return () => window.clearInterval(timer)
  }, [autoStreamFrames, cameraActive, session?.session_id])

  const handleStartSession = async () => {
    setBusy(true)
    setError('')
    try {
      const res = await createPlatformSession({
        harness_id: 'streamharness',
        model_id: selectedModel,
        transport_id: 'http_frame_audio',
        device_type: 'browser',
        runtime: { proactive: proactiveEnabled, memory: true }
      })
      setSession(res.session)
      onSessionChange?.(res.session)
    } catch (err) {
      setError(err?.message || 'Failed to start StreamHarness session.')
    } finally {
      setBusy(false)
    }
  }

  const handleStopSession = async () => {
    if (!session?.session_id) return
    setBusy(true)
    setAutoStreamFrames(false)
    try {
      await stopPlatformSession(session.session_id)
      setSession(null)
      onSessionChange?.(null)
    } catch (err) {
      setError(err?.message || 'Failed to stop session.')
    } finally {
      setBusy(false)
    }
  }

  const handleToggleCamera = async () => {
    setError('')
    try {
      if (cameraActive) {
        setAutoStreamFrames(false)
        sharedCaptureManager.stopCamera()
      } else {
        await sharedCaptureManager.startCamera(videoRef.current)
      }
    } catch (err) {
      setError(err?.message || 'Unable to start camera.')
    }
  }

  const handleIngestText = async (event) => {
    event.preventDefault()
    if (!session?.session_id || !obsText.trim()) return
    setError('')
    try {
      await ingestTextObservation(session.session_id, {
        text: obsText.trim(),
        sequence_id: ++seqRef.current,
        stream_id: 'text/user',
        source_id: 'web_workbench'
      })
      setObsText('')
      await refreshSessionData(session.session_id)
    } catch (err) {
      setError(err?.message || 'Failed to ingest observation.')
    }
  }

  const handleUploadImage = async (event) => {
    const file = event.target.files?.[0]
    event.target.value = ''
    if (!file || !session?.session_id) return
    setError('')
    try {
      await ingestFrameObservation(session.session_id, file, {
        filename: file.name,
        sequenceId: ++seqRef.current,
        sourceId: 'web_upload',
        streamId: 'camera/ego'
      })
      await refreshSessionData(session.session_id)
    } catch (err) {
      setError(err?.message || 'Failed to upload image frame.')
    }
  }

  const handleRunDemoScenario = async () => {
    if (!session?.session_id) return
    setBusy(true)
    setError('')
    try {
      await createSessionTask(session.session_id, {
        title: 'Keys Watch',
        instruction: 'Proactively alert the user whenever keys are placed down.',
        trigger_keywords: ['keys', '钥匙']
      })
      const steps = [
        'User enters the study room carrying a laptop and a beige notebook.',
        'User places silver house keys on top of the wooden desk beside the monitor.',
        'User opens slides for the project architecture review.'
      ]
      for (const text of steps) {
        await ingestTextObservation(session.session_id, {
          text,
          sequence_id: ++seqRef.current,
          stream_id: 'camera/ego',
          source_id: 'scenario_replay'
        })
      }
      await refreshSessionData(session.session_id)
    } catch (err) {
      setError(err?.message || 'Failed running replay scenario.')
    } finally {
      setBusy(false)
    }
  }

  const handleAsk = async (event) => {
    event.preventDefault()
    if (!session?.session_id || !question.trim() || asking) return
    const q = question.trim()
    setAsking(true)
    setError('')
    try {
      const res = await queryPlatformSession(session.session_id, { question: q, include_evidence: true })
      setQaHistory((prev) => [{ question: q, ...res, id: `${Date.now()}` }, ...prev])
      setQuestion('')
      await refreshSessionData(session.session_id)
    } catch (err) {
      setError(err?.message || 'Query failed.')
    } finally {
      setAsking(false)
    }
  }

  const handleDeleteMemory = async (memoryId) => {
    if (!session?.session_id) return
    try {
      await deleteSessionMemory(session.session_id, memoryId)
      await refreshSessionData(session.session_id)
    } catch (err) {
      setError(err?.message || 'Failed to delete memory.')
    }
  }

  const runtimeMetrics = metrics?.runtime?.metrics || null

  return (
    <div className="platform-page">
      <header className="platform-hero">
        <div>
          <p className="platform-eyebrow">{t('Pluggable Harness Runtime · StreamHarness')}</p>
          <h1><Sparkles size={22} /> {t('StreamHarness Streaming Agent')}</h1>
          <p className="platform-muted">
            {t('Proactive streaming perception, task ledger, bounded buffers, and grounded QA powered by the standalone streamharness Python package.')}
          </p>
        </div>

        <div className="platform-session-bar">
          {!session ? (
            <>
              <select
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value)}
                aria-label={t('Select model')}
              >
                {models.map((m) => (
                  <option key={m.id} value={m.id}>{m.name || m.id}</option>
                ))}
              </select>
              <label className="platform-checkbox compact">
                <input
                  type="checkbox"
                  checked={proactiveEnabled}
                  onChange={(e) => setProactiveEnabled(e.target.checked)}
                />
                <span>{t('Proactive')}</span>
              </label>
              <button type="button" className="platform-btn primary" onClick={handleStartSession} disabled={busy}>
                <Play size={15} /> {busy ? t('Starting...') : t('Start Session')}
              </button>
            </>
          ) : (
            <>
              <span className="platform-pill status-connected">
                {session.session_id} · {session.model_id}
              </span>
              <button type="button" className="platform-btn secondary" onClick={handleRunDemoScenario} disabled={busy}>
                <Zap size={15} /> {t('Run Demo Replay')}
              </button>
              <button type="button" className="platform-btn subtle" onClick={handleStopSession} disabled={busy}>
                <Square size={15} /> {t('Stop Session')}
              </button>
            </>
          )}
        </div>
      </header>

      {error && <div className="platform-banner error" role="alert">{error}</div>}

      <div className="platform-grid two-col-wide">
        <div className="platform-column">
          <section className="platform-card">
            <header className="platform-card-head">
              <div>
                <p className="platform-eyebrow">{t('Unified Observation Ingress')}</p>
                <h3><Camera size={16} /> {t('Multimodal Stream Input')}</h3>
              </div>
              <div className="platform-btn-group">
                <button type="button" className="platform-btn subtle" onClick={handleToggleCamera}>
                  <Camera size={14} /> {cameraActive ? t('Stop Camera') : t('Start Camera')}
                </button>
                {cameraActive && session && (
                  <button
                    type="button"
                    className={`platform-btn ${autoStreamFrames ? 'primary' : 'secondary'}`}
                    onClick={() => setAutoStreamFrames((v) => !v)}
                  >
                    {autoStreamFrames ? t('Streaming Frames...') : t('Stream Camera')}
                  </button>
                )}
              </div>
            </header>

            <div className="camera-preview-box">
              <video ref={videoRef} autoPlay playsInline muted hidden={!cameraActive} />
              {!cameraActive && (
                <p className="platform-muted">
                  {t('Camera is off. Start webcam capture, upload an image frame, or inject text observations below.')}
                </p>
              )}
            </div>

            <form className="platform-form-row" onSubmit={handleIngestText}>
              <input
                type="text"
                value={obsText}
                disabled={!session}
                onChange={(e) => setObsText(e.target.value)}
                placeholder={t('Send an observation event (e.g. Placed keys on the wooden desk)')}
              />
              <button type="submit" className="platform-btn primary" disabled={!session || !obsText.trim()}>
                <Send size={14} /> {t('Ingest')}
              </button>
              <label className={`platform-btn secondary ${!session ? 'disabled' : ''}`}>
                <Upload size={14} /> {t('Image Frame')}
                <input type="file" accept="image/*" hidden disabled={!session} onChange={handleUploadImage} />
              </label>
            </form>
          </section>

          <section className="platform-card">
            <header className="platform-card-head">
              <div>
                <p className="platform-eyebrow">{t('Grounded QA')}</p>
                <h3>{t('Ask StreamHarness')}</h3>
              </div>
              {session && (
                <button
                  type="button"
                  className="platform-btn subtle"
                  onClick={() => triggerProactiveTick(session.session_id).then(() => refreshSessionData(session.session_id))}
                >
                  <Zap size={14} /> {t('Evaluate Proactive')}
                </button>
              )}
            </header>

            <form className="platform-form-row" onSubmit={handleAsk}>
              <input
                type="text"
                value={question}
                disabled={!session || asking}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder={t('Ask about recent scenes, objects, or tasks (e.g. Where did I put my keys?)')}
              />
              <button type="submit" className="platform-btn primary" disabled={!session || asking || !question.trim()}>
                <Send size={14} /> {asking ? t('Thinking...') : t('Ask')}
              </button>
            </form>

            {qaHistory.length === 0 ? (
              <p className="platform-muted">{t('Answers and retrieved evidence will appear here.')}</p>
            ) : (
              <div className="qa-result-list">
                {qaHistory.map((item) => (
                  <article key={item.id} className="qa-result-card">
                    <p className="qa-question"><strong>Q:</strong> {item.question}</p>
                    <p className="qa-answer">{item.answer}</p>
                    <div className="platform-tag-row">
                      <span className="platform-tag">{item.model_used}</span>
                      <span className="platform-tag">{item.latency_ms} ms</span>
                      <span className="platform-tag">{(item.evidence || []).length} evidence</span>
                    </div>
                  </article>
                ))}
              </div>
            )}
          </section>

          <TaskMonitor
            tasks={tasks}
            disabled={!session}
            onCreateTask={async (payload) => {
              if (!session?.session_id) return
              await createSessionTask(session.session_id, payload)
              await refreshSessionData(session.session_id)
            }}
            onCancelTask={async (taskId) => {
              if (!session?.session_id) return
              await cancelSessionTask(session.session_id, taskId)
              await refreshSessionData(session.session_id)
            }}
          />
        </div>

        <div className="platform-column">
          {runtimeMetrics && (
            <section className="platform-card">
              <header className="platform-card-head">
                <div>
                  <p className="platform-eyebrow">{t('Observability')}</p>
                  <h3><Activity size={16} /> {t('Streaming & Scheduling Metrics')}</h3>
                </div>
              </header>
              <div className="metrics-grid">
                <div className="metric-box"><small>Observations</small><strong>{runtimeMetrics.observations_received}</strong></div>
                <div className="metric-box"><small>Dropped</small><strong>{runtimeMetrics.observations_dropped}</strong></div>
                <div className="metric-box"><small>Proactive Alerts</small><strong>{runtimeMetrics.proactive_alerts_emitted}</strong></div>
                <div className="metric-box"><small>Ingest P95</small><strong>{runtimeMetrics.ingest_latency_p95_ms} ms</strong></div>
                <div className="metric-box"><small>Queries</small><strong>{runtimeMetrics.queries_answered}</strong></div>
                <div className="metric-box"><small>Query P95</small><strong>{runtimeMetrics.query_latency_p95_ms} ms</strong></div>
              </div>
            </section>
          )}

          <EventTimeline events={events} connectionState={eventConnState} />

          <section className="platform-card">
            <header className="platform-card-head">
              <div>
                <p className="platform-eyebrow">{t('Evidence & Interaction Store')}</p>
                <h3><Database size={16} /> {t('Session Memories')}</h3>
              </div>
              <span className="platform-pill">{memories.length}</span>
            </header>
            {memories.length === 0 ? (
              <p className="platform-muted">{t('Ingested observations and interactions will populate here.')}</p>
            ) : (
              <ul className="memory-mini-list">
                {memories.map((mem) => (
                  <li key={mem.memory_id} className="memory-mini-item">
                    <div>
                      <span className="platform-tag">{mem.tier}</span>
                      <p>{mem.content}</p>
                    </div>
                    <button
                      type="button"
                      className="platform-btn subtle"
                      onClick={() => handleDeleteMemory(mem.memory_id)}
                      title={t('Delete memory')}
                    >
                      <Trash2 size={14} />
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </section>
        </div>
      </div>
    </div>
  )
}
