import { useEffect, useState } from 'react'
import { CheckCircle2, Cpu, RefreshCw, Save, Server, Sliders, Smartphone } from 'lucide-react'
import {
  fetchPlatformCapabilities,
  fetchPlatformHealth,
  getRuntimeApiBaseUrl,
  listDevices,
  registerDevice,
  setRuntimeApiBaseUrl
} from '../../api/platformApi.js'
import { sharedCaptureManager } from '../../capture/captureManager.js'
import { useLanguage } from '../../i18n.jsx'

export default function SettingsPage() {
  const { t } = useLanguage()
  const [apiBaseInput, setApiBaseInput] = useState(() => getRuntimeApiBaseUrl())
  const [health, setHealth] = useState(null)
  const [caps, setCaps] = useState(null)
  const [devices, setDevices] = useState([])
  const [statusMsg, setStatusMsg] = useState('')
  const [errorMsg, setErrorMsg] = useState('')

  const [captureProfile, setCaptureProfile] = useState(() => sharedCaptureManager.getState().profile)
  const [deviceName, setDeviceName] = useState('Rokid Glass Studio')
  const [deviceType, setDeviceType] = useState('rokid')

  const testBackend = async (urlOverride) => {
    setErrorMsg('')
    setStatusMsg('')
    try {
      const [h, c, d] = await Promise.all([
        fetchPlatformHealth({ baseUrl: urlOverride }),
        fetchPlatformCapabilities({ baseUrl: urlOverride }),
        listDevices({ baseUrl: urlOverride }).catch(() => ({ devices: [] }))
      ])
      setHealth(h)
      setCaps(c)
      setDevices(d.devices || [])
      setStatusMsg(`Connected to ${h.platform} v${h.version} (protocol ${h.protocol_version}).`)
    } catch (err) {
      setHealth(null)
      setCaps(null)
      setErrorMsg(err?.message || 'Unable to reach /v2/health on this backend URL.')
    }
  }

  useEffect(() => {
    testBackend(apiBaseInput)
  }, [])

  const handleSaveApiBase = (event) => {
    event.preventDefault()
    const saved = setRuntimeApiBaseUrl(apiBaseInput)
    setApiBaseInput(saved)
    testBackend(saved)
  }

  const handleResetApiBase = () => {
    const saved = setRuntimeApiBaseUrl('')
    setApiBaseInput(saved)
    testBackend(saved)
  }

  const handleSaveCapture = (event) => {
    event.preventDefault()
    sharedCaptureManager.updateProfile({
      targetFps: Number(captureProfile.targetFps) || 1,
      width: Number(captureProfile.width) || 1280,
      height: Number(captureProfile.height) || 720,
      quality: Number(captureProfile.quality) || 0.8
    })
    setStatusMsg('Capture profile updated for shared CaptureManager.')
  }

  const handleRegisterDevice = async (event) => {
    event.preventDefault()
    try {
      await registerDevice({
        device_id: `${deviceType}_${Date.now().toString(36)}`,
        device_type: deviceType,
        name: deviceName,
        capture_profile: {
          target_fps: Number(captureProfile.targetFps) || 1,
          resolution: [Number(captureProfile.width) || 1280, Number(captureProfile.height) || 720]
        }
      })
      const d = await listDevices()
      setDevices(d.devices || [])
      setStatusMsg('Device registered.')
    } catch (err) {
      setErrorMsg(err?.message || 'Failed to register device.')
    }
  }

  return (
    <div className="platform-page">
      <header className="platform-hero">
        <div>
          <p className="platform-eyebrow">{t('Platform Configuration')}</p>
          <h1><Sliders size={22} /> {t('Settings & Devices')}</h1>
          <p className="platform-muted">
            {t('Configure backend API endpoint, inspect registered models & harnesses, adjust shared capture profile, and manage bound devices.')}
          </p>
        </div>
      </header>

      {statusMsg && <div className="platform-banner success"><CheckCircle2 size={15} /> {statusMsg}</div>}
      {errorMsg && <div className="platform-banner warning">{errorMsg}</div>}

      <div className="platform-grid two-col">
        <form className="platform-card" onSubmit={handleSaveApiBase}>
          <header className="platform-card-head">
            <div>
              <p className="platform-eyebrow">{t('Backend Connection')}</p>
              <h3><Server size={16} /> {t('API Endpoint')}</h3>
            </div>
            {health && <span className="platform-pill status-connected">v2 online</span>}
          </header>
          <label className="platform-field">
            <span>{t('Backend API Base URL')}</span>
            <input
              type="text"
              value={apiBaseInput}
              onChange={(e) => setApiBaseInput(e.target.value)}
              placeholder="/api or http://127.0.0.1:8000"
            />
          </label>
          <div className="platform-btn-group">
            <button type="submit" className="platform-btn primary"><Save size={14} /> {t('Save & Test')}</button>
            <button type="button" className="platform-btn subtle" onClick={handleResetApiBase}>
              <RefreshCw size={14} /> {t('Reset Default')}
            </button>
          </div>
        </form>

        <form className="platform-card" onSubmit={handleSaveCapture}>
          <header className="platform-card-head">
            <div>
              <p className="platform-eyebrow">{t('Capture Profile')}</p>
              <h3><Sliders size={16} /> {t('Shared Camera Budget')}</h3>
            </div>
          </header>
          <div className="platform-form-grid">
            <label className="platform-field">
              <span>{t('Target FPS')}</span>
              <input
                type="number"
                step="0.5"
                min="0.2"
                max="10"
                value={captureProfile.targetFps}
                onChange={(e) => setCaptureProfile((p) => ({ ...p, targetFps: e.target.value }))}
              />
            </label>
            <label className="platform-field">
              <span>{t('Resolution Width')}</span>
              <input
                type="number"
                min="320"
                max="1920"
                value={captureProfile.width}
                onChange={(e) => setCaptureProfile((p) => ({ ...p, width: e.target.value }))}
              />
            </label>
            <label className="platform-field">
              <span>{t('Resolution Height')}</span>
              <input
                type="number"
                min="240"
                max="1080"
                value={captureProfile.height}
                onChange={(e) => setCaptureProfile((p) => ({ ...p, height: e.target.value }))}
              />
            </label>
          </div>
          <button type="submit" className="platform-btn primary"><Save size={14} /> {t('Apply Capture Profile')}</button>
        </form>

        <section className="platform-card">
          <header className="platform-card-head">
            <div>
              <p className="platform-eyebrow">{t('Model Registry')}</p>
              <h3><Cpu size={16} /> {t('Configured Backbones')}</h3>
            </div>
          </header>
          {!caps ? (
            <p className="platform-muted">{t('Connect to a v2 backend to inspect registered models.')}</p>
          ) : (
            <ul className="session-mini-list">
              {(caps.models || []).map((m) => (
                <li key={m.id} className="session-mini-item">
                  <div>
                    <strong>{m.name}</strong>
                    <small>{m.id} · provider={m.provider} · modalities={m.modalities?.join(', ')}</small>
                  </div>
                  <span className={`platform-pill ${m.available ? 'status-connected' : 'status-cancelled'}`}>
                    {m.available ? 'ready' : 'key needed'}
                  </span>
                </li>
              ))}
            </ul>
          )}
        </section>

        <section className="platform-card">
          <header className="platform-card-head">
            <div>
              <p className="platform-eyebrow">{t('Device Registry')}</p>
              <h3><Smartphone size={16} /> {t('Connected Clients & Glasses')}</h3>
            </div>
          </header>
          <form className="platform-form-row" onSubmit={handleRegisterDevice}>
            <select value={deviceType} onChange={(e) => setDeviceType(e.target.value)}>
              <option value="rokid">Rokid Glasses</option>
              <option value="browser">Web Browser</option>
            </select>
            <input
              type="text"
              value={deviceName}
              onChange={(e) => setDeviceName(e.target.value)}
              placeholder={t('Device label')}
            />
            <button type="submit" className="platform-btn primary">{t('Register')}</button>
          </form>
          {devices.length === 0 ? (
            <p className="platform-muted">{t('No devices registered yet.')}</p>
          ) : (
            <ul className="session-mini-list">
              {devices.map((d) => (
                <li key={d.device_id} className="session-mini-item">
                  <div>
                    <strong>{d.name}</strong>
                    <small>{d.device_type} · {d.session_id ? `bound: ${d.session_id}` : 'unbound'}</small>
                  </div>
                  <span className="platform-tag">{d.capture_profile?.target_fps || 1} fps</span>
                </li>
              ))}
            </ul>
          )}
        </section>
      </div>
    </div>
  )
}
