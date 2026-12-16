import { useState } from 'react'
import { CheckCircle2, Save, Sliders } from 'lucide-react'
import { sharedCaptureManager } from '../../capture/captureManager.js'
import { useLanguage } from '../../i18n.jsx'

export default function RuntimeSettings() {
  const { language, t } = useLanguage()
  const [statusMsg, setStatusMsg] = useState('')
  const [captureProfile, setCaptureProfile] = useState(() => sharedCaptureManager.getState().profile)
  const handleSaveCapture = (event) => {
    event.preventDefault()
    sharedCaptureManager.updateProfile({
      targetFps: Number(captureProfile.targetFps) || 1,
      width: Number(captureProfile.width) || 1280,
      height: Number(captureProfile.height) || 720,
      quality: Number(captureProfile.quality) || 0.8
    })
    setStatusMsg(language==='zh'?'采样设置已应用。':'Capture settings applied.')
  }

  return (
    <div className="runtime-settings">
      {statusMsg && <div className="platform-banner success"><CheckCircle2 size={15} /> {statusMsg}</div>}
        <form className="platform-card" onSubmit={handleSaveCapture}>
          <header className="platform-card-head">
            <div>
              <p className="platform-eyebrow">{t('Capture Profile')}</p>
              <h3><Sliders size={16} /> {language==='zh'?'采样与分辨率':'Sampling & resolution'}</h3>
            </div>
          </header>
          <div className="platform-form-grid">
            <label className="platform-field">
              <span>{t('Target FPS')}</span>
              <input
                type="number"
                step="0.1"
                min="0.2"
                max="5"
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

    </div>
  )
}
