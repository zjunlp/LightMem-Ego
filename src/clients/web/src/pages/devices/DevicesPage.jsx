import { useState } from 'react'
import { Download, Smartphone, Glasses, MonitorSmartphone } from 'lucide-react'
import { listDevices, registerDevice } from '../../api/platformApi.js'
import { sharedCaptureManager } from '../../capture/captureManager.js'
import { repository } from '../../components/SiteHeader.jsx'
import { useLanguage } from '../../i18n.jsx'

export default function DevicesPage() {
  const { language, t } = useLanguage()
  const zh = language === 'zh'
  const [devices, setDevices] = useState(null)
  const [statusMsg, setStatusMsg] = useState('')
  const [errorMsg, setErrorMsg] = useState('')
  const captureProfile = sharedCaptureManager.getState().profile
  const [deviceName, setDeviceName] = useState('Rokid Glass Studio')
  const [deviceType, setDeviceType] = useState('rokid')

  const handleRegisterDevice = async (event) => {
    event.preventDefault()
    setErrorMsg('')
    setStatusMsg('')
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
      setStatusMsg(zh ? '已注册设备' : 'Device registered.')
    } catch (err) {
      setErrorMsg(err?.message || 'Failed to register device.')
    }
  }

  return <div className="interior devices platform-page">
    <header className="intro-title"><div><p className="kicker">LightMem-Ego / Capture</p><h1>{zh ? '设备' : 'Devices'}</h1>
      <p className="platform-muted">{zh ? '选择采集方式，或管理已注册的客户端。' : 'Choose a capture method or manage registered clients.'}</p></div></header>
    <div className="platform-grid two-col">
      <section className="platform-card">
        <h3><Glasses/>Rokid</h3>
        <p className="platform-muted">{zh ? '在眼镜上安装 APK，在采集与问答中打开眼镜连接，按页面提示配对。注册设备只保存采集配置。' : 'Install the APK on your glasses. Open Collect & Ask and use the glasses connection controls to pair. Registering a device only saves its capture profile.'}</p>
        <div className="platform-btn-group">
          <a className="platform-btn primary" href={repository+'/releases/download/v1.0.0/app-release.apk'}><Download size={16}/> Android APK</a>
          <a className="platform-btn secondary" href="#/collect">{t('Collect & Ask')}</a>
        </div>
      </section>
      <section className="platform-card">
        <h3><MonitorSmartphone/>{zh ? '电脑与手机' : 'Desktop & mobile'}</h3>
        <p className="platform-muted">{zh ? '使用浏览器打开实验台，创建会话后开启摄像头并允许访问。' : 'Open Playground in your browser, create a session and grant camera access when you start capture.'}</p>
        <a className="platform-btn secondary" href="#/playground?source=camera">{zh ? '打开实验台' : 'Open Playground'}</a>
      </section>
    </div>
    {statusMsg && <p role="status">{statusMsg}</p>}
    {errorMsg && <p role="alert">{errorMsg}</p>}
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
          <button type="button" className="platform-btn secondary" onClick={async () => {
            setErrorMsg('')
            try { setDevices((await listDevices()).devices) } catch (err) { setErrorMsg(err.message) }
          }}>{zh ? '加载设备列表' : 'Load registered devices'}</button>
          {devices === null ? null : devices.length === 0 ? (
            <p className="platform-muted">{t('No devices registered yet.')}</p>
          ) : (
            <ul className="session-mini-list">
              {devices.map((d) => (
                <li key={d.device_id} className="session-mini-item">
                  <div>
                    <strong>{d.name}</strong>
                    <small>{d.device_id} · {d.device_type} · {d.session_id ? `bound: ${d.session_id}` : 'unbound'}</small>
                  </div>
                  <span className="platform-tag">{d.capture_profile?.target_fps || 1} fps</span>
                </li>
              ))}
            </ul>
          )}
        </section>
  </div>
}
