import { useState } from 'react'
import { buildPlatformUrl } from '../api/platformApi.js'
import { useLanguage } from '../i18n.jsx'

export default function EvidenceFrame({ sessionId, path, timestamp }) {
  const { t } = useLanguage()
  const [failedUrl, setFailedUrl] = useState('')
  if (!sessionId || typeof path !== 'string' || !/\.(jpe?g|png|webp)$/i.test(path)) return null
  const parts = path.split('/')
  if (parts.some(part => !part || part === '.' || part === '..')) return null
  const url = buildPlatformUrl(`/v2/sessions/${encodeURIComponent(sessionId)}/media/${parts.map(encodeURIComponent).join('/')}`)
  if (failedUrl === url) return <small>{t('Evidence frame unavailable')}</small>
  return (
    <a className="platform-frame" href={url} target="_blank" rel="noreferrer">
      <img src={url} alt={t('Evidence frame')} loading="lazy" onError={() => setFailedUrl(url)} />
      {Number.isFinite(timestamp) && <small>{timestamp.toFixed(2)} s</small>}
    </a>
  )
}
