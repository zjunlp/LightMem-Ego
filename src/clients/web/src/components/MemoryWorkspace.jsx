import MemoryStudioPage from '../pages/memory_studio/MemoryStudioPage.jsx'
import { useEffect, useMemo, useState, useCallback } from 'react'
import { LanguageContext, translateText } from '../i18n.jsx'
import SiteHeader from './SiteHeader.jsx'

const LANGUAGE_KEY = 'lightmem-ego.ui-language.v1'
function initialLanguage() {
  try { return localStorage.getItem(LANGUAGE_KEY) === 'zh' ? 'zh' : 'en' }
  catch { return 'en' }
}

// This entry does not mount the capture hooks or request camera permissions.
export default function MemoryWorkspace() {
  const [language, setLanguage] = useState(initialLanguage)
  const [publications, setPublications] = useState(() => new Map())
  const [titles, setTitles] = useState({})
  const t = useMemo(() => (text, params) => translateText(language, text, params), [language])
  useEffect(() => {
    document.documentElement.lang = language === 'zh' ? 'zh-CN' : 'en'
    document.title = `${t('Memories')} · LightMem-Ego`
    try { localStorage.setItem(LANGUAGE_KEY, language) } catch {}
  }, [language, t])
  useEffect(() => {
    const sync = event => { if (event.key === LANGUAGE_KEY || event.key === null) setLanguage(initialLanguage()) }
    window.addEventListener('storage', sync)
    return () => window.removeEventListener('storage', sync)
  }, [])
  const publish = useCallback(update => setPublications(current => {
    const previous = current.get(update.sessionId)
    if ((previous?.memory?.memoryVersion || 0) > (update.memory?.memoryVersion || 0)) return current
    return new Map(current).set(update.sessionId, update)
  }), [])
  const rename = useCallback(snapshot => setTitles(current => ({ ...current, [snapshot.sessionId]: snapshot })), [])
  return <LanguageContext.Provider value={{ language, t }}>
    <SiteHeader route="memory" setLanguage={setLanguage} standalone />
    <div className="app-shell">
      <main className="app-page is-memory-page">
        <MemoryStudioPage publications={publications} titles={titles} onRename={rename} onPublish={publish}/>
      </main>
    </div>
  </LanguageContext.Provider>
}
