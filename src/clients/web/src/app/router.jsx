import { lazy, Suspense, useEffect, useMemo, useState } from 'react'
import SiteHeader from '../components/SiteHeader.jsx'
import HomePage from '../pages/home/HomePage.jsx'
import { LanguageContext, translateText } from '../i18n.jsx'

const Em2MemWorkspace = lazy(() => import('../harness_plugins/em2mem_online/Em2MemWorkspace.jsx'))
const PlaygroundPage = lazy(() => import('../pages/playground/PlaygroundPage.jsx'))
const ScenariosPage = lazy(() => import('../pages/scenarios/ScenariosPage.jsx'))
const DevicesPage = lazy(() => import('../pages/devices/DevicesPage.jsx'))

const LANGUAGE_STORAGE_KEY = 'lightmem-ego.ui-language.v1'

function getInitialLanguage() {
  try {
    return window.localStorage.getItem(LANGUAGE_STORAGE_KEY) === 'zh' ? 'zh' : 'en'
  } catch {
    return 'en'
  }
}

function locationState() {
  const [hash, query] = window.location.hash.slice(1).split('?')
  const path = (hash || window.location.pathname).replace(/\/$/, '')
  const route = {
    '/harness/em2mem': 'collect', '/harness/streamharness': 'playground',
    '/harness/session': 'session', '/collect': 'collect', '/memory': 'memory',
    '/playground': 'playground', '/settings': 'playground', '/devices': 'devices', '/scenarios': 'scenarios'
  }[path] || 'home'
  const params = new URLSearchParams(hash ? query : window.location.search)
  if (path === '/harness/streamharness') params.set('harness', 'streamharness')
  if (path === '/settings') params.set('settings','1')
  return { route, params }
}

export default function App() {
  const [{ route, params }, setPage] = useState(locationState)
  const [activeSession, setActiveSession] = useState(null)
  const [language, setLanguage] = useState(getInitialLanguage)
  // Preserve capture and unsaved memory edits across client-side navigation.
  const [workspaceMounted, setWorkspaceMounted] = useState(false)
  useEffect(() => {
    if (route === 'collect' || route === 'memory') setWorkspaceMounted(true)
  }, [route])

  useEffect(() => {
    const syncRoute = () => {
      setPage(locationState())
      window.scrollTo(0, 0)
    }
    window.addEventListener('hashchange', syncRoute)
    return () => window.removeEventListener('hashchange', syncRoute)
  }, [])

  useEffect(() => {
    document.documentElement.lang = language === 'zh' ? 'zh-CN' : 'en'
    try {
      window.localStorage.setItem(LANGUAGE_STORAGE_KEY, language)
    } catch { /* Language switching still works when browser storage is unavailable. */ }
  }, [language])

  const t = useMemo(() => (text, params) => translateText(language, text, params), [language])

  return (
    <LanguageContext.Provider value={{ language, t }}>
      <SiteHeader route={route} setLanguage={setLanguage} />
      <div className={route === 'home' ? '' : 'app-shell'}>
        <main className={route === 'home' ? '' : 'app-page' + (route === 'memory' ? ' is-memory-page' : '')}>
          {route === 'home' && <HomePage />}
          <Suspense fallback={<p role="status">{language === 'zh' ? '加载中…' : 'Loading…'}</p>}>
            {route === 'scenarios' && <ScenariosPage />}
            {route === 'devices' && <DevicesPage />}
            {['playground', 'session'].includes(route) && (
              <PlaygroundPage key={params.toString()} params={params} activeSession={activeSession}
                onOpenSession={setActiveSession}/>
            )}
            {workspaceMounted && <Em2MemWorkspace route={route}/>}
          </Suspense>
        </main>
      </div>
    </LanguageContext.Provider>
  )
}
