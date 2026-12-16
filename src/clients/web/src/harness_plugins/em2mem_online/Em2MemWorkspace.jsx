import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import AskPanel from '../../components/AskPanel.jsx'
import LiveView from '../../components/LiveView.jsx'
import { BackendFeaturesProvider, useBackendFeatures } from '../../components/BackendFeatures.jsx'
import { getSessionTitle } from '../../api/lightmem_egoApi.js'
import { useAskLightMemEgo } from '../../hooks/useAskLightMemEgo.js'
import { useRealtimeStream } from '../../hooks/useRealtimeStream.js'
import { useLanguage } from '../../i18n.jsx'
import MemoryStudioPage from '../../pages/memory_studio/MemoryStudioPage.jsx'
import useDemoTestAutoQuestion from '../../scenarios/smart_glasses/useDemoTestAutoQuestion.js'

export default function Em2MemWorkspace({ route }) {
  return <BackendFeaturesProvider><Workspace route={route}/></BackendFeaturesProvider>
}

function Workspace({ route }) {
  const { t } = useLanguage()
  const features = useBackendFeatures()
  const [activePanel, setActivePanel] = useState('live')
  const [memoryPublications, setMemoryPublications] = useState(() => new Map())
  const [sessionTitles, setSessionTitles] = useState({})
  const titleLoadGenerationRef = useRef(0)
  const stream = useRealtimeStream()
  const ask = useAskLightMemEgo(stream.sessionId, {
    syncBeforeAsk: stream.syncBeforeAsk,
    isDemoMode: stream.isDemoMode,
    askBaseUrl: stream.askBaseUrl,
    askStreamEndpoint: stream.askStreamEndpoint
  })

  const publishedVersionsRef = useRef(new Map())
  const handleMemoryPublication = useCallback((update) => {
    const version = update.memory?.memoryVersion || 0
    const previous = publishedVersionsRef.current.get(update.sessionId) || 0
    if (version < previous) return
    if (version > previous) {
      publishedVersionsRef.current.set(update.sessionId, version)
      if (update.sessionId === stream.sessionId) ask.reset()
    }
    setMemoryPublications((current) => {
      const previousUpdate = current.get(update.sessionId)
      if (previousUpdate && version < (previousUpdate.memory?.memoryVersion || 0)) return current
      const next = new Map(current)
      next.set(update.sessionId, update)
      return next
    })
  }, [ask.reset, stream.sessionId])

  const openAskPanel = useCallback((panel) => {
    window.location.hash = '#/collect'
    setActivePanel(panel)
  }, [])

  const handleSessionTitleUpdated = useCallback((snapshot) => {
    if (!snapshot?.sessionId || typeof snapshot.title !== 'string') return
    const revision = Number.isInteger(snapshot.titleRevision) && snapshot.titleRevision >= 0
      ? snapshot.titleRevision
      : 0
    setSessionTitles((current) => {
      const previous = current[snapshot.sessionId]
      if (previous && revision <= previous.titleRevision) return current
      return {
        ...current,
        [snapshot.sessionId]: { ...snapshot, titleRevision: revision }
      }
    })
  }, [])

  useEffect(() => {
    if (!stream.sessionId || (features && !features.titleEditing)) return undefined
    const sessionId = stream.sessionId
    const generation = ++titleLoadGenerationRef.current
    const controller = new AbortController()
    getSessionTitle({ sessionId, signal: controller.signal }).then((snapshot) => {
      if (titleLoadGenerationRef.current === generation && snapshot.sessionId === sessionId) {
        handleSessionTitleUpdated(snapshot)
      }
    }).catch(() => {
      // The header falls back to the Session ID; the editor can retry this lookup.
    })
    return () => {
      titleLoadGenerationRef.current += 1
      controller.abort()
    }
  }, [handleSessionTitleUpdated, stream.sessionId, features?.titleEditing])

  useDemoTestAutoQuestion(stream, ask, openAskPanel)

  const resetAll = useMemo(() => {
    return () => {
      stream.reset()
      ask.reset()
      setActivePanel('live')
      window.location.hash = '#/collect'
    }
  }, [ask, stream])

  return (
    <>
      <section className="collect-page" aria-label={t('Collect & Ask')} hidden={route !== 'collect'}>
        <div className="mobile-tabs" role="tablist" aria-label={t("Live and AI workspace")}>
          <button className={activePanel === 'live' ? 'active' : ''} type="button" onClick={() => setActivePanel('live')}>{t('Live View')}</button>
          <button className={activePanel === 'ask' ? 'active' : ''} type="button" onClick={() => setActivePanel('ask')}>{t('Ask & Results')}</button>
        </div>

        <div className="product-layout">
          <div className={`panel-slot live-slot ${activePanel === 'live' ? 'active' : ''}`}>
            <LiveView stream={stream} onOpenAsk={() => setActivePanel('ask')} onReset={resetAll} />
          </div>
          <div className={`panel-slot ask-slot ${activePanel === 'ask' ? 'active' : ''}`}>
            <AskPanel
              stream={stream}
              ask={ask}
              onOpenLive={() => setActivePanel('live')}
              onReset={resetAll}
            />
          </div>
        </div>
      </section>

      <MemoryStudioPage active={route==='memory'} sessionId={stream.sessionId} publications={memoryPublications}
        titles={sessionTitles} onRename={handleSessionTitleUpdated} onPublish={handleMemoryPublication}/>
    </>
  )
}
