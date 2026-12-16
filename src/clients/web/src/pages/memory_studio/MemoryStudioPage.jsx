import { BookOpenText, Database } from 'lucide-react'
import CurrentSessionMemoryEditor from '../../components/CurrentSessionMemoryEditor.jsx'
import MemoryPanel from '../../components/MemoryPanel.jsx'
import { MemoryEditProvider } from '../../hooks/useSessionMemoryEditor.jsx'
import { useLanguage } from '../../i18n.jsx'
import ActiveMemories from './ActiveMemories.jsx'

export default function MemoryStudioPage({active=true, sessionId, publications, titles, onRename, onPublish}) {
  const {language,t} = useLanguage()
  const title = titles[sessionId]?.title || sessionId
  return <section className="memory-page" aria-label={t('Memories')} hidden={!active}>
    <header className="page-heading">
      <div><span className="page-heading-icon"><BookOpenText size={19}/></span>
        <div><p>{t('Session memory')}</p><h1>{language === 'zh' ? '记忆工作室' : 'Memory Studio'}</h1></div>
      </div>
      {sessionId ? <span className="page-heading-context current-session-context">
        {t('Current session · {value1}',{value1:title})}<small>{sessionId}</small>
      </span> : <div className="memory-links">
        <a href="/#/collect">{t('Collect & Ask')}</a>
        <a href="/history-demo/" data-history-demo-nav="true">{language === 'zh' ? '视频提问' : 'Video & Ask'}</a>
      </div>}
    </header>
    {active && <ActiveMemories/>}
    <MemoryEditProvider onPublication={onPublish}>
      <div className={sessionId ? 'memory-page-layout' : 'studio-catalog'}>
        <MemoryPanel standalone active={active} authoritativeUpdates={publications} sessionTitles={titles}
          onSessionTitleUpdated={onRename}/>
        {sessionId && <aside className="memory-current-session">
          <div className="memory-current-session-heading"><Database size={16}/><span>{t('Current session memory')}</span></div>
          <CurrentSessionMemoryEditor active={active} sessionId={sessionId} sessionTitle={title}
            onSessionTitleUpdated={onRename} onPublication={onPublish}/>
        </aside>}
      </div>
    </MemoryEditProvider>
  </section>
}
