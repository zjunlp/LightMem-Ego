import { useEffect, useRef, useState } from 'react'
import { Cpu, History, Plus, SlidersHorizontal, X, ChevronDown, Radio, Settings2, Square } from 'lucide-react'
import { createPlatformSession, fetchPlatformCapabilities, listPlatformSessions, stopPlatformSession } from '../../api/platformApi.js'
import { sharedCaptureManager } from '../../capture/captureManager.js'
import { pluginFor } from '../../harness_plugins/registry.js'
import { stories } from '../../scenarios/everyday/stories.js'
import SessionTitleEditor from '../../components/SessionTitleEditor.jsx'
import { useLanguage } from '../../i18n.jsx'
import RuntimeSettings from './RuntimeSettings.jsx'
import SessionWorkbench from './SessionWorkbench.jsx'

import { modelsFor, preferred, modelLabel, isStreaming, sourcesFor, transportFor } from './catalog.js'

function Drawer({ title, close, children }) {
  const ref = useRef(null)
  useEffect(() => {
    const el = ref.current
    el.showModal?.()
    if (!el.open) el.setAttribute('open','')
    return () => el.close?.()
  }, [])
  return <dialog className="pg-drawer platform-page" ref={ref} aria-label={title} onCancel={close}
    onClick={e => { if (e.target === ref.current && e.clientX < ref.current.getBoundingClientRect().left) close() }}>
    <div className="pg-drawer-head"><h2>{title}</h2><button className="pg-icon" aria-label="Close" onClick={close}><X size={18}/></button></div>
    {children}
  </dialog>
}

export default function PlaygroundPage({params = new URLSearchParams(), activeSession, onOpenSession}) {
  const { language, t } = useLanguage()
  const zh = language === 'zh'
  const [registry, setRegistry] = useState(null)
  const [harness, setHarness] = useState('')
  const [model, setModel] = useState('')
  const [source, setSource] = useState('sample')
  const [proactive, setProactive] = useState(false)
  const [title, setTitle] = useState('')
  const [session, setSession] = useState(null)
  const [history, setHistory] = useState([])
  const [drawer, setDrawer] = useState(params.has('settings') ? 'settings' : '')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [clip, setClip] = useState(stories.find(s=>s.id===params.get('story')) || stories[0])
  const initial = useRef(params.size ? null : activeSession)
  const creating = useRef(null)
  const recent = useRef(new Map())
  const selected = registry?.harnesses.find(h => h.id === harness)
  const choices = modelsFor(registry, selected)
  const backbone = choices.find(m => m.id === model)
  const selectable = m => !!m && (m.available || m.provider==='qwen_vl')
  const plugin = pluginFor(harness)
  const Workspace = plugin?.Workspace || SessionWorkbench
  const transport = transportFor(source, plugin)
  const sources = sourcesFor(selected, plugin, language)
  function update(next) {
    setSession(next)
    onOpenSession?.(next)
  }
  function restore(item) {
    setSession(item)
    if (item.clipId) setClip(stories.find(s=>s.id===item.clipId) || stories[0])
    setHarness(item.harness_id)
    setModel(item.model_id)
    setProactive(!!item.frozen_config?.runtime?.proactive)
    setSource(item.uiSource || item.capabilities?.metadata?.default_source || (item.transport_id === 'text_events' ? 'text' : item.transport_id === 'video_chunks' ? 'chunks' :
      item.device_type === 'rokid' ? 'glasses' : 'camera'))
    setDrawer('')
  }
  useEffect(() => {
    let current = true
    fetchPlatformCapabilities().then(caps => {
      if (!current) return
      setRegistry(caps)
      if (initial.current) return restore(initial.current)
      const preset = caps.profiles?.find(p=>p.id===params.get('profile'))
      const auto = params.get('source') === 'cockpit' && caps.harnesses.find(x=>x.metadata?.simulation)
      const defaultProfile = caps.profiles?.find(p => p.id === caps.default_profile)
      const id = params.get('harness') || preset?.harness || auto?.id || defaultProfile?.harness || 'em2mem_online'
      const h = caps.harnesses.find(x=>x.id===id) || caps.harnesses[0]
      if (!h) throw new Error('No enabled harness')
      setHarness(h.id)
      setModel(preferred(caps,h,preset?.model))
      setProactive(Boolean(h.supports_proactive))
      const src = params.get('source') || preset?.source?.transport
      setSource(pluginFor(h.id)?.inputs?.[src] ? src : params.get('device')==='rokid' ? 'glasses' :
        sourcesFor(h, pluginFor(h.id), language).some(([key])=>src===key) ? src : h.metadata?.default_source || 'sample')
    }).catch(err=>{if(current) setError(err.message)})
    return () => {current = false}
  }, [])
  useEffect(() => {
    if (sources.length && !sources.some(([id])=>id===source)) setSource(sources[0][0])
  }, [harness, registry])
  function change(fn) {
    if (session) { update(null); setTitle('') }
    setError('')
    fn()
  }
  async function ensureSession() {
    if (session) return Promise.resolve(session)
    if (creating.current) return creating.current
    if (!backbone?.available) throw new Error(zh?'该模型不可用，请在设置中选择其他模型。':'This model is unavailable. Choose another model in Settings.')
    setError('')
    setBusy(true)
    const capture = sharedCaptureManager.getState().profile
    creating.current = createPlatformSession({
      title: title.trim() || undefined, harness_id: harness, model_id: model, transport_id: transport,
      device_type: source==='glasses'?'rokid':'browser',
      capture: {target_fps: Math.min(5,capture.targetFps)},
      runtime: { proactive, memory: Boolean(selected.supports_memory_read) }
    }).then(res => {
      const ui = {uiSource: source, clipId: clip.id}
      recent.current.set(res.session.session_id, ui)
      const next = {...res.session, ...ui}
      update(next)
      setDrawer('')
      return next
    }).finally(()=>{creating.current=null;setBusy(false)})
    return creating.current
  }
  async function openHistory() {
    setDrawer('history')
    try { setHistory(((await listPlatformSessions()).sessions || []).map(item=>({...item,...recent.current.get(item.session_id)}))) }
    catch(err){setError(err.message)}
  }
  async function stop(item) {
    try {
      await stopPlatformSession(item.session_id)
      if (session?.session_id===item.session_id) change(()=>{})
      setHistory(rows=>rows.map(s=>s.session_id===item.session_id?{...s,active:false}:s))
    } catch(err){setError(err.message)}
  }
  const settings = zh?'实验配置':'Settings'
  const historyLabel = zh?'会话记录':'Sessions'
  return <div className="interior platform-page pg">
    <header className="pg-head">
      <div><span className="pg-mark"><Radio size={21}/></span><h1>Playground</h1></div>
      <div>
        <button onClick={openHistory} className="pg-secondary"><History size={16}/>{historyLabel}</button>
        <button onClick={()=>setDrawer('settings')} className="pg-primary" aria-label={settings}><SlidersHorizontal size={16}/>{settings}</button>
      </div>
    </header>
    <div className="pg-options">
      <label><span>Agent Harness</span>
        <select aria-label="Harness" disabled={busy} value={harness} onChange={e => change(()=>{
          const h=registry.harnesses.find(item=>item.id===e.target.value)
          setHarness(h.id);setModel(preferred(registry,h));setProactive(!!h.supports_proactive)
          if (h.metadata?.default_source) setSource(h.metadata.default_source)
          if (isStreaming(h) && !pluginFor(h.id)?.Workspace) setDrawer('settings')
        })}>{registry?.harnesses.map(h=><option value={h.id} key={h.id}>{h.name}{h.metadata?.simulation ? (zh?' · 模拟':' · Simulation') : ''}</option>)}</select><ChevronDown/>
      </label>
      <label><span>{zh?'输入源':'Input Source'}</span>
        <select aria-label="Input Source" value={source} disabled={busy} onChange={e=>change(()=>setSource(e.target.value))}>
          {sources.map(([id,name])=><option key={id} value={id}>{plugin?.inputs?.[id]?.[language] || name}</option>)}
        </select><ChevronDown/>
      </label>
      <button className="pg-model" onClick={()=>setDrawer('settings')}><Cpu size={16}/><span>{selectable(backbone) ? modelLabel(backbone,zh) : (zh?'查看模型':'View models')}</span><Settings2 size={15}/></button>
    </div>
    {session && <div className="pg-current">
      <span className="running-dot"/><strong>{session.title || session.session_id}</strong>
      <SessionTitleEditor platform sessionId={session.session_id} title={session.title} onUpdated={v=>update({...session,title:v.title})}/>
      <small>{session.session_id}</small>
      <button onClick={()=>stop(session)}><Square size={13}/>{t('Stop Session')}</button>
      <button onClick={()=>change(()=>{})}><Plus size={15}/>{zh?'新会话':'New session'}</button>
    </div>}
    {error && <p role="alert" className="pg-error">{error}</p>}
    {selected && !selectable(backbone) && <section className="model-preview">
      <div className="pg-mark"><Cpu size={21}/></div>
      <h2>{selected.name}</h2>
      <p>{zh?'当前没有启用的模型。可以先使用 EM²Mem Online 或 StreamHarness。':
        'No model is online here yet. Try EM²Mem Online or StreamHarness.'}</p>
      <ul>{choices.map(m=><li key={m.id}>{modelLabel(m,zh)}</li>)}</ul>
      <a className="pg-primary" href="#/playground?harness=em2mem_online">{zh?'体验 EM²Mem Online':'Try EM²Mem Online'}</a>
    </section>}
    {selected && selectable(backbone) && <Workspace key={[harness,source,clip.id].join(':')} initialSession={session}
      descriptor={selected} source={source} clip={clip} onClip={next=>change(()=>setClip(next))}
      ensureSession={ensureSession} proactive={proactive} onDisconnect={()=>update(null)}/>}
    <nav className="pg-links">
      <a href="#/memory">{zh?'记忆工作室':'Memory Studio'} ↗</a>
      <a href="#/collect">{t('Collect & Ask')} ↗</a>
      <a href="/history-demo/">{zh?'历史视频回放':'Video replay'} ↗</a>
    </nav>
    {drawer && <Drawer title={drawer==='settings'?settings:historyLabel} close={()=>setDrawer('')}>
      {error && <p role="alert" className="pg-error">{error}</p>}
      {drawer==='settings'?<>
        <section className="platform-card">
          <h3>{selected?.name}</h3>
          <label className="platform-field">Backbone
            <select aria-label="Backbone Model" value={model} disabled={busy} onChange={e=>change(()=>setModel(e.target.value))}>
              {choices.map(m=><option key={m.id} value={m.id} disabled={!selectable(m)}>{modelLabel(m,zh)}</option>)}
            </select>
          </label>
          {choices.some(m=>!selectable(m)) && <ul className="model-status">
            {choices.filter(m=>!selectable(m)).map(m=><li key={m.id}>{modelLabel(m,zh)}</li>)}
          </ul>}
          {harness==='api_stream' && <p className="platform-muted">{zh?'通过 Google AI Studio 建立实时会话。开启采样后持续发送画面，文字观测随下一次提问发送。':'Google AI Studio receives live media. Text notes accompany the next question.'}</p>}
          {selected?.metadata?.full_duplex && <p className="platform-muted">{zh?'本地运行 V4.3 step564。对话时继续观察画面，检测到说话时停止播报。':'V4.3 step564 runs locally. The observer stays active during a reply. Speak to interrupt.'}</p>}
          {selected?.supports_proactive && !selected.metadata?.full_duplex && <p className="platform-muted">{zh?'StreamHarness 在会话中持续维护记忆，调用所选模型理解画面并回答问题。':'StreamHarness maintains session memory and uses the selected model for perception and answers.'}</p>}
          {selected?.supports_proactive && <label className="platform-checkbox">
            <input type="checkbox" checked={proactive} onChange={e=>change(()=>setProactive(e.target.checked))}/>{zh?'主动提醒':'Proactive alerts'}
          </label>}
          {!session && selectable(backbone) && <label className="platform-field">{t('Session name (optional)')}
            <input type="text" value={title} maxLength={100} onChange={e=>setTitle(e.target.value)}/></label>}
          {session && selected?.metadata?.full_duplex ? <p className="platform-muted">{zh?'更换输入或退出工作台会结束本次实时会话。':'Leaving the workspace or changing inputs ends this live session.'}</p> : session ? <p className="platform-muted">{zh?'更换配置会新建会话，原会话可从记录恢复。':'Changing the setup starts a new session. Resume the previous one from Sessions.'}</p> :
            <button className="pg-primary" disabled={busy || !selectable(backbone)}
              onClick={async()=>{try{await ensureSession()}catch(e){setError(e.message)}}}>{t('Create & Open Session')}</button>}
        </section>
        <RuntimeSettings/>
      </>:<>
        <button className="pg-primary" onClick={()=>{change(()=>{});setDrawer('')}}><Plus size={16}/>{zh?'新会话':'New session'}</button>
        {!history.length && <p>{t('No v2 sessions created yet.')}</p>}
        {history.map(item=><section key={item.session_id} className="platform-card">
          <strong>{item.title}</strong><small>{item.harness_id} · {item.model_id}</small>
          <SessionTitleEditor platform sessionId={item.session_id} title={item.title} onUpdated={({title})=>{
            setHistory(rows=>rows.map(s=>s===item?{...s,title}:s))
            if (session?.session_id===item.session_id) update({...session,title})
          }}/>
          {item.active ? <div className="platform-btn-group">
            <button className="pg-secondary" onClick={()=>{restore(item);update(item)}}>{t('Open')}</button>
            <button className="pg-secondary" onClick={()=>stop(item)}>{t('Stop')}</button>
          </div>:<small>{zh?'已结束':'Stopped'}</small>}
        </section>)}
      </>}
    </Drawer>}
  </div>
}
