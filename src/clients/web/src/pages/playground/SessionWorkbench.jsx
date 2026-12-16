import { useEffect, useRef, useState } from 'react'
import { Check, Zap } from 'lucide-react'
import {
  cancelSessionTask, createSessionTask, ingestFrameObservation,
  ingestTextObservation, queryPlatformSession,
  triggerProactiveTick
} from '../../api/platformApi.js'
import {sampleVideo} from '../../capture/sampleVideo.js'
import { usePanelData } from './usePanelData.js'
import Preview from '../../capture/Preview.jsx'
import ChatPanel from '../../features/interaction/ChatPanel.jsx'
import SessionMemories from '../../features/memory/SessionMemories.jsx'
import EventTimeline from '../../features/proactive/EventTimeline.jsx'
import TaskMonitor from '../../features/tasks/TaskMonitor.jsx'
import { pluginFor } from '../../harness_plugins/registry.js'
import { subscribeSessionEvents } from '../../transport/eventStreamClient.js'
import { useLanguage } from '../../i18n.jsx'

export default function SessionWorkbench({initialSession:session,descriptor,source='camera',clip,onClip,ensureSession}) {
  const zh = useLanguage().language==='zh'
  const caps=session?.capabilities || descriptor || {}
  const plugin=pluginFor(session?.harness_id || caps.id)
  const [tab,setTab]=useState('chat')
  const [error,setError]=useState('')
  const [pending,setPending]=useState('')
  const [partial,setPartial]=useState('')
  const [history,setHistory]=useState([])
  const [events,setEvents]=useState([])
  const [connection,setConnection]=useState('idle')
  const seq=useRef(Date.now())
  const video=useRef(null)
  const cockpit=useRef(null)
  const seeded=useRef('')
  const current=useRef(session?.session_id)
  const generation=useRef(0)
  const ensure=async()=>session || ensureSession()
  const { tasks, memories, metrics, refresh, invalidate } = usePanelData(session?.session_id, tab, caps, setError)
  useEffect(()=>{
    const sid=session?.session_id
    if(current.current && current.current!==sid) {
      generation.current++
      setPartial('');setError('');setHistory([]);setTab('chat');setEvents([]);setPending('')
    }
    current.current=sid
    if(!sid) return
    return subscribeSessionEvents(sid,{
      onStatus:setConnection,
      onEvent:evt=>{
        if(evt.event_type==='agent.response.delta'){setPartial(p=>evt.payload.reset ? evt.payload.text : p+evt.payload.text);return}
        if(evt.payload?.status==='disconnected')setError(zh?'连接已中断，请新建会话。':'Disconnected. Start a new session.')
        setEvents(prev=>prev.some(e=>e.event_id===evt.event_id)?prev:[...prev.slice(-199),evt])
        invalidate(sid, evt.event_type)
      }
    })
  },[session?.session_id, invalidate])
  async function addText(s,text){
    return ingestTextObservation(s.session_id,{text,sequence_id:++seq.current,stream_id:'text/user',source_id:'browser'})
  }
  async function send(text){
    setError('')
    try{
      const s=await ensure()
      await addText(s,text)
      invalidate(s.session_id, 'memory.updated')
      return true
    }catch(e){setError(e.message);return false}
  }
  async function sendImage(s,file,meta={}){
    await ingestFrameObservation(s.session_id,file,{filename:file.name || 'frame.jpg',sequenceId:++seq.current,
      sourceId:'browser',streamId:'camera/ego',...meta})
  }
  async function ask(question){
    if(pending)return false
    const request=generation.current
    setPending(question);setPartial('');setError('')
    try{
      const s=await ensure()
      if(clip && source==='sample' && seeded.current!==s.session_id) {
        await addText(s,clip.note[zh?1:0])
        seeded.current=s.session_id
      }
      if(cockpit.current) {
        const note=await cockpit.current.snapshot(s)
        await addText(s,note)
      }
      const frame=await sampleVideo(video.current)
      if(frame) await sendImage(s,frame)
      const reply=await queryPlatformSession(s.session_id,{question,include_evidence:true})
      if(request!==generation.current)return false
      setHistory(prev=>[...prev,{...reply,question}])
      invalidate(s.session_id, 'memory.updated')
      return true
    }catch(e){if(request===generation.current)setError(e.message);return false}
    finally{if(request===generation.current){setPending('');setPartial('')}}
  }
  const panels=(plugin?.panels||[]).filter(p=>!p.capability||caps.metadata?.features?.includes(p.capability))
  const tabs=[['chat',zh?'交互':'Interaction'],...(caps.supports_memory_read?[['memory',zh?'记忆':'Memory']]:[]),
    ...(caps.supports_tasks?[['tasks',zh?'任务':'Tasks']]:[]),['events',zh?'事件':'Events'],
    ...panels.map(p=>[p.id,p.title?.[zh?'zh':'en']||p.id])]
  const features=[
    [caps.modalities?.includes('image')&&source!=='text',zh?'视觉理解':'Visual understanding'],
    [caps.supports_memory_read,zh?'记忆问答':'Memory QA'],
    [caps.supports_memory_graph,zh?'事件检索':'Event retrieval'],
    [caps.supports_memory_edit,zh?'记忆编辑':'Memory editing'],
    [caps.supports_proactive,zh?'主动响应':'Proactive alerts'],
    [caps.metadata?.native_streaming,zh?'流式音频':'Live audio']
  ]
  return <div className="pg-workspace">
    <div className="pg-left">
      <Preview {...{source,clip,onClip,zh,session,ensure,video,cockpit,send,sendImage,seq,caps,plugin}} fail={setError} asking={!!pending}/>
      <div className="pg-features">{features.filter(([show])=>show).map(([,v])=><span key={v}><Check size={14}/>{v}</span>)}</div>
    </div>
    <section className="pg-right">
      <div className="pg-tabs">{tabs.map(([id,label])=><button key={id} aria-pressed={id===tab} onClick={()=>setTab(id)}>{label}</button>)}</div>
      {error&&<p className="pg-error" role="alert">{error}</p>}
      <div hidden={tab!=='chat'} className="pg-chat-slot">
        <ChatPanel zh={zh} name={caps.name} session={session} history={history} pending={pending} partial={partial}
          prompt={source==='cockpit'
            ? (zh?'现在车速是多少？有什么适合我的建议？':'How fast are we going, and what would you suggest?')
            : source==='sample'?clip?.prompt[zh?1:0]:undefined} onAsk={ask}/>
      </div>
      {tab==='memory' && (session ? <SessionMemories session={session} memories={memories} refreshSessionData={refresh}/> :
        <div className="pg-empty">{zh?'记录一条观测或发起提问后，记忆将在这里出现。':'Ingest an observation or ask a question to start a memory.'}</div>)}
      {tab==='events' && <>
        {metrics && <small>{zh?'观测':'Observations'} {metrics.observations_received} · {zh?'提问':'Queries'} {metrics.queries_answered}</small>}
        <EventTimeline events={events} connectionState={connection}/>
      </>}
      {tab==='tasks' && <>
        <TaskMonitor tasks={tasks} onCreateTask={async payload=>{
          const s=await ensure()
          await createSessionTask(s.session_id,payload);await refresh(s.session_id)
        }} onCancelTask={async id=>{
          try{await cancelSessionTask(session.session_id,id);await refresh(session.session_id)}catch(e){setError(e.message)}
        }}/>
        {session&&caps.supports_proactive&&<button className="pg-secondary" onClick={async()=>{
          try{await triggerProactiveTick(session.session_id);await refresh(session.session_id)}catch(e){setError(e.message)}
        }}><Zap size={14}/>{zh?'评估主动响应':'Evaluate Proactive'}</button>}
      </>}
      {session&&panels.map(({id,Component})=>tab===id&&<Component key={id} session={session} events={events} memories={memories} onError={setError}/>)}
    </section>
  </div>
}
