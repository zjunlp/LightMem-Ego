import { useEffect, useRef, useState } from 'react'
import { ArrowUp, Sparkles, CornerDownLeft } from 'lucide-react'
import EvidenceFrame from '../../components/EvidenceFrame.jsx'

export default function ChatPanel({ zh, name, session, prompt, history, pending, partial, onAsk }) {
  const [draft,setDraft]=useState('')
  const scroll=useRef(null)
  useEffect(()=>{
    const el=scroll.current
    if(el)el.scrollTop=el.scrollHeight
  },[pending,history,partial])
  async function submit(e){
    e.preventDefault()
    if(draft.trim()&&!pending && await onAsk(draft.trim())) setDraft('')
  }
  return <div className="pg-chat">
    <div ref={scroll} className="pg-messages" aria-live="polite">
      {!history.length&&!pending&&<div className="pg-invite">
        <span className="pg-aura"><Sparkles size={26}/></span>
        <h2>{zh?'想回忆什么？':'What would you like to recall?'}</h2>
        <p>{zh?'直接提问，或先添加一条观测。':'Ask a question or add an observation first.'}</p>
        {prompt && <button onClick={()=>onAsk(prompt)}>{prompt}<CornerDownLeft size={14}/></button>}
      </div>}
      {history.map((item,n)=><article key={n} className="pg-exchange">
        <p>{item.question}</p><small><Sparkles size={14}/>{name} · {item.latency_ms} ms</small>
        <div>{item.answer}</div>
        {!!(item.evidence?.length||item.metadata?.evidence_frames?.length) && <details>
          <summary>{zh?'查看证据':'Show evidence'}</summary>
          {item.metadata?.evidence_frames?.map((frame,index)=><EvidenceFrame key={index}
            sessionId={session?.session_id} path={frame.path} timestamp={frame.timestamp}/>)}
          {item.evidence?.map((record,index)=>{
            const text=record.summary||record.content||record.text||record.caption
            return typeof text==='string' && <p key={index}>{text}</p>
          })}
        </details>}
      </article>)}
      {pending && <div className="pg-exchange"><p>{pending}</p><small><Sparkles size={14}/>{name}</small>{partial || (zh?'正在思考…':'Thinking…')}</div>}
    </div>
    <form onSubmit={submit} className="pg-composer">
      <textarea rows={2} value={draft} disabled={!!pending} onChange={e=>setDraft(e.target.value)}
        placeholder={zh?'向智能体提问…':'Ask about recent scenes, objects, or tasks…'}
        onKeyDown={e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.nativeEvent.isComposing){e.preventDefault();submit(e)}}}/>
      <div><small>{zh?'回车发送 · Shift + 回车换行':'Enter to send · Shift + Enter for a new line'}</small>
        <button aria-label={zh?'提问':'Ask'} disabled={!!pending||!draft.trim()}><ArrowUp size={20}/></button></div>
    </form>
  </div>
}
