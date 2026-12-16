import { ChevronLeft, ChevronRight, Pause, Play } from 'lucide-react'
import { useEffect, useState } from 'react'
import { useLanguage } from '../../i18n.jsx'
import { formatEventRange } from '../../utils/memoryGraphUtils.js'
import GraphCanvas from './GraphCanvas.jsx'

export default function EpisodicGraph({view, onSelect, linkedIds, selection, ...props}) {
  const {language,t}=useLanguage()
  const zh=language==='zh'
  const events=view.visibleEvents
  const {event,elements}=view.episodic
  const index=events.indexOf(event)
  const [playing,setPlaying]=useState(false)
  const go=i=>{
    setPlaying(false)
    onSelect('event',events[i].id)
  }
  const title=event?.title || event?.label || t('Untitled event')
  const label=playing ? (zh?'暂停浏览':'Pause timeline') : (zh?'连续浏览':'Play timeline')
  useEffect(()=>{
    if(!playing) return
    if(!event || !events[index+1] || selection?.kind!=='event') {
      setPlaying(false)
      return
    }
    const timer=setTimeout(()=>onSelect('event',events[index+1].id),3500)
    return ()=>clearTimeout(timer)
  },[playing,event,events,index,selection,onSelect])
  useEffect(()=>{
    const pause=()=>{if(document.hidden) setPlaying(false)}
    document.addEventListener('visibilitychange',pause)
    return ()=>document.removeEventListener('visibilitychange',pause)
  },[])
  return <>
    <div className="graph-picker event-picker">
      {event && <>
        <button type="button" aria-label={zh?'上一事件':'Previous event'} disabled={!index} onClick={()=>go(index-1)}><ChevronLeft/></button>
        <button className="event-caption" type="button" onClick={()=>go(index)} title={title}>
          <small>{formatEventRange(event)} · {index+1} / {events.length}</small>
          <strong>{title}</strong>
        </button>
        <button type="button" aria-label={zh?'下一事件':'Next event'} disabled={index===events.length-1} onClick={()=>go(index+1)}><ChevronRight/></button>
        <button type="button" aria-label={label} title={label} disabled={events.length<2} onClick={()=>{
          if(!playing) onSelect('event',events[index===events.length-1?0:index].id)
          setPlaying(!playing)
        }}>{playing?<Pause/>:<Play/>}</button>
        <div className="event-track">
          <input type="range" min="0" max={events.length-1} value={index} disabled={events.length===1}
            style={{'--progress':(100*index/Math.max(1,events.length-1))+'%'}}
            aria-label={zh?'事件时间轴':'Event timeline'} aria-valuetext={title} onChange={e=>go(Number(e.target.value))}/>
          {selection?.kind==='fact' && events.map((e,i)=>linkedIds.includes(e.id) &&
            <i key={e.id} style={{left:(100*i/Math.max(1,events.length-1))+'%'}}/>)}
        </div>
      </>}
    </div>
    <GraphCanvas mode="episodic" elements={elements} onSelect={onSelect} selection={selection} linkedIds={linkedIds} {...props}/>
  </>
}
