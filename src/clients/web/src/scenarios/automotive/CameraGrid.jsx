import { useEffect, useImperativeHandle, useRef, useState } from 'react'
import { Gauge, Pause, Play, RotateCcw, Video, X } from 'lucide-react'
import { sampleVideo } from '../../capture/sampleVideo.js'

const feeds = [
  {id:'dms', name:['DMS · Driver','DMS · 驾驶员'], label:'DMS / Driver'},
  {id:'oms', name:['OMS · Cabin','OMS · 舱内'], label:'OMS / Cabin'},
  {id:'front', name:['Front camera','前视摄像头'], label:'Front / Road'}
]
const timestamp = t => Math.floor(t/60)+':'+String(Math.floor(t%60)).padStart(2,'0')

function Camera({feed, zh, file, assign, disabled, onChange, onTime, onReady, stop, fail}) {
  const ref=useRef(null)
  const name=feed.name[zh?1:0]
  useEffect(()=>{
    if(!file)return
    const url=URL.createObjectURL(file)
    const el=ref.current
    assign(el)
    el.src=url
    return ()=>{
      el.pause()
      assign(null)
      URL.revokeObjectURL(url)
    }
  },[file])
  if (!file) return <label className="feed-add">
    <Video size={20}/><b>{name}</b><span>{zh?'添加视频':'Add video'}</span>
    <input type="file" hidden accept="video/*" aria-label={name} disabled={disabled}
      onChange={e=>{if(e.target.files[0]) onChange(e.target.files[0])}}/>
  </label>
  return <div className="feed-loaded">
    <video ref={ref} playsInline muted preload="auto" onLoadedMetadata={onReady} onSeeked={onReady} onTimeUpdate={onTime}
      onEnded={stop} onError={()=>{onChange(null);fail(zh?'无法播放该视频，请尝试 H.264 MP4。':'Video could not play. Try an H.264 MP4.')}}/>
    <b>{name}</b>
    <button disabled={disabled} aria-label={(zh?'移除 ':'Remove ')+name} onClick={()=>onChange(null)}><X size={15}/></button>
  </div>
}

export default function CameraGrid({ref,zh,trip,asking,sendImage,fail}) {
  const [files,setFiles]=useState({})
  const [playing,setPlaying]=useState(false)
  const [time,setTime]=useState(0)
  const [duration,setDuration]=useState(0)
  const elements=useRef({})
  const active=feeds.filter(f=>files[f.id])
  const videos=()=>active.map(f=>elements.current[f.id]).filter(Boolean)
  function pause(){
    videos().forEach(v=>v.pause())
    setPlaying(false)
  }
  function seek(next){
    videos().forEach(v=>{v.currentTime=next})
    setTime(next)
  }
  useEffect(()=>{ready()},[files])
  function ready(){
    const list=videos()
    const valid=list.length===active.length && list.every(v=>v.readyState>=1 && Number.isFinite(v.duration))
    setDuration(valid ? Math.min(...list.map(v=>v.duration)) : 0)
  }
  function sync(){
    const [master,...rest]=videos()
    if(!master || !duration)return
    const position=master.currentTime
    if (position>=duration) {pause();setTime(duration);return}
    setTime(position)
    for(const v of rest)if(!v.seeking && Math.abs(v.currentTime-position)>.12) v.currentTime=position
  }
  async function toggle(){
    if(playing)return pause()
    if(time>=duration-.03)seek(0)
    try {
      await Promise.all(videos().map(v=>v.play()))
      setPlaying(true)
    }catch(err){pause();fail(err.message)}
  }
  useImperativeHandle(ref,()=>({
    async snapshot(session){
      if(!active.length)return ''
      pause()
      const at=videos()[0]?.currentTime
      if(!duration || !Number.isFinite(at) || videos().some(v=>v.seeking || v.readyState<2)) {
        throw new Error(zh?'画面加载中，请稍后重试。':'Please wait for the videos to load.')
      }
      const frames=await Promise.all(active.map(f=>sampleVideo(elements.current[f.id],f.label)))
      const sourceTimestampNs=Date.now()*1e6
      for(const [index,feed] of active.entries()){
        if(!frames[index])throw new Error(zh?'截取画面失败。':'Could not capture a frame.')
        await sendImage(session,frames[index],{sourceId:'cockpit',streamId:'camera/'+feed.id,sourceTimestampNs})
      }
      return [zh?'画面顺序':'Camera order',timestamp(at),...active.map(f=>f.name[zh?1:0])].join(' · ')
    }
  }))
  return <section className={'multi-camera views-'+active.length}>
    <div className="feed-grid">
      {feeds.map(feed=><Camera key={feed.id} {...{feed,zh,fail}} file={files[feed.id]} disabled={asking}
        assign={el=>{elements.current[feed.id]=el}} onTime={active[0]===feed?sync:undefined} stop={pause}
        onReady={ready} onChange={file=>{
          pause();seek(0);fail('')
          setFiles(prev=>({...prev,[feed.id]:file}))
        }}/>)}
      <div className="feed-signals">
        <span><Gauge size={16}/>{zh?'模拟车辆信号':'Simulated signals'}</span>
        <b>{trip.speed} <small>km/h</small></b>
        <span>{trip.at} · {trip.state[zh?1:0]}</span>
      </div>
    </div>
    {active.length>0 && <div className="feed-transport">
      <button disabled={!duration || asking} onClick={toggle} aria-label={zh?'播放或暂停':'Play or pause'}>{playing?<Pause size={17}/>:<Play size={17}/>}</button>
      <button disabled={!duration || asking} onClick={()=>{pause();seek(0)}} aria-label={zh?'回到开头':'Rewind'}><RotateCcw size={15}/></button>
      <input aria-label={zh?'同步进度':'Synchronized position'} type="range" min={0} max={duration} step={0.01} value={time}
        disabled={!duration || asking} onChange={e=>seek(Number(e.target.value))}/>
      <small>{timestamp(time)} / {timestamp(duration)}</small>
    </div>}
    <p className="pg-hint">{zh?'可选 1–3 路本地视频，按最短片段同步。提问时暂停并发送各视角当前帧和模拟信号给托管模型。':
      'Add 1–3 local videos. Playback ends with the shortest clip. Asking pauses playback and sends one frame per view with simulated signals to the hosted model.'}</p>
  </section>
}
