import { useEffect, useRef, useState } from 'react'
import { Camera, Check, Glasses, Type, Upload, Video, Square, Play } from 'lucide-react'
import { sharedCaptureManager } from './captureManager.js'
import { stories } from '../scenarios/everyday/stories.js'
import Cockpit from '../scenarios/automotive/Cockpit.jsx'
import LiveMicrophone from './LiveMicrophone.jsx'
import { ingestAudioObservation, ingestVideoChunk } from '../api/platformApi.js'

import { sampleVideo } from './sampleVideo.js'

export default function Preview({source,clip,onClip,zh,session,ensure,video,cockpit,send,sendImage,seq,fail,caps,plugin,asking}) {
  const [camera,setCamera]=useState(false)
  const [file,setFile]=useState(null)
  const [text,setText]=useState('')
  const [count,setCount]=useState(0)
  const [streaming,setStreaming]=useState(false)
  const chunk=useRef(0)
  const alive=useRef(true)
  const image=file?.type.startsWith('image/')
  const objectUrl=useRef(null)
  const InputPanel=plugin?.InputPanel
  const native=caps.metadata?.native_streaming
  useEffect(()=>{
    alive.current=true
    return ()=>{
      alive.current=false
      sharedCaptureManager.stopCamera()
      if(objectUrl.current) URL.revokeObjectURL(objectUrl.current)
    }
  },[])
  useEffect(()=>{
    if (!session) { setStreaming(false);setCount(0);chunk.current=0 }
  },[session?.session_id])
  useEffect(()=>{
    if (!streaming || asking || !session) return
    let active=true, timer
    async function next() {
      const el=video.current
      try {
        if (el && !el.paused) {
          const frame=await sampleVideo(el)
          if(frame && active) {
            await sendImage(session,frame)
            setCount(n=>n+1)
          }
        }
        if(active) timer=setTimeout(next,1000/sharedCaptureManager.getState().profile.targetFps)
      } catch(e) {fail(e.message);setStreaming(false)}
    }
    next()
    return ()=>{active=false;clearTimeout(timer)}
  },[streaming,asking,session?.session_id])
  async function cameraToggle(){
    if(camera){sharedCaptureManager.stopCamera();setCamera(false);setStreaming(false);return}
    try{
      await sharedCaptureManager.startCamera(video.current)
      if(!alive.current) return sharedCaptureManager.stopCamera()
      setCamera(true)
    } catch(e){fail(e.message)}
  }
  async function upload(e){
    const next=e.target.files[0]
    e.target.value=''
    if(!next) return
    try {
      fail('')
      if (source==='chunks') {
        const s=await ensure()
        await ingestVideoChunk(s.session_id,next,chunk.current)
        chunk.current++
        setCount(chunk.current)
      } else {
        setStreaming(false)
        if(objectUrl.current) URL.revokeObjectURL(objectUrl.current)
        objectUrl.current=URL.createObjectURL(next)
        setFile(next)
        if(next.type.startsWith('image/')) {
          await sendImage(await ensure(),next)
          setCount(n=>n+1)
        }
      }
    }catch(err){fail(err.message)}
  }
  const playable = source==='sample' || camera || (source==='file' && file && !image)
  const accept=source==='chunks'?'video/mp4':native?'video/*,image/jpeg':'video/*,image/jpeg,image/png,image/webp'
  return <section className="pg-preview">
    {InputPanel ? (session ? <InputPanel session={session} onError={fail}/> :
      <button className="pg-secondary" onClick={()=>ensure().catch(e=>fail(e.message))}>{zh?'开启输入':'Start input'}</button>)
      :source==='cockpit' ? <Cockpit ref={cockpit} {...{zh,send,asking,ensure,sendImage,session,fail}}/> :
      <div className="pg-screen">
        {source==='sample' && <video ref={video} controls muted playsInline loop preload="auto" src={'/scenarios/'+clip.id+'.mp4#t=0.3'}/>}
        {source==='camera' && <video ref={video} autoPlay playsInline muted hidden={!camera}/>}
        {source==='camera' && !camera && <button onClick={cameraToggle}><Camera/>{zh?'打开摄像头':'Start camera'}</button>}
        {source==='glasses' && <a href="#/collect"><Glasses size={44}/>{zh?'连接 Rokid 眼镜 ↗':'Connect Rokid glasses ↗'}</a>}
        {source==='text' && <div className="pg-blank"><Type/><span>{zh?'在下方记录你观察到的事件':'Add an observation below'}</span></div>}
        {source==='file' && file && (image ? <img src={objectUrl.current} alt={file.name}/> :
          <video ref={video} src={objectUrl.current} controls muted playsInline/>)}
        {(source==='chunks' || source==='file' && !file) && <label><Upload/>{source==='chunks'? (zh?'上传 MP4 片段':'Upload MP4 chunk') : (zh?'选择视频或图片':'Choose video or image')}
          <input type="file" hidden accept={accept} onChange={upload}/></label>}
      </div>}
    {source==='sample' && !InputPanel && <div className="story-switch">
      {stories.map((story,n)=><button key={story.id} disabled={asking} aria-pressed={clip.id===story.id} onClick={()=>onClip(story)}>
        <span>0{n+1}</span>{story.tag[zh?1:0]}</button>)}
    </div>}
    <div className="pg-media-actions">
      {camera && <button onClick={cameraToggle}><Camera size={15}/>{zh?'关闭相机':'Camera off'}</button>}
      {source==='file' && file && <label><Upload size={15}/>{zh?'替换':'Replace'}<input type="file" accept={accept} hidden onChange={upload}/></label>}
      {playable && !InputPanel && <button aria-pressed={streaming} onClick={async()=>{
        try{
          if(streaming){setStreaming(false);return}
          await ensure()
          await video.current?.play()
          setStreaming(true)
        }catch(e){fail(e.message)}
      }}>{streaming?<Square size={14}/>:<Play size={15}/>}{streaming?(zh?'停止采样':'Stop sampling'):(zh?'开始流式采样':'Stream frames')}</button>}
      {native && !asking && source!=='text' && (session ?
        <LiveMicrophone sessionId={session.session_id} onError={fail}/> :
        <button onClick={async()=>{try{await ensure()}catch(e){fail(e.message)}}}>{zh?'连接麦克风会话':'Connect for microphone'}</button>)}
      {source!=='text' && caps.modalities?.includes('audio') && plugin?.audioUpload!==false && <label>WAV · 16 kHz
        <input type="file" hidden accept=".wav" onChange={async e=>{
          const wav=e.target.files[0];e.target.value=''
          if(wav)try{await ingestAudioObservation((await ensure()).session_id,wav,++seq.current)}catch(err){fail(err.message)}
        }}/></label>}
      {count>0 && <small><Check size={14}/>{count} {zh?'已发送':'sent'}</small>}
    </div>
    {source==='file' && !playable && <p className="pg-hint">{zh?'选中图片后会立即发送给托管模型。视频在本地播放，仅在提问或采样时发送画面。':
      'Images are sent to the hosted model on selection. Videos play locally until you ask a question or start sampling.'}</p>}
    {playable && <p className="pg-hint">{source==='sample' ? (zh?'提问时将画面与演示说明发给托管模型。开启采样后连续发送。':'Questions send the frame and notes to the hosted model. Sampling sends frames continuously.') :
      (zh?'提问时将当前画面发给托管模型。开启采样后连续发送。':'Questions send the current frame to the hosted model. Sampling sends frames continuously.')}</p>}
    <form className="pg-observe" onSubmit={async e=>{
      e.preventDefault()
      if(text.trim() && await send(text.trim())) setText('')
    }}>
      <input placeholder={zh?'记录一条观测，例如：钥匙放到了玄关。':'Add an observation, e.g. I left the keys by the door.'}
        value={text} onChange={e=>setText(e.target.value)}/>
      <button disabled={!text.trim()||asking}><Video size={15}/>{zh?'记录':'Ingest'}</button>
    </form>
  </section>
}
