// Answer narration is separate from question submission and memory retrieval.
export const AUTO_READ_STORAGE_KEY='lightmem-history.auto-read.v1';

// Only completions of submissions observed on this page may auto-play.
// Restored tasks and history entries remain available for manual reading.
export class FreshAnswerTracker{
  constructor(onRead){this.onRead=onRead;this.submitted=new WeakSet();this.seen=new WeakSet();}
  observe(sid,turns,{selectedSession,visible=true,enabled=true}={}){
    for(const turn of turns){
      if(turn.status==='submitting')this.submitted.add(turn);
      if(turn.status!=='done'||!this.submitted.has(turn)||this.seen.has(turn))continue;
      this.seen.add(turn);
      if(sid!==selectedSession||!visible||!enabled||!String(turn.result?.answer||turn.result?.answer_text||'').trim())continue;
      try{Promise.resolve(this.onRead(sid,turn)).catch(()=>{});}catch{/* Narration must not change a completed question's state. */}
    }
  }
}

export function speechText(value){
  return String(value||'').replace(/```[^\n]*\n/g,'').replace(/```/g,'')
    .replace(/\*\*|__|`/g,'').replace(/^#{1,6}\s+/gm,'').replace(/^\s*[-*]\s+/gm,'').trim();
}

export function splitSpeech(value,limit=1500){
  const points=Array.from(speechText(value)),parts=[];
  for(let start=0;start<points.length;){
    let end=Math.min(start+limit,points.length);
    if(end<points.length){
      for(let i=end-1;i>=start+Math.floor(limit/2);i--){
        if(/[。！？；\n!?]/.test(points[i])||(points[i]==='.'&&/\s/.test(points[i+1]||''))){end=i+1;break;}
      }
    }
    const part=points.slice(start,end).join('').trim();if(part)parts.push(part);start=end;
  }
  return parts;
}

export function safeAudioURL(value,origin=globalThis.location?.origin){
  if(typeof value!=='string'||!value||!origin)return null;
  const path=value.startsWith('/session/')?'/api'+value:value;
  try{const url=new URL(path,origin);return url.origin===origin&&['http:','https:'].includes(url.protocol)?url.href:null;}catch{return null;}
}

export class AnswerVoiceController{
  constructor({audio,fetch=globalThis.fetch.bind(globalThis),storage=globalThis.localStorage,
    origin=globalThis.location?.origin,onChange=()=>{},timeout=60000}={}){
    this.audio=audio;this.fetch=fetch;this.storage=storage;this.origin=origin;this.onChange=onChange;this.timeout=timeout;
    this.current=null;this.status='idle';this.error='';this.generation=0;this.request=null;this.cache=new Map();this.autoEnabled=true;
    try{this.autoEnabled=storage?.getItem(AUTO_READ_STORAGE_KEY)!=='false';}catch{}
    this.onEnded=()=>{
      const item=this.current;if(!this.matchesAudio()||!this.audio.ended||!['playing','paused'].includes(this.status))return;
      if(item.index+1>=item.parts.length){this.setStatus('finished');return;}
      item.index++;item.activeURL=null;void this.playPart(this.generation);
    };
    this.onPlay=()=>{
      if(!this.matchesAudio()||this.audio.paused)return;
      // The native replay control must restart the complete long answer,
      // rather than replaying only its final synthesized part.
      if(this.status==='finished'&&this.current.parts.length>1){
        this.current.index=0;this.current.activeURL=null;this.audio.pause();void this.playPart(this.generation);return;
      }
      this.setStatus('playing');
    };
    this.onPause=()=>{if(this.matchesAudio()&&this.audio.paused&&this.status==='playing'&&!this.audio.ended)this.setStatus('paused');};
    this.onError=()=>{if(this.matchesAudio()&&this.audio.error)this.setStatus('error','语音播放暂未成功，请重试。');};
    audio.addEventListener('ended',this.onEnded);audio.addEventListener('play',this.onPlay);
    audio.addEventListener('pause',this.onPause);audio.addEventListener('error',this.onError);
  }
  snapshot(){return {status:this.status,current:this.current,error:this.error,autoEnabled:this.autoEnabled};}
  notify(){this.onChange(this.snapshot());}
  setStatus(status,error=''){this.status=status;this.error=error;this.notify();}
  matchesAudio(){return Boolean(this.current?.activeURL&&this.audio.getAttribute('src')===this.current.activeURL);}
  setAutoEnabled(value){
    this.autoEnabled=Boolean(value);try{this.storage?.setItem(AUTO_READ_STORAGE_KEY,String(this.autoEnabled));}catch{}
    if(!this.autoEnabled&&this.current?.automatic)this.stop();else this.notify();
  }
  stop(){
    ++this.generation;this.request?.abort();this.request=null;this.current=null;
    this.audio.pause();this.audio.removeAttribute('src');this.audio.load();this.setStatus('idle');
  }
  async speak({key,text,audioURL=null,audioComplete=true,automatic=false}){
    if(automatic&&!this.autoEnabled)return false;
    const parts=splitSpeech(text);if(!parts.length)return false;
    // Long answers use complete bounded parts rather than trusting a legacy
    // audio file whose server may have truncated the original text.
    const existing=audioComplete&&parts.length===1?safeAudioURL(audioURL,this.origin):null;
    this.stop();const generation=this.generation;
    this.current={key,text,automatic,parts:existing?[speechText(text)]:parts,index:0,urls:existing?[existing]:[],activeURL:null};
    return this.playPart(generation);
  }
  async prepare(text,signal){
    if(this.cache.has(text))return this.cache.get(text);
    const controller=new AbortController(),abort=()=>controller.abort();
    if(signal.aborted)controller.abort();else signal.addEventListener('abort',abort,{once:true});
    const timer=setTimeout(abort,this.timeout);
    try{
      const response=await this.fetch('/api/cabin-lab/tts',{method:'POST',credentials:'same-origin',
        headers:{'Content-Type':'application/json'},body:JSON.stringify({text}),signal:controller.signal});
      const data=await response.json();
      if(!response.ok||data.audio_status!=='ok')throw new Error('语音生成暂未完成，请重试。');
      const url=safeAudioURL(data.audio_url||data.answer_audio_url,this.origin);
      if(!url)throw new Error('语音地址暂时不可用，请重试。');
      this.cache.set(text,url);if(this.cache.size>64)this.cache.delete(this.cache.keys().next().value);
      return url;
    }finally{clearTimeout(timer);signal.removeEventListener('abort',abort);}
  }
  async playPart(generation){
    const item=this.current;if(!item||generation!==this.generation)return false;
    const controller=new AbortController();this.request=controller;this.setStatus('preparing');
    try{
      const url=item.urls[item.index]||await this.prepare(item.parts[item.index],controller.signal);
      if(generation!==this.generation||item!==this.current||controller.signal.aborted)return false;
      item.urls[item.index]=url;item.activeURL=url;
      this.audio.src=url;this.audio.load();
      try{await this.audio.play();}
      catch(error){
        if(generation!==this.generation||item!==this.current)return false;
        if(error.name==='NotAllowedError'){this.setStatus('blocked');return false;}
        if(error.name==='AbortError'&&!this.audio.error){this.setStatus('paused');return false;}
        throw error;
      }
      if(generation!==this.generation||item!==this.current)return false;
      this.setStatus(this.audio.paused?'paused':'playing');return true;
    }catch(error){
      if(generation===this.generation&&item===this.current)this.setStatus('error','语音暂时不可用，请点击“重试朗读”。');
      return false;
    }finally{if(this.request===controller)this.request=null;}
  }
  async resume(){
    const item=this.current;if(!item)return false;
    if(this.status==='error')return this.retry();
    try{await this.audio.play();if(item===this.current)this.setStatus('playing');return true;}
    catch{if(item===this.current)this.setStatus('blocked');return false;}
  }
  async retry(){
    if(!this.current)return false;
    this.audio.pause();this.audio.removeAttribute('src');this.audio.load();this.current.activeURL=null;
    return this.playPart(this.generation);
  }
  destroy(){
    this.stop();this.audio.removeEventListener('ended',this.onEnded);this.audio.removeEventListener('play',this.onPlay);
    this.audio.removeEventListener('pause',this.onPause);this.audio.removeEventListener('error',this.onError);
  }
}
