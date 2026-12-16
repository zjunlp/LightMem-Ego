import { useEffect, useRef, useState } from 'react'
import { ArrowUpRight, CarFront, Play, Pause, Maximize2 } from 'lucide-react'
import { useLanguage } from '../../i18n.jsx'
import { stories } from '../../scenarios/everyday/stories.js'
import { fetchPlatformCapabilities } from '../../api/platformApi.js'
import { pluginFor } from '../../harness_plugins/registry.js'

function StoryVideo({ story, zh }) {
  const ref = useRef(null)
  const [playing, setPlaying] = useState(false)
  useEffect(() => {
    const el = ref.current
    if (!window.IntersectionObserver) return
    const observer = new IntersectionObserver(([entry]) => {
      if (entry.intersectionRatio < .45 || document.hidden) el.pause()
      else if (!matchMedia('(prefers-reduced-motion: reduce)').matches) el.play().catch(() => {})
    }, { threshold: [.45] })
    observer.observe(el)
    return () => observer.disconnect()
  }, [])
  return <div className="story-film">
    <video ref={ref} muted playsInline loop preload="metadata" src={'/scenarios/'+story.id+'.mp4#t=0.1'}
      aria-label={story.title[zh?1:0]} onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)}/>
    <div>
      <button aria-label={playing ? (zh?'暂停':'Pause') : (zh?'播放':'Play')} onClick={() => playing ? ref.current.pause() : ref.current.play()}>
        {playing ? <Pause size={16}/> : <Play size={16}/>}
      </button>
      <button aria-label={zh?'全屏':'Fullscreen'} onClick={() => {
        const el = ref.current
        if (el.requestFullscreen) el.requestFullscreen()
        else el.webkitEnterFullscreen?.()
      }}><Maximize2 size={16}/></button>
    </div>
  </div>
}

export default function ScenariosPage() {
  const zh = useLanguage().language === 'zh'
  const i = zh ? 1 : 0
  const [presets, setPresets] = useState([])
  useEffect(() => {
    fetchPlatformCapabilities().then(caps => setPresets((caps.harnesses || []).flatMap(h =>
      pluginFor(h.id)?.scenarios?.filter(p => caps.profiles?.some(x => x.id === p.profile && x.harness === h.id)) || []))).catch(() => {})
  }, [])
  return <div className="interior stories">
    <header className="intro-title">
      <p className="kicker">{zh?'系统实录':'Recorded demonstrations'}</p>
      <h1>{zh ? '记忆里的四个瞬间' : 'Four moments in memory'}</h1>
      <p>{zh?'从车窗外的夜色，到实验台上的细节。看一段记录如何变成可以追问的记忆。':
        'From a night ride to a lab notebook, see how an agent recalls what happened and shows its evidence.'}</p>
    </header>
    <nav className="story-index">{stories.map((s,n)=><button key={s.id} onClick={()=>document.getElementById('story-'+s.id).scrollIntoView({behavior:'smooth'})}>
      <small>0{n+1}</small>{s.tag[i]}</button>)}
      <a href="#/playground?source=cockpit"><CarFront size={16}/>{zh?'座舱模拟':'Cockpit simulator'}</a>
    </nav>
    {stories.map((s,n)=><section id={'story-'+s.id} className="story" key={s.id}>
      <StoryVideo story={s} zh={zh}/>
      <div className="story-copy">
        <p className="kicker">0{n+1}　/　{s.tag[i]}</p>
        <h2>{s.title[i]}</h2><p>{s.body[i]}</p>
        <a href={'#/playground?story='+s.id}>{zh?'向这段记录提问':'Ask about this clip'} <ArrowUpRight size={16}/></a>
        {[1,2].includes(n) && <a href="#/memory">{zh?'打开记忆工作室':'Memory Studio'} <ArrowUpRight size={16}/></a>}
      </div>
    </section>)}
    <div className="sim-banner"><CarFront size={38}/><div><h2>{zh?'智能座舱模拟':'Inside the cockpit'}</h2>
      <p>{zh?'模拟通勤、听歌和休息三种情境，观察偏好如何影响建议。':'Try three simulated trips and see how preferences shape suggestions.'}</p></div>
      <a href="#/playground?source=cockpit">{zh?'试一试':'Try it'} <ArrowUpRight size={17}/></a>
    </div>
    {presets.map(p=><a className="sim-banner" key={p.profile} href={'#/playground?profile='+encodeURIComponent(p.profile)}>
      <h2>{p.title[zh?'zh':'en']}</h2><p>{p.body[zh?'zh':'en']}</p><ArrowUpRight/></a>)}
  </div>
}
