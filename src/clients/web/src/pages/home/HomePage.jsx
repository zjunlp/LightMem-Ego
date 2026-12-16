import { ArrowRight, ArrowUpRight, CirclePlay, FileText, Github } from 'lucide-react'
import { modules, repository } from '../../components/SiteHeader.jsx'
import { useLanguage } from '../../i18n.jsx'
import MemoryFlow from './MemoryFlow.jsx'
import ModuleArt from './ModuleArt.jsx'
import HowItWorks from './HowItWorks.jsx'
import './home.css'

const summaries = {
  playground: ['Try live video, ask questions and compare agent harnesses.', '接入实时视频，向智能体提问，对比不同 Harness 的表现。'],
  memory: ['Trace answers back to events, explore the graph and edit memories.', '从回答回溯事件证据，浏览记忆图谱，编辑和导出记忆。'],
  scenarios: ['Start with a daily routine, a recorded video or a live task.', '从日常回忆、视频回放或实时任务开始体验。'],
  devices: ['Connect smart glasses or stream from your browser.', '接入智能眼镜，或从手机和电脑的浏览器开始采集。']
}

export default function HomePage() {
  const zh = useLanguage().language === 'zh'
  return <div className="landing">
    <div className="intro">
      <div className="home-width hero">
        <MemoryFlow/>
        <div className="hero-copy">
          <div className="kicker"><i/> ZJUNLP <b>/</b> {zh ? '多模态智能体研究' : 'Multimodal Agents'}</div>
          <h1>LightMem-Ego</h1>
          <h2>{zh ? '让智能体记住你眼中的世界。' : 'Memory for the world you see.'}</h2>
          <p>{zh ? '将第一视角的视频和声音转化为可检索的长期记忆。回看过去的细节，追溯回答的依据，让智能体在合适的时刻主动提醒你。' : 'Turn first-person video and audio into searchable memories. Recall past moments, see the evidence behind each answer and get timely reminders as events unfold.'}</p>
          <div className="hero-actions">
            <a href="#/playground">{zh ? '进入实验台' : 'Open Playground'} <ArrowRight size={17}/></a>
            <a href="https://www.bilibili.com/video/BV1oANw62EA3/" target="_blank" rel="noreferrer"><CirclePlay size={18}/> {zh ? '观看演示' : 'Watch demo'}</a>
          </div>
        </div>
      </div>
    </div>
    <div className="home-width">
      <section className="modules">
        <h2>{zh ? '探索平台' : 'Explore the platform'}</h2>
        <div className="module-grid">{modules.map(([id, en, cn]) =>
          <a href={'#/'+id} key={id} className={'module '+id}>
            <ArrowUpRight size={19}/><ModuleArt id={id}/>
            <h3>{zh ? cn : en}</h3><p>{summaries[id][zh ? 1 : 0]}</p>
          </a>)}</div>
      </section>
      <HowItWorks zh={zh}/>
      <section className="papers">
        <h2>{zh ? '研究成果' : 'Research'}</h2>
        {[
          ['2607.11487', 'LightMem-Ego', zh ? '第一视角多模态记忆系统' : 'A memory system for first-person multimodal experiences'],
          ['2609.00551', 'EM²Mem', zh ? '从多模态事件中构建分层记忆' : 'Building hierarchical memories from multimodal events']
        ].map(([id, name, detail]) => <a key={id} href={'https://arxiv.org/abs/'+id} target="_blank" rel="noreferrer">
          <FileText size={20}/><strong>{name}</strong><span>{detail}</span><small>arXiv <ArrowUpRight size={16}/></small>
        </a>)}
      </section>
      <footer><span>LightMem-Ego · ZJUNLP</span><a href={repository}><Github size={16}/> GitHub</a></footer>
    </div>
  </div>
}
