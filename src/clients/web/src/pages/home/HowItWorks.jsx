import { useState } from 'react'
import { AudioLines, Glasses, MapPin, MessageCircle, Network, ArrowUpRight } from 'lucide-react'

const steps = [
  {
    title:['Capture the moment','记录当下'],
    body:['A pair of smart glasses records a passenger naming a station before the ride. The agent can pair those words with what the passenger saw.',
      '上车前，乘客和同伴提到了目的地。眼镜记录下当时的对话和第一视角画面，智能体可以把声音与场景对应起来。'],
    label:['Conversation before boarding','上车前的对话'],
    detail:['Destination mentioned · Hanghai Inter-city Metro Station','提到的目的地 · 杭海城际地铁站'], icon: AudioLines
  },
  {
    title:['Connect related events','串联相关事件'],
    body:['EM²Mem groups nearby observations into events. A conversation, a place and a later ride can be retrieved together, with links back to the original evidence.',
      'EM²Mem 将相邻的观测组织成事件。一次对话、一个地名和随后的一段车程被关联起来，检索时还能追溯原始证据。'],
    label:['A journey takes shape','一次出行的记忆'],
    detail:['Conversation   →   Station   →   Night ride','对话　→　地铁站　→　夜间乘车'], icon: Network
  },
  {
    title:['Ask about the past','带着证据回答'],
    body:['Later, the view outside is dark. When the passenger asks where they are going, the agent can find the earlier conversation and show when it happened.',
      '夜色中，单凭窗外的画面很难判断目的地。乘客此时提问，智能体可以找回上车前的对话，给出答案和时间依据。'],
    label:['Where am I going?','我现在要去哪里？'],
    detail:['Hanghai Inter-city Metro Station','杭海城际地铁站'], icon: MessageCircle
  }
]

export default function HowItWorks({zh}) {
  const [index,setIndex]=useState(0)
  const i=zh?1:0
  const {label,detail,icon:Icon}=steps[index]
  return <section className="memory-story">
    <div className="story-introduction">
      <div className="kicker"><i/>{zh?'项目介绍':'About the project'}</div>
      <h2>{zh?'从第一视角，到可以追问的记忆':'How does an agent remember a journey?'}</h2>
      <p>{zh?'LightMem-Ego 是一个研究第一视角智能体的开源平台。你可以用眼镜、摄像头或已有视频记录生活，在同一个工作台上对比 EM²Mem 的事件记忆与 StreamHarness 的持续理解和主动提醒。':
        'LightMem-Ego is an open-source platform for studying agents that see and hear from your perspective. Use glasses, a camera or a recording to compare how EM²Mem recalls events and how StreamHarness follows a live scene and offers timely prompts.'}</p>
    </div>
    <div className="walkthrough">
      <div className="story-steps">{steps.map((step,n)=><button key={n} aria-pressed={index===n} onClick={()=>setIndex(n)}>
        <span>0{n+1}</span><strong>{step.title[i]}</strong>
        {index===n && <p>{step.body[i]}</p>}
      </button>)}</div>
      <div className="recall-scene">
        <header><Glasses size={19}/> {zh?'眼镜实录 · 情节示意':'Smart glasses · Illustrated example'}</header>
        <div className="recall-turn" aria-live="polite" key={index}>
          <span><Icon size={25}/></span>
          <h3>{label[i]}</h3>
          <p>{index===2&&<MapPin size={17}/>}{detail[i]}</p>
        </div>
        <div className="recall-time">
          <span>16:07</span>
          <div aria-hidden="true">{Array.from({length:64},(_,n)=>
            <i key={n} className={n<21*(index+1)?'lit':''} style={{height:4+Math.pow(Math.sin(n*.21+1),2)*(12+16*Math.cos(n*4.5)**2)}}/>)}</div>
          <a href="#/playground?story=04">{zh?'打开实录':'Open clip'} <ArrowUpRight size={16}/></a>
        </div>
      </div>
    </div>
  </section>
}
