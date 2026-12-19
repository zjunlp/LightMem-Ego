import { useEffect, useRef, useState } from 'react'
import {
  Activity, ArrowUp, AudioLines, Brain, Camera, Check, CircleStop, Clock3,
  FileVideo, Focus, Mic, MicOff, MonitorUp, Pause, Play, RotateCcw, Volume2, VolumeX,
} from 'lucide-react'
import { useLanguage } from '../../i18n.jsx'
import { listSessionMemories } from '../../api/platformApi.js'
import { useDuplex } from './useDuplex.js'
import { useVideo } from './useVideo.js'
import Decisions from './Decisions.jsx'
import './duplex.css'

const timestamp = seconds => String(Math.floor(seconds / 60)).padStart(2, '0') + ':' +
  String(Math.floor(seconds % 60)).padStart(2, '0')
const ms = value => value == null ? '—' : Math.round(value) + ' ms'
const frameTime = ({ seconds }) => {
  const ticks = Math.round(seconds * 100)
  return timestamp(ticks / 100) + '.' + String(ticks % 100).padStart(2, '0')
}

function Conversation({ rows, zh, listening, transcript, suggest }) {
  const bottom = useRef(null)
  useEffect(() => {
    const el = bottom.current
    if (el) el.scrollTop = el.scrollHeight
  }, [rows, transcript])
  return <div className="dx-log" ref={bottom} role="log" aria-label={zh ? '实时对话' : 'Conversation'}>
    {!rows.length && !listening && <div className="dx-empty">
      <div className="dx-wave" aria-hidden>{[10, 22, 14, 31, 46, 23, 39, 17, 29, 12, 8].map(h =>
        <i key={h} style={{ height: h }}/>)}</div>
      <h2>{zh ? '边看边聊' : 'Talk as it happens'}</h2>
      <p>{zh ? '播放视频，随时提问。开麦后，直接说话就能打断播报。' :
        'Start the stream and ask about what you see. With the mic on, speak to interrupt a reply.'}</p>
      <button type="button" onClick={suggest}>{zh ? '现在画面里有什么？' : 'What’s happening now?'} ↗</button>
    </div>}
    {rows.map(row => <div key={row.turn} className="dx-turn">
      {row.question && <p className="dx-user">{row.question}</p>}
      <small><AudioLines size={14}/>{row.action === 'no_evidence' ? (zh ? '在线记忆' : 'Live memory') :
        row.lane === 'watch' ? (zh ? '主动播报' : 'Observation') : 'ProStream'}
        <time>{timestamp(row.seconds)}</time>
        {row.first_ms != null && <span>{ms(row.first_ms)}</span>}
      </small>
      <p>{row.text || (row.interrupted ? '' : row.final ?
        (zh ? '这一轮没有完整答复。' : 'No complete reply this turn.') : '…')}
        {!row.final && !row.interrupted && <i className="dx-caret"/>}</p>
      {row.interrupted && <small>{zh ? '已打断' : 'Interrupted'}</small>}
      {row.evidence?.some(frame => frame.role === 'HISTORY') && <small className="dx-evidence">
        <Clock3 size={13}/>{zh ? '参考画面' : 'Frames used'}
        <time>{row.evidence.map(frameTime).join(' · ')}</time>
      </small>}
      {row.raw && !row.text && !row.interrupted && <details>
        <summary>{zh ? '查看模型原始输出' : 'View raw model output'}</summary>
        <code>{row.raw}</code>
      </details>}
    </div>)}
    {listening && <p className="dx-user">{transcript || (zh ? '正在听…' : 'Listening…')}</p>}
  </div>
}

function Memory({ session, revision, zh }) {
  const [entries, setEntries] = useState([])
  const [error, setError] = useState('')
  useEffect(() => {
    setError('')
    if (!session) { setEntries([]); return }
    const abort = new AbortController()
    listSessionMemories(session.session_id, { signal: abort.signal }).then(result => {
      if (!abort.signal.aborted) setEntries(result.memories || [])
    }).catch(err => { if (!abort.signal.aborted) setError(err.message) })
    return () => abort.abort()
  }, [session?.session_id, revision])
  return <div className="dx-log">
    {error && <p role="alert">{error}</p>}
    <p className="pg-hint">{zh ? '当前会话的画面记录与问答，断开后释放在线记忆。' :
      'Observations and replies in this session. Live memory is cleared on disconnect.'}</p>
    {entries.map(row => <div className="dx-turn" key={row.memory_id}>
      <small><Clock3 size={14}/>{timestamp(row.metadata.seconds)} · {row.metadata.question ||
        (zh ? '画面记录' : 'Observation')}</small><p>{row.content}</p>
    </div>)}
    {!entries.length && <div className="dx-empty"><Brain size={32}/><p>{zh ? '尚无记忆。' : 'No memories yet.'}</p></div>}
  </div>
}

export default function Workspace(props) {
  const zh = useLanguage().language === 'zh'
  const { descriptor, source, initialSession, proactive } = props
  const speech = descriptor.metadata.local_audio
  const defaultInstruction = zh ? '每当画面中开始一个新动作时，用一句中文告诉我正在做什么。' :
    'Tell me in one short sentence whenever a new action begins.'
  const [draft, setDraft] = useState(defaultInstruction)
  const [watch, setWatch] = useState(defaultInstruction)
  const previousDefault = useRef(defaultInstruction)
  const [question, setQuestion] = useState('')
  const [tab, setTab] = useState('chat')
  const picker = useRef(null)
  const duplex = useDuplex(props, proactive ? watch : '', zh)
  const video = useVideo(source, duplex)
  const { phase, error, metrics, speaking, listening, mic, voice } = duplex
  const busy = phase === 'connecting'
  const connected = phase === 'ready'
  useEffect(() => {
    // Localize only an untouched suggestion. Keep the exact active instruction.
    const old = previousDefault.current
    if (phase === 'idle' && old !== defaultInstruction && draft === old && watch === old) {
      setDraft(defaultInstruction)
      setWatch(defaultInstruction)
    }
    if (phase === 'idle') previousDefault.current = defaultInstruction
  }, [phase, defaultInstruction, draft, watch])
  const wrap = fn => async () => {
    try { await fn() } catch (err) { duplex.setError(err.message) }
  }
  function applyWatch() {
    if (!draft.trim()) return
    setWatch(draft.trim())
    duplex.socket.current?.send('watch', { text: draft.trim() })
  }
  const ask = async text => {
    if (!text.trim()) return
    setTab('chat')
    await video.ask(text.trim())
    setQuestion('')
  }
  const status = busy ? (zh ? '正在加载模型…' : 'Loading model…') :
    listening ? (zh ? '正在听' : 'Listening') :
    speaking ? (zh ? '正在播报' : 'Speaking') :
    connected ? (zh ? '已连接' : 'Connected') : (zh ? '待连接' : 'Ready to connect')
  const EmptyIcon = source === 'file' ? FileVideo : source === 'camera' ? Camera : MonitorUp
  const needFile = source === 'file' && !video.url
  const choose = () => picker.current?.click()
  return <div className="pg-workspace dx">
    <section className="pg-left dx-source">
      <div className="pg-screen dx-video">
        <video ref={video.video} playsInline muted preload="auto" src={video.url || undefined}
          controls={!video.live && !!video.url} onSeeked={video.onSeek} onEnded={video.ended}
          onPause={video.onPause} onPlay={video.onPlay}
          onError={() => duplex.setError(zh ? '无法解码视频，请选择浏览器支持的视频。' : 'Choose a video supported by this browser.')}/>
        {!video.url && !video.active && <button onClick={needFile ? choose : wrap(video.run)} disabled={busy}>
          <EmptyIcon/>{needFile ? (zh ? '选择视频' : 'Choose a video') : source === 'camera' ?
            (zh ? '连接摄像头' : 'Connect camera') : (zh ? '选择要共享的窗口' : 'Choose a window to share')}
        </button>}
        <div className="dx-hud" data-live={video.active}><i/>{video.active ? 'LIVE' : 'PREVIEW'} · {video.fps} FPS</div>
      </div>
      <div className="dx-actions">
        <button className="pg-primary" disabled={busy} onClick={needFile ? choose : wrap(video.run)}>
          {video.active ? <Pause size={15}/> : <Play size={15}/>}
          {needFile ? (zh ? '选择视频' : 'Choose video') : video.active ? (zh ? '暂停观测' : 'Pause stream') :
            busy ? (zh ? '正在连接…' : 'Connecting…') : (zh ? '开始观测' : 'Start stream')}
        </button>
        {source === 'file' && <>
          <input hidden type="file" accept="video/*" ref={picker} onChange={e => {
            video.load(e.target.files?.[0]); e.target.value = ''
          }}/>
          {!needFile && <button className="dx-icon" onClick={choose} aria-label={zh ? '更换视频' : 'Replace video'}><FileVideo/></button>}
        </>}
        {connected && <button className="dx-icon" onClick={video.reset} title={zh ? '清空在线记忆' : 'Clear live memory'}
          aria-label={zh ? '清空在线记忆' : 'Clear live memory'}><RotateCcw/></button>}
        <small className="dx-status" data-on={connected}><i/>{status}</small>
      </div>
      {proactive && <div className="dx-watch">
        <label htmlFor="dx-rule"><Focus size={16}/>{zh ? '持续观察指令' : 'Watch instruction'}</label>
        <div>
          <textarea id="dx-rule" maxLength={2048} rows={2} value={draft} onChange={e => setDraft(e.target.value)}
            onBlur={() => { if (!connected && draft.trim()) setWatch(draft.trim()) }}/>
          <button aria-label={zh ? '应用指令' : 'Apply instruction'} disabled={!draft.trim() || watch === draft.trim()}
            className="dx-icon" onClick={applyWatch}><Check/></button>
        </div>
      </div>}
      <dl className="dx-metrics">
        <div><dt>{zh ? '画面帧数' : 'Frames'}</dt><dd>{metrics.frames}{metrics.skipped > 0 && <small> · {metrics.skipped} {zh ? '合并' : 'merged'}</small>}</dd></div>
        <div><dt>{zh ? '视觉决策' : 'Visual decision'}</dt><dd>{ms(metrics.control)}</dd></div>
        <div title={zh ? '服务端本轮处理开始到首段文字，不含语音识别和网络' :
          'Server turn start to first text. Excludes speech recognition and network time.'}>
          <dt>{zh ? '首段文字' : 'First text'}</dt><dd>{ms(metrics.first)}</dd></div>
        <div><dt>{zh ? '视觉上下文' : 'Vision context'}</dt><dd>{metrics.context.toLocaleString()} <small>tok</small></dd></div>
      </dl>
    </section>
    <section className="pg-right dx-interaction">
      <div className="pg-tabs">
        <button aria-pressed={tab === 'chat'} onClick={() => setTab('chat')}>{zh ? '实时对话' : 'Conversation'}</button>
        <button aria-pressed={tab === 'memory'} onClick={() => setTab('memory')}>{zh ? '在线记忆' : 'Live memory'}</button>
        <button aria-pressed={tab === 'trace'} onClick={() => setTab('trace')}>{zh ? '原始决策' : 'Trace'}</button>
        <span><Activity size={14}/>Full duplex</span>
      </div>
      {tab === 'chat' ? <Conversation {...duplex} zh={zh}
        suggest={wrap(() => ask(zh ? '现在画面里有什么？' : 'What is happening now?'))}/> :
        tab === 'trace' ? <Decisions rows={duplex.decisions} zh={zh}/> :
          <Memory session={initialSession} revision={duplex.memoryRevision} zh={zh}/>}
      {error && <p className="pg-error" role="alert">{error}</p>}
      <form className="pg-composer" onSubmit={e => { e.preventDefault(); wrap(() => ask(question))() }}>
        <textarea value={question} maxLength={2048} rows={2} aria-label={zh ? '向模型提问' : 'Ask ProStream'}
          placeholder={zh ? '问问刚刚发生了什么…' : 'Ask about the scene or an earlier moment…'}
          onChange={e => setQuestion(e.target.value)}
          onKeyDown={e => {
            if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault()
              if (!busy) e.currentTarget.form.requestSubmit()
            }
          }}/>
        <div>
          {speech && <>
            <button type="button" className="dx-icon" disabled={busy} aria-pressed={mic}
              aria-label={zh ? '麦克风' : 'Microphone'} title={zh ? '麦克风' : 'Microphone'} onClick={wrap(duplex.toggleMic)}>
              {mic ? <Mic/> : <MicOff/>}</button>
            <button type="button" className="dx-icon" disabled={busy} aria-pressed={voice}
              aria-label={zh ? '语音播报' : 'Voice output'} title={zh ? '语音播报' : 'Voice output'} onClick={wrap(duplex.toggleVoice)}>
              {voice ? <Volume2/> : <VolumeX/>}</button>
          </>}
          <button type="button" className="dx-stop" disabled={!connected} onClick={duplex.interrupt}>
            <CircleStop size={16}/>{zh ? '打断' : 'Interrupt'}</button>
          <button type="submit" className="dx-submit" aria-label={zh ? '发送' : 'Send'} disabled={busy || !question.trim()}><ArrowUp size={19}/></button>
        </div>
      </form>
    </section>
  </div>
}
