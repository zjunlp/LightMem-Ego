import CameraGrid from './CameraGrid.jsx'
import { useImperativeHandle, useRef, useState } from 'react'
import { Music2, Thermometer, CircleParking, Coffee, Check, X } from 'lucide-react'
const trips = [
  { icon: Thermometer, at: '08:30', name: ['Commute','通勤'], state:['Parked · 29°C','已停车 · 29°C'], speed:0,
    context:['The driver usually prefers 23°C on weekday mornings.', '驾驶员工作日早晨通常偏好 23°C。'],
    offer:['Set the cabin to 23°C?', '需要将空调调至 23°C 吗？'] },
  { icon: Music2, at:'18:15', name:['After work','下班'], state:['Driving · 23°C','行驶中 · 23°C'], speed:32,
    context:['On the way home, the driver prefers soft music and fewer notifications.', '下班途中，驾驶员偏好轻音乐和较少的消息提示。'],
    offer:['Play the evening playlist?', '播放晚间轻音乐歌单吗？'] },
  { icon: Coffee, at:'20:10', name:['Rest stop','休息'], state:['Parked · 22°C','已停车 · 22°C'], speed:0,
    context:['At rest stops, the driver usually takes a 15-minute break.', '服务区停车时，驾驶员通常休息 15 分钟。'],
    offer:['Set a 15-minute reminder?', '设置 15 分钟后的提醒吗？'] }
]
export default function Cockpit({ref,zh,send,...replay}) {
  const [trip,setTrip] = useState(0)
  const [decision,setDecision] = useState('')
  const [pending,setPending] = useState(false)
  const i = zh ? 1 : 0
  const item=trips[trip]
  const cameras=useRef(null)
  useImperativeHandle(ref,()=>({
    async snapshot(session) {
      const views=await cameras.current.snapshot(session)
      return [zh?'模拟座舱':'Simulated cabin',item.at,item.name[i],item.state[i],item.speed+' km/h',
        item.context[i],item.offer[i],decision,views].filter(Boolean).join(' · ')
    }
  }))
  async function resolve(result, index=trip) {
    setPending(true)
    const step=trips[index]
    const note=[zh?'模拟座舱':'Simulated trip',step.name[i],step.state[i],step.context[i],step.offer[i],result].join(' · ')
    try {
      if(await send(note)) {setTrip(index);setDecision(result)}
    } finally {setPending(false)}
  }
  return <div className="cockpit">
    <div className="trip-choices">{trips.map(({icon:Icon,name},n)=>
      <button key={n} aria-pressed={trip===n} disabled={pending || replay.asking} onClick={()=>resolve('',n)}><Icon size={16}/>{name[i]}</button>)}</div>
    <CameraGrid ref={cameras} {...replay} zh={zh} trip={item}/>
    <div className="sim-body">
      <small><CircleParking size={15}/> {zh?'模拟事件 · 不连接真实车辆':'Simulated events · No vehicle connection'}</small>
      <p>{item.context[i]}</p><strong>{item.offer[i]}</strong>
      {decision ? <p>{decision} <button disabled={pending || replay.asking} onClick={()=>resolve('')}>{zh?'重试':'Replay'}</button></p> :
      <div className="trip-choices"><button disabled={pending || replay.asking} onClick={()=>resolve(zh?'已确认建议':'Suggestion accepted')}><Check size={15}/>{zh?'确认':'Accept'}</button>
        <button disabled={pending || replay.asking} onClick={()=>resolve(zh?'已拒绝建议':'Suggestion declined')}><X size={15}/>{zh?'拒绝':'Decline'}</button></div>}
    </div>
  </div>
}
