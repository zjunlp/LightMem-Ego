import { useEffect, useRef } from 'react'
import { useTheme } from '../../components/ThemeProvider.jsx'

// A twisted bundle of fibres follows a lemniscate. Moving samples travel along
// the very same paths as the fine lines, even during pointer interaction.
export default function MemoryFlow() {
  const ref = useRef(null)
  const { theme } = useTheme()
  useEffect(() => {
    const canvas = ref.current
    if (!window.ResizeObserver) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    const reduced = matchMedia('(prefers-reduced-motion: reduce)')
    const dark = theme === 'dark'
    let seed = 13
    const random = () => (seed = seed * 16807 % 2147483647) / 2147483647
    const tau = 2*Math.PI
    const grains = Array.from({ length: 4400 }, () => ({
      t: random()*tau, band: random() * 2 - 1, speed: .045 + .06*random(),
      spread: random()**5 * 90, angle: random()*tau, size: .4 + random()**5*1.65
    }))
    let running = false, frame, last = -Infinity, x = 0, y = 0, dx = 0, dy = 0
    let gradient
    function draw(ms) {
      if (running && !reduced.matches) frame = requestAnimationFrame(draw)
      if (ms-last < 33) return
      last = ms
      const time = reduced.matches ? 0 : ms/1000
      x += (dx-x)*.08
      y += (dy-y)*.08
      const tilt = -.265 + x*.05
      const cos = Math.cos(tilt), sin = Math.sin(tilt)
      function point(t, u) {
        const twist = 2*t + time*.36
        const width = 38 + 13*Math.sin(t*2+time*.4)
        const a = 247*Math.cos(t) + u*width*Math.cos(t)*(.72+.5*Math.cos(twist)) + 12*Math.sin(t)*x
        const b = 112*Math.sin(2*t) + u*width*(.82*Math.sin(2*t)+.66*Math.sin(twist)) + 20*Math.sin(t)*y + 7*Math.sin(4*t+time*.6+u)
        return [385+a*cos-b*sin, 260+b*cos+a*sin]
      }
      ctx.clearRect(0,0,770,520)
      ctx.strokeStyle = ctx.fillStyle = gradient
      for (let i=-51; i<=51; i++) {
        const u = i/42
        ctx.globalAlpha = Math.abs(i)>42 ? .095 : (.19+.12*Math.cos(i*.35+time))*(dark?1.55:1)
        ctx.lineWidth = .75
        ctx.beginPath()
        for (let step=0; step<=260; step++) {
          const [px, py] = point(step*tau/260, u)
          ctx.lineTo(px,py)
        }
        ctx.stroke()
      }
      ctx.globalAlpha = dark ? .94 : .77
      ctx.beginPath()
      for (const g of grains) {
        const [px, py] = point(g.t + g.speed*time,g.band)
        const a = px+g.spread*Math.cos(g.angle), b = py+g.spread*Math.sin(g.angle)
        ctx.moveTo(a+g.size,b)
        ctx.arc(a,b,g.size,0,tau)
      }
      ctx.fill()
      for(let i=0;i<10;i++) {
        const [a,b] = point(i*tau/10 + time*.12, Math.sin(i*17))
        for(const [radius,alpha] of [[12,.1],[7,.2],[3.5,1],[1.8,1]]) {
          ctx.globalAlpha = alpha
          ctx.fillStyle = radius<2 ? 'white' : gradient
          ctx.beginPath()
          ctx.arc(a,b,radius,0,tau)
          ctx.fill()
        }
      }
    }
    function resize() {
      const scale = Math.min(devicePixelRatio,2)*canvas.clientWidth/770
      if (!scale) return
      canvas.width = 770*scale
      canvas.height = 520*scale
      ctx.setTransform(scale,0,0,scale,0,0)
      gradient = ctx.createLinearGradient(108,310,656,200)
      const colors = dark ? ['#39fbcd','#22deff','#698fff','#ba8aff'] : ['#00ada4','#009ee9','#4753fc','#a14ef4']
      colors.forEach((color,i)=>gradient.addColorStop(i/3,color))
      restart()
    }
    function restart() {
      cancelAnimationFrame(frame)
      last = -Infinity
      draw(performance.now())
    }
    const resizeObserver = new ResizeObserver(resize)
    const visibility = new IntersectionObserver(([entry])=>{ running = entry.isIntersecting; restart() })
    function pointer(e) {
      if (reduced.matches) return
      dx = e.offsetX/canvas.clientWidth*2-1
      dy = e.offsetY/canvas.clientHeight*2-1
    }
    resize()
    resizeObserver.observe(canvas)
    visibility.observe(canvas)
    reduced.addEventListener('change',resize)
    canvas.addEventListener('pointermove',pointer)
    return () => {
      resizeObserver.disconnect()
      visibility.disconnect()
      reduced.removeEventListener('change',resize)
      canvas.removeEventListener('pointermove',pointer)
      cancelAnimationFrame(frame)
    }
  }, [theme])
  return <canvas className="memory-flow" ref={ref} aria-hidden="true"/>
}
