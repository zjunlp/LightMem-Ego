import { useLayoutEffect, useRef } from 'react'
import { placeLabels } from './graphLabels.js'

export default function GraphLabels({cy,items,onSelect,scale}) {
  const layer = useRef(null)
  useLayoutEffect(()=>{
    if(!cy) return
    let frame
    const update=()=>{
      frame=null
      if(!layer.current || cy.destroyed() || !cy.width()) return
      const nodes=[]
      for(const el of layer.current.children) {
        const node=cy.getElementById(el.dataset.node)
        if(!node.length) continue
        const {x,y}=node.renderedPosition()
        const rank=node.degree()+Math.min(50,node.data('factCount')||0)
        const active=node.hasClass('lit') || node.hasClass('near')
        const hidden=node.hasClass('faint') || (node.hasClass('muted') && !active)
        nodes.push({el,x,y,id:node.id(),r:node.renderedWidth()/2+2,hidden,
          w:el.offsetWidth,h:el.offsetHeight,rank:rank+(active?500:0)+(node.hasClass('picked')?1000:0)})
      }
      const positions=placeLabels(nodes,cy.width(),cy.height())
      for(const {id,el} of nodes) {
        const pos=positions.get(id)
        el.style.visibility=pos?'visible':'hidden'
        if(pos) el.style.transform='translate('+pos[0]+'px,'+pos[1]+'px)'
      }
    }
    const schedule=()=>{if(!frame) frame=requestAnimationFrame(update)}
    const events='position resize zoom pan class style'
    cy.on(events,schedule)
    schedule()
    return ()=>{
      cy.off(events,schedule)
      cancelAnimationFrame(frame)
    }
  },[cy,items,scale])
  return <div className="graph-labels" ref={layer}>
    {items.filter(item=>item.data.graphKind==='entity').map(({data})=>
      <button type="button" data-node={data.id} key={data.id} title={data.label}
        onClick={()=>onSelect('entity',data.id)}>{data.label}</button>)}
  </div>
}
