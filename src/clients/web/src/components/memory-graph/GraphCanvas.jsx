import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import cytoscape from 'cytoscape'
import coseBilkent from 'cytoscape-cose-bilkent'
import CytoscapeComponent from 'react-cytoscapejs'
import { useLanguage } from '../../i18n.jsx'
import { useTheme } from '../ThemeProvider.jsx'
import GraphLabels from './GraphLabels.jsx'
import GraphLegend from './GraphLegend.jsx'
import GraphZoomControls from './GraphZoomControls.jsx'
import { graphStyles } from './graphStyles.js'
import useGraphPageScroll from './useGraphPageScroll.js'
import useGraphTextScale from './useGraphTextScale.js'
import { connectedGraphContext, focusGraphElements } from './graphViewportUtils.js'

cytoscape.use(coseBilkent)
const preset = {name:'preset',fit:false}
const surface = {width:'100%',height:'100%'}
const motion = () => !window.matchMedia?.('(prefers-reduced-motion: reduce)').matches

function decorate(elements) {
  const count = elements.filter(e=>e.group==='nodes').length
  return elements.map(element=>{
    const {data} = element
    const event = data.graphKind==='event'
    const edge = element.group==='edges'
    const caption = event ? data.shortTime.replace(' ','\n')
      : edge && (count>12 || data.graphKind==='mentions') ? '' : data.label
    const size = 27+Math.min(45,Math.sqrt(data.visualWeight||1)*10)
    const thickness = 1.6+Math.min(4,Math.sqrt(data.supportCount||0)*.65)
    return {...element,data:{...data,caption,size,thickness}}
  })
}

export default function GraphCanvas({mode, elements, selection, linkedIds, onSelect, onClear}) {
  const {t} = useLanguage()
  const {theme} = useTheme()
  const scale = useGraphTextScale()
  const [cy,setCy] = useState(null)
  const [tip,setTip] = useState(null)
  const host = useRef(null)
  const arrange = useCallback((graph)=>{
    if(!graph.nodes().length || !graph.width() || !graph.height()) return
    // Preserve manually dragged positions when returning to the same size.
    const box = graph.nodes().boundingBox({includeLabels:false})
    const aspect = graph.width()/graph.height()
    const factor = Math.min(2.6, Math.max(.55, aspect*box.h/Math.max(1,box.w)))
    if(box.w>1 && box.h>1 && Math.abs(factor-1)>.09) {
      graph.nodes().positions(n=>({x:n.position('x')*factor,y:n.position('y')}))
    }
    graph.fit(graph.elements(),36)
  },[])
  const register = useCallback(instance=>setCy(instance),[])
  const styles = useMemo(()=>graphStyles(theme,scale),[theme,scale])
  const items = useMemo(()=>decorate(elements),[elements])
  const semantic = mode==='semantic'
  const structure = JSON.stringify(items.map(({data:d})=>[d.id,d.source,d.target]))
  const targets = JSON.stringify(linkedIds)
  const label = semantic ? t('Semantic graph') : t('Episodic graph')
  useGraphPageScroll(cy)

  useEffect(()=>{
    if(!cy || cy.destroyed()) return
    setTip(null)
    cy.stop()
    if(semantic && cy.nodes().length>1) {
      // Seed with a golden spiral. The same collection starts in the same
      // positions, even when the graph was opened from a different page.
      cy.nodes().positions((_,i)=>({
        x:68*Math.sqrt(i)*Math.cos(i*2.4), y:56*Math.sqrt(i)*Math.sin(i*2.4)
      }))
      cy.layout({name:'cose-bilkent',quality:'default',fit:false,animate:false,
        randomize:false,nodeDimensionsIncludeLabels:true,numIter:900,
        nodeRepulsion:5200,idealEdgeLength:94,gravity:.26,edgeElasticity:.32,
        tilingPaddingVertical:22,tilingPaddingHorizontal:28}).run()
    }
    arrange(cy)
  },[cy,structure,semantic,arrange])

  useEffect(()=>{
    if(!cy) return
    const active = selection?.id ? cy.getElementById(selection.id) : cy.collection()
    const related = JSON.parse(targets).reduce((all,id)=>all.union(cy.getElementById(id)),cy.collection())
    const context = connectedGraphContext(active.union(related))
    cy.batch(()=>{
      cy.elements().removeClass('lit picked muted faint near pointed')
      if(!context.length) return
      context.addClass('lit')
      active.addClass('picked')
      cy.elements().difference(context).addClass('muted')
    })
    if(semantic && context.length) focusGraphElements(cy,context,motion()?275:0)
    else if(!selection && cy.nodes().length) cy.fit(cy.elements(),36)
  },[cy,selection,targets,structure,semantic])

  useEffect(()=>{
    if(!cy) return
    const click = ({target})=>{
      if(target===cy) return onClear()
      if(target.isNode()) onSelect(target.data('graphKind'),target.id())
      else if(semantic) onSelect('fact',target.id())
    }
    const leave = ()=>{
      setTip(null)
      cy.elements().removeClass('near pointed faint')
    }
    const enter = ({target,renderedPosition:p})=>{
      const context = connectedGraphContext(target)
      cy.batch(()=>{
        cy.elements().removeClass('near pointed faint')
        context.addClass('near')
        target.addClass('pointed')
        cy.elements().difference(context).addClass('faint')
      })
      const text = target.isNode() ? target.data('label') :
        [target.source().data('label'),target.data('label') || t('Mention'),target.target().data('label')].join(' → ')
      setTip({text,x:Math.max(0,Math.min(cy.width()-228,p.x-106)),y:p.y>100?p.y-24:p.y+32,above:p.y>100})
    }
    cy.on('tap',click)
    cy.on('mouseover','node,edge',enter)
    cy.on('mouseout','node,edge',leave)
    cy.on('grab zoom pan',leave)
    return ()=>{
      cy.off('tap',click)
      cy.off('mouseover','node,edge',enter)
      cy.off('mouseout','node,edge',leave)
      cy.off('grab zoom pan',leave)
    }
  },[cy,semantic,onSelect,onClear])

  useEffect(()=>{
    if(!cy || !window.ResizeObserver) return
    const observer = new ResizeObserver(([entry])=>{
      if(!entry.contentRect.width || cy.destroyed()) return
      cy.resize()
      arrange(cy)
    })
    observer.observe(host.current)
    return ()=>observer.disconnect()
  },[cy,arrange])

  const count=items.filter(item=>item.group==='nodes').length
  return <div ref={host} className="memory-graph-canvas" role="region" aria-label={t(semantic?
    'Semantic graph with {value1} visible nodes':'Episodic graph with {value1} visible nodes',{value1:count})}>
    {!count && <div className="memory-graph-canvas-empty">{t(semantic?
      'No semantic facts match the current filters.':'No episodic events match the current filters.')}</div>}
    <CytoscapeComponent className="memory-graph-surface" elements={items} stylesheet={styles}
      layout={preset} cy={register} style={surface} minZoom={.12} maxZoom={2.5} autounselectify/>
    <GraphLabels cy={cy} items={items} onSelect={onSelect} scale={scale}/>
    {tip && <div className="graph-tip" style={{left:tip.x,top:tip.y,transform:tip.above?'translateY(-100%)':''}}>{tip.text}</div>}
    <GraphLegend mode={mode}/>
    <GraphZoomControls cy={cy} disabled={!count} label={label}/>
  </div>
}
