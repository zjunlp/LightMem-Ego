import {describe, expect, it} from 'vitest'
import {buildGraphResponse} from '../../test/memoryFixtures.js'
import {
  DEFAULT_GRAPH_FILTERS, buildGraphModel, deriveGraphView, normalizeMemoryGraphResponse
} from '../../utils/memoryGraphUtils.js'
import {placeLabels} from './graphLabels.js'

describe('memory graph navigation',()=>{
  const payload=buildGraphResponse(2)
  for(const i of [0,1,2]) {
    const id='event'+i
    payload.episodic.nodes.push({id,kind:'event',title:'Trip '+i,
      eventTime:{timelineStartSeconds:i*30,timelineEndSeconds:i*30+29}})
    payload.episodic.nodes.push({id:'e'+i,kind:'entity',label:'Station '+i})
    payload.episodic.edges.push({id:'edge'+i,kind:'mentions',source:id,target:'e'+i})
  }
  const model=buildGraphModel(normalizeMemoryGraphResponse(payload,'session-1'))
  it('keeps the full timeline and displays the chosen event and only its entities',()=>{
    const view=deriveGraphView(model,DEFAULT_GRAPH_FILTERS,'event2')
    expect(view.visibleEvents).toHaveLength(3)
    expect(view.episodic.elements.map(e=>e.data.id)).toEqual(['event2','e2','edge2'])
  })
  it('falls back to the first match and clears the canvas when filters exclude all events',()=>{
    const view=deriveGraphView(model,{...DEFAULT_GRAPH_FILTERS,query:'Station 1'},'event2')
    expect(view.episodic.event.id).toBe('event1')
    expect(deriveGraphView(model,{...DEFAULT_GRAPH_FILTERS,query:'unknown'}).episodic.elements).toEqual([])
  })
  it('prioritizes visible hubs without covering other nodes or overflowing the canvas',()=>{
    const node={x:80,y:50,w:130,h:18,r:10,rank:2}
    const result=placeLabels([{...node,id:'leaf'},{...node,id:'hub',rank:10},
      {...node,id:'outside',x:-5}],160,84)
    expect([...result.keys()]).toEqual(['hub','leaf'])
    expect(result.get('hub')).toEqual([15,64])
    expect(result.get('leaf')).toEqual([15,18])
  })
})
