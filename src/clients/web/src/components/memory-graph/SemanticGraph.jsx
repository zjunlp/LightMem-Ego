import { Waypoints } from 'lucide-react'
import { useLanguage } from '../../i18n.jsx'
import GraphCanvas from './GraphCanvas.jsx'

export default function SemanticGraph({view,model,onSelect,selection,...props}) {
  const zh=useLanguage().language==='zh'
  const name=id=>model.semanticEntityById.get(id)?.label || id
  const active=selection?.kind==='fact' && view.visibleFactIds.has(selection.id)
  const title=zh?'定位一条关系':'Find a connection'
  return <>
    <div className="graph-picker fact-picker">
      <Waypoints size={20}/>
      <select aria-label={title} value={active?selection.id:''} disabled={!view.visibleFacts.length}
        onChange={e=>e.target.value ? onSelect('fact',e.target.value) : props.onClear()}>
        <option value="">{title}</option>
        {view.visibleFacts.map(f=><option value={f.id} key={f.id}>
          {name(f.source)} → {f.relation} → {name(f.target)}
        </option>)}
      </select>
    </div>
    <GraphCanvas mode="semantic" elements={view.semantic.elements} selection={selection} onSelect={onSelect} {...props}/>
  </>
}
