import { NODE_COLOR_STYLES } from './nodeColorPalette.js'
import { buildGraphAppearance } from './graphAppearance.js'

export function graphStyles(theme, scale) {
  const dark = theme === 'dark'
  const ink = dark ? '#ebf6ff' : '#182c50'
  const background = dark ? '#111d34' : '#f8fbff'
  const accent = dark ? '#6be8f5' : '#1278ba'
  const chip = {
    'text-background-color': background, 'text-background-opacity': .92,
    'text-background-padding': 3, 'text-background-shape': 'roundrectangle'
  }
  return buildGraphAppearance([
    ...NODE_COLOR_STYLES,
    {selector:'node',style:{
      label:'',
      'text-valign':'bottom', 'text-wrap':'ellipsis', 'text-max-width':105,
      'min-zoomed-font-size':7, width:'data(size)', height:'data(size)',
      'border-width':1.7, 'border-color':dark?'#d6edff':'#ffffff','border-opacity':.9,
      'underlay-shape':'ellipse','underlay-padding':8,'underlay-opacity':.16,
      'overlay-opacity':0
    }},
    {selector:'node[graphKind = "event"]',style:{
      label:'data(caption)',shape:'ellipse',width:104,height:104,'text-valign':'center','text-margin-y':0,
      'text-background-opacity':0,'font-size':16,'text-wrap':'wrap','text-max-width':86,
      'background-fill':'linear-gradient','background-gradient-direction':'to-bottom-right',
      'background-gradient-stop-colors':'#2ac7c4 #177bcb #404bbf', color:'#fafdff',
      'underlay-color':'#259fee','underlay-padding':11,'underlay-opacity':.18
    }},
    {selector:'edge',style:{
      ...chip,'curve-style':'bezier','control-point-step-size':39,
      width:'data(thickness)', 'line-color':'#859dbc','target-arrow-color':'#859dbc',
      'target-arrow-shape':'triangle','arrow-scale':.78,'line-opacity':.68,
      label:'data(caption)', color:ink, 'font-size':10.5,'min-zoomed-font-size':9,
      'overlay-opacity':0
    }},
    {selector:'edge[graphKind = "mentions"]',style:{
      'line-style':'dashed','line-dash-pattern':[5,5],'line-color':'#43a9cc',
      'target-arrow-shape':'none','line-opacity':.56
    }},
    ...Object.entries({spatial:'#14b8a6',action:'#8b5cf6',state:'#f59e0b',dialogue:'#ec4899'})
      .map(([kind,color])=>({selector:'edge[relationGroup = "'+kind+'"]', style:{'line-color':color,'target-arrow-color':color}})),
    {selector:'edge[habitStrength = "low"]',style:{'line-style':'dotted'}},
    {selector:'edge[habitStrength = "medium"]',style:{'line-style':'dashed'}},
    {selector:'.muted',style:{opacity:.19}},
    {selector:'.lit',style:{opacity:1,'z-index':10}},
    {selector:'node.lit',style:{'underlay-opacity':.28,'min-zoomed-font-size':0}},
    {selector:'edge.lit',style:{label:'data(label)','min-zoomed-font-size':6,'line-opacity':1,width:2.5}},
    {selector:'.faint',style:{opacity:.13}},
    {selector:'.near',style:{opacity:1,'z-index':20}},
    {selector:'node.picked, node.pointed',style:{'border-color':accent,'border-width':3,'underlay-opacity':.4,'z-index':30}},
    {selector:'edge.picked, edge.pointed',style:{label:'data(label)',width:4,'line-opacity':1,'underlay-opacity':.13,'underlay-color':accent,'underlay-padding':4,'z-index':30}}
  ],theme,scale)
}
