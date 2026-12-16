// Layered vector illustrations share a light source and a translucent bevel.
const palette = {
  playground: ['#a1fff4','#00ccbf','#0564c4'],
  memory: ['#b6f6ff','#389cff','#4139cf'],
  scenarios: ['#ffd5ff','#ac72ff','#5135df'],
  devices: ['#fff5ad','#ff9e4a','#e94959']
}

export default function ModuleArt({id}) {
  const [light,mid,deep]=palette[id]
  const paint = name => 'url(#'+id+'-'+name+')'
  const glass=paint('glass'), rim=paint('rim'), solid=paint('solid')
  return <svg className="module-art" viewBox="0 0 208 138" fill="none" aria-hidden="true" strokeLinejoin="round">
    <defs>
      <linearGradient id={id+'-glass'} x1="0" y1=".1" x2=".85" y2="1">
        <stop stopColor="white"/><stop offset=".28" stopColor={light} stopOpacity=".84"/>
        <stop offset=".68" stopColor={mid} stopOpacity=".64"/><stop offset="1" stopColor={deep} stopOpacity=".86"/>
      </linearGradient>
      <linearGradient id={id+'-solid'} x2=".65" y2="1">
        <stop stopColor={light}/><stop offset=".44" stopColor={mid}/><stop offset="1" stopColor={deep}/>
      </linearGradient>
      <linearGradient id={id+'-rim'} x2=".24" y2="1">
        <stop stopColor={mid}/><stop offset=".28" stopColor="#fff"/><stop offset=".66" stopColor={light}/><stop offset="1" stopColor={deep}/>
      </linearGradient>
      <radialGradient id={id+'-halo'}>
        <stop stopColor={mid} stopOpacity=".46"/><stop offset="1" stopColor={mid} stopOpacity="0"/>
      </radialGradient>
    </defs>
    <ellipse cx="103" cy="117" rx="82" ry="16" fill={paint('halo')}/>
    <g className="module-object">
      {id==='playground' && <g transform="rotate(-10 104 68)">
        {[13,6,0].map((x,i)=><g key={x} transform={'translate('+x+' '+x/3+')'}>
          <rect x="50" y="24" width="103" height="86" rx="25" fill={i===0?solid:glass} stroke={rim} strokeWidth="2"/>
          {i===2&&<>
            <path d="M54 58V48Q54 28 75 28H127Q146 28 149 46L54 79Z" fill="#fff" opacity=".23"/>
            <path d="M91 49Q87 47 87 52V86Q87 92 93 89L124 72Q129 69 124 66Z" fill={deep} opacity=".54"/>
            <path d="M90 45Q85 43 85 49V82Q85 88 91 85L121 69Q126 66 121 63Z" fill="white" stroke={light} strokeWidth="1.8"/>
          </>}
        </g>)}
        {[10,20,38,25,14].map((h,i)=><path key={i} d={'M'+(15+i*7)+' '+(68-h/2)+'v'+h+' M'+(172+i*7)+' '+(68-h/2)+'v'+h} stroke={solid} strokeWidth="4" strokeLinecap="round"/>)}
      </g>}
      {id==='memory' && <>
        {[39,20,0].map((shift,i)=><g key={shift} transform={'translate(0 '+shift+')'}>
          <path d="M40 49L101 20Q105 18 110 20L169 48V54Q169 57 162 60L112 84Q104 88 96 84L47 60Q40 57 40 54Z" fill={solid}/>
          <path d="M44 45L96 19Q104 15 112 19L164 45Q173 49 164 54L112 79Q104 83 96 79L44 54Q35 49 44 45Z" fill={glass} stroke={rim} strokeWidth="2"/>
          {i===2&&<g fill="white" stroke="white">
            <path d="M73 50L98 35L136 50L107 62L73 50M98 35L107 62" fill="none" strokeWidth="2"/>
            {[[73,50],[98,35],[136,50],[107,62]].map(([x,y])=><ellipse key={x} cx={x} cy={y} rx="6" ry="4"/>)}
          </g>}
        </g>)}
      </>}
      {id==='scenarios' && <>
        {[-18,15,0].map((a,i)=><g key={a} transform={'rotate('+a+' 104 114) translate(0 '+(i*7-8)+')'}>
          <rect x="57" y="34" width="94" height="74" rx="14" fill={solid} stroke={deep}/>
          <rect x="55" y="30" width="94" height="74" rx="14" fill={glass} stroke={rim} strokeWidth="2"/>
          <path d="M60 84L86 61L112 82L128 69L144 81V92Q144 99 135 99H70Q60 99 60 90Z" fill="white" opacity={i===2?'.93':'.48'}/>
          <circle cx="118" cy="51" r="8" fill="white"/>
        </g>)}
      </>}
      {id==='devices' && <g transform="rotate(-8 104 68)">
        <path d="M33 63L84 30Q90 26 97 30L116 39M156 69L186 46Q191 42 185 39L161 32" stroke={deep} strokeWidth="10" strokeLinecap="round"/>
        <path d="M33 61L84 28Q90 24 97 28L116 37M156 67L186 44Q191 40 185 37L161 30" stroke={solid} strokeWidth="9" strokeLinecap="round"/>
        <path d="M25 54Q52 47 83 59L95 62Q120 58 163 70L161 84L156 86Q148 119 117 108Q103 103 96 80Q92 70 84 76Q77 101 53 94Q34 90 31 69L25 66Z" fill={glass} stroke={solid} strokeWidth="5"/>
        <path d="M26 56Q54 48 82 60L95 63Q122 60 163 72" stroke="white" strokeWidth="2.3"/>
        <path d="M49 83L65 64M60 85L71 72M118 98L137 76M131 98L142 85" stroke="#fff" strokeLinecap="round" strokeWidth="4" opacity=".77"/>
        <circle cx="36" cy="62" r="5" fill={deep} stroke={light} strokeWidth="2"/>
        <circle cx="35" cy="61" r="1.8" fill="white"/>
      </g>}
    </g>
  </svg>
}
