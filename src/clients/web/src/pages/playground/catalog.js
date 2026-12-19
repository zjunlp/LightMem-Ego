export function modelsFor(registry, harness) {
  if (!harness) return []
  const providers = harness.metadata?.providers || ['openai_compatible','mock','qwen_vl']
  const allowed = harness.metadata?.model_ids
  return (registry?.models || []).filter(m => !allowed || allowed.includes(m.id) || (!harness.metadata?.full_duplex && m.metadata?.planned))
    .filter(m => isStreaming(harness)
    ? m.native_streaming && (m.metadata?.planned || providers.includes(m.provider))
    : !m.metadata?.planned && providers.includes(m.provider))
}

export function preferred(registry, h, id) {
  const choices = modelsFor(registry,h)
  const ready = choices.filter(m=>m.available)
  return (ready.find(m => m.id === id) || ready.find(m => m.id === h.default_model) ||
    ready[0] || choices[0])?.id || ''
}

export function modelLabel(model,zh) {
  if (!model) return zh?'暂无模型':'No models'
  if (model.provider === 'qwen_vl') return model.name.replace('Local', zh?'本地':'Local')
  if (model.available) return model.name
  const status = model.metadata?.planned ? (zh?'计划接入':'Planned') :
    (zh?'尚未启用':'Unavailable')
  return model.name + ' · ' + status
}

export function isStreaming(harness) {
  return harness?.metadata?.native_streaming ?? (harness?.id === 'api_stream')
}

const sources = [
  ['sample', 'Sample video', '演示视频'],
  ['camera', 'Live camera', '实时摄像头'],
  ['file', 'Local video or image', '本地视频或图片'],
  ['text', 'Text observations', '文字观测'],
  ['glasses', 'External device · Rokid', '外接设备 · Rokid'],
  ['cockpit', 'Cockpit · simulation', '智能座舱 · 模拟'],
  ['chunks', 'MP4 chunks', 'MP4 分块'],
]

export function transportFor(id, plugin) {
  if (plugin?.transport) return plugin.transport
  if (plugin?.inputs?.[id]) return id
  return ({ text: 'text_events', chunks: 'video_chunks' })[id] || 'http_frame_audio'
}

export function sourcesFor(harness, plugin, language) {
  const custom = plugin?.sources || (plugin?.InputPanel && plugin.inputs)
  const items = custom
    ? Object.entries(custom).map(([id, labels]) => [id, labels[language] || id])
    : sources.map(([id, en, zh]) => [id, language === 'zh' ? zh : en])
  return items.filter(([id]) => !harness?.supported_transports ||
    harness.supported_transports.includes(transportFor(id, plugin)))
}
