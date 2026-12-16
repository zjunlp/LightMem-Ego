const DEFAULT_API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '/api'

export function getRuntimeApiBaseUrl() {
  return String(DEFAULT_API_BASE_URL).replace(/\/+$/, '')
}

export function buildPlatformUrl(path, baseUrl) {
  const base = (baseUrl || getRuntimeApiBaseUrl()).replace(/\/+$/, '')
  const suffix = String(path || '').startsWith('/') ? path : `/${path}`
  // Only the public build uses the isolated HTTPS visitor namespace.
  const visitor = import.meta.env.VITE_PUBLIC_PLAYGROUND === '1' && base === '/api'
    && /^\/v2\/sessions(?:[/?]|$)/.test(suffix)
  return `${base}${visitor ? '/play' : ''}${suffix}`
}

async function requestJson(path, options = {}) {
  const response = await fetch(buildPlatformUrl(path, options.baseUrl), {
    method: options.method || 'GET',
    headers: {
      'Content-Type': 'application/json',
      ...(options.headers || {})
    },
    body: options.body === undefined ? undefined : JSON.stringify(options.body),
    signal: options.signal
  })
  const text = await response.text()
  let data = {}
  if (text) {
    try {
      data = JSON.parse(text)
    } catch {
      data = { message: text }
    }
  }
  if (!response.ok) {
    const detail = data?.detail
    const msg =
      (typeof detail === 'object' ? detail?.message || detail?.reason : detail)
      || data?.message
      || `${response.status} ${response.statusText}`
    const err = new Error(msg)
    err.status = response.status
    err.data = data
    throw err
  }
  return data
}

export async function fetchPlatformHealth(options = {}) {
  return requestJson('/v2/health', options)
}

export async function fetchPlatformCapabilities(options = {}) {
  return requestJson('/v2/capabilities', options)
}

export async function checkCompatibility(payload, options = {}) {
  return requestJson('/v2/models/check', { ...options, method: 'POST', body: payload })
}

export async function createPlatformSession(payload, options = {}) {
  return requestJson('/v2/sessions', { ...options, method: 'POST', body: payload })
}

export async function listPlatformSessions(options = {}) {
  return requestJson('/v2/sessions', options)
}

export async function getPlatformSession(sessionId, options = {}) {
  return requestJson(`/v2/sessions/${encodeURIComponent(sessionId)}`, options)
}

export async function stopPlatformSession(sessionId, options = {}) {
  return requestJson(`/v2/sessions/${encodeURIComponent(sessionId)}/stop`, { ...options, method: 'POST' })
}

export async function deletePlatformSession(sessionId, options = {}) {
  return requestJson(`/v2/sessions/${encodeURIComponent(sessionId)}`, { ...options, method: 'DELETE' })
}

export async function ingestTextObservation(sessionId, payload, options = {}) {
  return requestJson(`/v2/sessions/${encodeURIComponent(sessionId)}/text`, {
    ...options,
    method: 'POST',
    body: payload
  })
}

export async function ingestFrameObservation(sessionId, fileOrBlob, meta = {}, options = {}) {
  const form = new FormData()
  form.append('frame', fileOrBlob, meta.filename || 'frame.jpg')
  form.append('sequence_id', String(meta.sequenceId ?? 0))
  form.append('source_id', meta.sourceId || 'web_camera')
  form.append('stream_id', meta.streamId || 'camera/ego')
  if (meta.sourceTimestampNs !== undefined) {
    form.append('source_timestamp_ns', String(meta.sourceTimestampNs))
  }
  if (meta.caption) {
    form.append('caption', meta.caption)
  }
  const response = await fetch(
    buildPlatformUrl(`/v2/sessions/${encodeURIComponent(sessionId)}/frames`, options.baseUrl),
    { method: 'POST', body: form, signal: options.signal }
  )
  const data = await response.json().catch(() => ({}))
  if (!response.ok) {
    throw new Error(data?.detail?.reason || data?.detail || `${response.status} ${response.statusText}`)
  }
  return data
}

export async function queryPlatformSession(sessionId, payload, options = {}) {
  return requestJson(`/v2/sessions/${encodeURIComponent(sessionId)}/query`, {
    ...options,
    method: 'POST',
    body: payload
  })
}

export async function triggerProactiveTick(sessionId, hint = '', options = {}) {
  return requestJson(`/v2/sessions/${encodeURIComponent(sessionId)}/proactive/tick`, {
    ...options,
    method: 'POST',
    body: { hint }
  })
}

export async function listSessionMemories(sessionId, options = {}) {
  return requestJson(`/v2/sessions/${encodeURIComponent(sessionId)}/memories`, options)
}

export async function updateSessionMemory(sessionId, memoryId, content, options = {}) {
  return requestJson(
    `/v2/sessions/${encodeURIComponent(sessionId)}/memories/${encodeURIComponent(memoryId)}`,
    { ...options, method: 'PUT', body: { content } }
  )
}

export async function deleteSessionMemory(sessionId, memoryId, options = {}) {
  return requestJson(
    `/v2/sessions/${encodeURIComponent(sessionId)}/memories/${encodeURIComponent(memoryId)}`,
    { ...options, method: 'DELETE' }
  )
}

export async function listSessionTasks(sessionId, options = {}) {
  return requestJson(`/v2/sessions/${encodeURIComponent(sessionId)}/tasks`, options)
}

export async function createSessionTask(sessionId, payload, options = {}) {
  return requestJson(`/v2/sessions/${encodeURIComponent(sessionId)}/tasks`, {
    ...options,
    method: 'POST',
    body: payload
  })
}

export async function cancelSessionTask(sessionId, taskId, options = {}) {
  return requestJson(
    `/v2/sessions/${encodeURIComponent(sessionId)}/tasks/${encodeURIComponent(taskId)}/cancel`,
    { ...options, method: 'POST' }
  )
}

export async function listSessionEvents(sessionId, options = {}) {
  return requestJson(`/v2/sessions/${encodeURIComponent(sessionId)}/events`, options)
}

export async function fetchStreamMetrics(sessionId, options = {}) {
  return requestJson(`/v2/sessions/${encodeURIComponent(sessionId)}/stream/metrics`, options)
}

export async function listDevices(options = {}) {
  return requestJson('/v2/devices', options)
}

export async function registerDevice(payload, options = {}) {
  return requestJson('/v2/devices/register', { ...options, method: 'POST', body: payload })
}

export async function ingestAudioObservation(sessionId, file, sequenceId, signal) {
  const form = new FormData()
  form.append('audio', file, file.name)
  form.append('sequence_id', String(sequenceId))
  const response = await fetch(buildPlatformUrl(`/v2/sessions/${encodeURIComponent(sessionId)}/audio`), {
    method: 'POST', body: form, signal
  })
  const data = await response.json()
  if (!response.ok) throw new Error(data.detail?.reason || data.detail || response.statusText)
  return data
}

export async function ingestVideoChunk(sessionId, file, sequenceId) {
  const form = new FormData()
  form.append('video', file)
  form.append('sequence_id', String(sequenceId))
  const response = await fetch(buildPlatformUrl(`/v2/sessions/${encodeURIComponent(sessionId)}/chunks`), {
    method: 'POST', body: form
  })
  const data = await response.json()
  if (!response.ok) throw new Error(data.detail?.reason || data.detail || response.statusText)
  return data
}
