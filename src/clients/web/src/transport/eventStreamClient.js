import { buildPlatformUrl, listSessionEvents } from '../api/platformApi.js'

/**
 * Session-scoped event stream client using SSE with reconnect + event_id deduplication.
 */
export function subscribeSessionEvents(sessionId, { onEvent, onStatus, baseUrl } = {}) {
  let closed = false
  let source = null
  let reconnectTimer = null
  const seenIds = new Set()

  const emit = (evt) => {
    if (!evt || !evt.event_id || seenIds.has(evt.event_id)) return
    seenIds.add(evt.event_id)
    if (seenIds.size > 1024) seenIds.delete(seenIds.values().next().value)
    onEvent?.(evt)
  }

  const connect = () => {
    if (closed) return
    const url = buildPlatformUrl(`/v2/sessions/${encodeURIComponent(sessionId)}/events/stream`, baseUrl)
    try {
      source = new EventSource(url)
      onStatus?.('connecting')
      source.onopen = () => onStatus?.('connected')
      const types = [
        'agent.response',
        'agent.response.delta',
        'agent.proactive_alert',
        'task.updated',
        'memory.updated',
        'stream.status'
      ]
      for (const eventType of types) {
        source.addEventListener(eventType, (msg) => {
          try {
            emit(JSON.parse(msg.data))
          } catch {
            // Ignore malformed SSE chunks.
          }
        })
      }
      source.onmessage = (msg) => {
        try {
          emit(JSON.parse(msg.data))
        } catch {
          // Ignore malformed SSE chunks.
        }
      }
      source.onerror = () => {
        if (closed) return
        onStatus?.('reconnecting')
        source?.close()
        source = null
        reconnectTimer = window.setTimeout(connect, 2500)
      }
    } catch {
      onStatus?.('polling')
      listSessionEvents(sessionId, { baseUrl })
        .then((res) => (res.events || []).forEach(emit))
        .catch(() => {})
    }
  }

  // Prime with persisted events immediately, then open SSE
  listSessionEvents(sessionId, { baseUrl })
    .then((res) => (res.events || []).forEach(emit))
    .catch(() => {})
  connect()

  return () => {
    closed = true
    window.clearTimeout(reconnectTimer)
    source?.close()
    source = null
  }
}
