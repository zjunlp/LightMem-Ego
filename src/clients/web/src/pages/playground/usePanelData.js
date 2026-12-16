import { useCallback, useEffect, useRef, useState } from 'react'
import { fetchStreamMetrics, listSessionMemories, listSessionTasks } from '../../api/platformApi.js'

const readers = {
  memory: async (sid, options) => (await listSessionMemories(sid, options)).memories || [],
  tasks: async (sid, options) => (await listSessionTasks(sid, options)).tasks || [],
  events: async (sid, options) => (await fetchStreamMetrics(sid, options)).runtime?.metrics,
}

function resourceFor(tab, caps) {
  if (tab === 'chat') return null
  if (tab === 'tasks') return caps.supports_tasks ? 'tasks' : null
  if (tab === 'events') return 'events'
  // Domain panels can consume the same memory prop as the memory tab.
  return caps.supports_memory_read ? 'memory' : null
}

// The SSE subscription survives tab switches. Only the visible panel owns
// a request, with at most one trailing refresh while a request is in flight.
export function usePanelData(sid, tab, caps, onError) {
  const resource = resourceFor(tab, caps)
  const [result, setResult] = useState(null)
  const active = useRef(null)

  useEffect(() => {
    if (!sid || !resource) return
    const controller = new AbortController()
    const { signal } = controller
    let timer, pending, dirty = false

    function refresh() {
      if (signal.aborted) return
      clearTimeout(timer)
      timer = null
      dirty = true
      if (!pending) {
        pending = (async () => {
          while (dirty && !signal.aborted) {
            dirty = false
            try {
              const data = await readers[resource](sid, { signal })
              if (!signal.aborted) setResult({ sid, resource, data })
            } catch (error) {
              if (!signal.aborted && resource !== 'events') onError(error.message)
            }
          }
          pending = null
        })()
      }
      return pending
    }

    function invalidate(type) {
      if (resource === 'memory' && type !== 'memory.updated') return
      if (resource === 'tasks' && !['task.updated', 'agent.proactive_alert'].includes(type)) return
      timer ??= setTimeout(refresh, 300)
    }

    active.current = { sid, refresh, invalidate }
    refresh()
    return () => {
      clearTimeout(timer)
      controller.abort()
      active.current = null
    }
  }, [sid, resource, onError])

  const refresh = useCallback(id => {
    if (active.current?.sid === id) return active.current?.refresh()
  }, [])
  const invalidate = useCallback((id, type) => {
    if (active.current?.sid === id) active.current?.invalidate(type)
  }, [])
  const data = result?.sid === sid && result?.resource === resource ? result.data : null
  return {
    refresh, invalidate,
    tasks: resource === 'tasks' && data || [],
    memories: resource === 'memory' && data || [],
    metrics: resource === 'events' ? data : null,
  }
}
