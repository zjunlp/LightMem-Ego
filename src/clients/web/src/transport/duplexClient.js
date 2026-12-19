import { buildPlatformUrl } from '../api/platformApi.js'

export function mediaPacket(kind, sequence, seconds, bytes) {
  const packet = new ArrayBuffer(13 + bytes.byteLength)
  const view = new DataView(packet)
  view.setUint8(0, kind)
  view.setUint32(1, sequence)
  view.setFloat64(5, seconds)
  new Uint8Array(packet, 13).set(new Uint8Array(bytes))
  return packet
}

export function connectDuplex(id, onEvent, onClose) {
  const url = new URL(buildPlatformUrl('/v2/sessions/' + encodeURIComponent(id) + '/duplex'), location.href)
  url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:'
  const ws = new WebSocket(url)
  let sequence = 0
  let open = false
  const ready = new Promise((resolve, reject) => {
    const timeout = setTimeout(() => ws.close(), 15000)
    ws.onmessage = ({ data }) => {
      const msg = JSON.parse(data)
      if (msg.type === 'ready') {
        clearTimeout(timeout)
        open = true
        resolve(msg)
      }
      onEvent(msg)
    }
    ws.onclose = () => {
      open = false
      clearTimeout(timeout)
      reject(new Error('Duplex connection closed'))
      onClose()
    }
  })
  return {
    id, ready,
    send(type, fields = {}) {
      if (!open) return false
      ws.send(JSON.stringify({ type, ...fields, sequence: ++sequence }))
      return true
    },
    media(kind, seconds, bytes) {
      // Do not queue stale images on a slow link. PCM has extra headroom.
      if (!open || ws.bufferedAmount > (kind === 2 ? 524288 : 131072)) return false
      ws.send(mediaPacket(kind, ++sequence, seconds, bytes))
      return true
    },
    close() { open = false; ws.close() },
  }
}
