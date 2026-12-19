import { lazy } from 'react'

export default {
  id: 'prostream_duplex',
  transport: 'duplex_ws',
  Workspace: lazy(() => import('./Workspace.jsx')),
  sources: {
    sample: { en: 'Sample video', zh: '演示视频' },
    file: { en: 'Local video', zh: '本地视频' },
    camera: { en: 'Live camera', zh: '实时摄像头' },
    screen: { en: 'Share screen', zh: '共享屏幕' },
  },
}
