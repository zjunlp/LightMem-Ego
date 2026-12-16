import React from 'react'
import './features/video_replay/main-nav-entry.js'
import { createRoot } from 'react-dom/client'
import App from './app/router.jsx'
import Providers from './app/providers.jsx'
import './styles/app.css'
import './styles/workspace.css'
import './styles/theme.css'
import './styles/platform.css'

import './styles/interior.css'

createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <Providers><App /></Providers>
  </React.StrictMode>
)
