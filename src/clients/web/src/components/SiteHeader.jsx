import { useState } from 'react'
import { Github, Languages, Menu, X } from 'lucide-react'
import { useLanguage } from '../i18n.jsx'
import BrandWordmark from './BrandWordmark.jsx'
import ThemeToggle from './ThemeToggle.jsx'
import FontSizeToggle from './FontSizeToggle.jsx'
import { AdminModeButton } from './AdminMode.jsx'
import '../styles/site.css'

export const repository = 'https://github.com/zjunlp/LightMem-Ego'
export const modules = [
  ['playground', 'Playground', '实验台'],
  ['memory', 'Memory Studio', '记忆工作室'],
  ['scenarios', 'Scenarios', '场景库'],
  ['devices', 'Devices', '设备']
]
const pages = [['home', 'Home', '首页'], ...modules]

export default function SiteHeader({ route, setLanguage, standalone = false }) {
  const { language, t } = useLanguage()
  const [open, setOpen] = useState(false)
  const active = ['session', 'collect'].includes(route) ? 'playground' : route
  const zh = language === 'zh'
  const prefix = standalone ? '/' : ''
  return <header className="site-header" onKeyDown={e => { if (e.key === 'Escape') setOpen(false) }}>
    <div className="site-bar">
      <a className="site-brand" aria-label="LightMem-Ego" href={prefix + '#/home'} onClick={() => setOpen(false)}>
        <svg width="41" height="32" viewBox="0 0 50 36" fill="none" aria-hidden="true">
          <defs><linearGradient id="brand" x2="1" y2=".2"><stop stopColor="#04bcbc"/><stop offset=".53" stopColor="#2374ee"/><stop offset="1" stopColor="#8e5af5"/></linearGradient></defs>
          <g transform="rotate(-15 25 18)" stroke="url(#brand)" strokeWidth="5.3" strokeLinecap="round">
            <path d="M20 23C11 34 3 26 3 18S13 3 22 14L28 22C37 33 47 26 47 18S39 2 30 13"/>
          </g>
        </svg>
        <BrandWordmark />
      </a>
      <nav className={'site-nav' + (open ? ' is-open' : '')} aria-label={t('Main navigation')}>
        {pages.map(([id, en, cn]) => <a key={id} aria-current={active === id ? 'page' : undefined}
          href={standalone && id === 'memory' ? '/memories/' : prefix + '#/' + id}
          onClick={() => setOpen(false)}>{zh ? cn : en}</a>)}
      </nav>
      <div className="site-tools">
        <a href={repository} target="_blank" rel="noreferrer" aria-label="GitHub"><Github size={19}/></a>
        <button type="button" aria-label={t('Switch language')} onClick={() => setLanguage(zh ? 'en' : 'zh')}>
          <Languages size={17}/>{zh ? 'EN' : '中文'}
        </button>
        <FontSizeToggle />
        <ThemeToggle />
        {['memory', 'collect', 'session', 'playground'].includes(route) && <AdminModeButton />}
        <button type="button" className="site-menu" aria-expanded={open} aria-label={zh ? '导航菜单' : 'Menu'}
          onClick={() => setOpen(!open)}>{open ? <X/> : <Menu/>}</button>
      </div>
    </div>
  </header>
}
