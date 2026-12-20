import { useEffect, useState } from 'react'
import { Icon, type SymbolName } from './Icon'

const sections: [SymbolName, string, string?][] = [
  ['overview', 'Overview', 'overview'],
  ['pulse', 'Incident Analysis', 'analysis'],
  ['incidents', 'Incidents', 'incidents'],
  ['sensor', 'Sensors', 'sensors'],
  ['cube', 'Models', 'models'],
  ['report', 'Reports'],
]

export function Sidebar() {
  const [open, setOpen] = useState(false)
  const [active, setActive] = useState('overview')
  useEffect(() => {
    const targets = ['overview', 'sensors', 'analysis', 'models', 'incidents']
    function update() {
      const atBottom = window.innerHeight + window.scrollY >= document.body.scrollHeight - 2
      const current = targets.filter(id => (document.getElementById(id)?.getBoundingClientRect().top ?? Infinity) <= 95)
      setActive(atBottom ? 'incidents' : (current.at(-1) ?? 'overview'))
    }
    update()
    window.addEventListener('scroll', update, { passive: true })
    return () => window.removeEventListener('scroll', update)
  }, [])
  return <aside className="rail" onKeyDown={e => { if (e.key === 'Escape') setOpen(false) }}>
    <div className="brand">
      <img src="/favicon.svg" width="34" alt="" /> Energy &amp; Safety
      <button className="menu" aria-label="Toggle navigation" aria-expanded={open}
        aria-controls="navigation" onClick={() => setOpen(!open)}><Icon name="menu" /></button>
    </div>
    <nav id="navigation" aria-label="Main" className={open ? 'open' : ''}>
      <small>Workspace</small>
      {sections.map(([icon, label, target]) => target ?
        <a key={icon} href={'#' + target} aria-current={active === target ? 'location' : undefined}
          onClick={() => setOpen(false)}><Icon name={icon} />{label}</a> :
        <button key={icon} disabled><Icon name={icon} />{label}</button>)}
      <div className="landscape" aria-hidden="true" />
      <button className="settings" disabled><Icon name="settings" />Settings</button>
    </nav>
  </aside>
}
