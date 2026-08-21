import { useEffect, type KeyboardEvent } from 'react'
import {
  IconDarkOutline16,
  IconFollowsystemOutline16,
  IconLightOutline16,
  IconPanelLeftOutline16,
  StateDot,
} from '@deepseek-ai/dsh-client-ui-primitives'
import clsx from 'clsx'
import { useStore } from 'zustand'
import css from './App.module.css'
import { AppFrame } from './AppFrame'
import { Conversation } from './Conversation'
import { DetailsPanel } from './DetailsPanel'
import { bootstrap, closeRuntime } from './runtime'
import { Sidebar } from './Sidebar'
import { appStore, setThemeMode, toggleSidebarCollapsed } from './store'
import { Trajectory } from './Trajectory'
import type { ThemeMode, ViewName } from './types'

const TABS: readonly { id: ViewName; label: string }[] = [
  { id: 'chat', label: '对话' },
  { id: 'trajectory', label: '轨迹' },
]

export function App() {
  const title = useStore(appStore, state => state.sessionTitle)
  const connectionText = useStore(appStore, state => state.connectionText)
  const connectionKind = useStore(appStore, state => state.connectionKind)
  const activeView = useStore(appStore, state => state.activeView)
  const health = useStore(appStore, state => state.health)
  const toast = useStore(appStore, state => state.toast)
  const themeMode = useStore(appStore, state => state.themeMode)
  const sidebarNarrow = useStore(appStore, state => state.sidebarNarrow)

  useEffect(() => {
    void bootstrap()
    return closeRuntime
  }, [])

  useEffect(() => {
    const media = window.matchMedia('(prefers-color-scheme: dark)')
    const apply = () => {
      document.documentElement.dataset.theme = themeMode === 'system'
        ? media.matches ? 'dark' : 'light'
        : themeMode
    }
    apply()
    media.addEventListener('change', apply)
    return () => { media.removeEventListener('change', apply) }
  }, [themeMode])

  const activate = (view: ViewName) => { appStore.setState({ activeView: view }) }
  const navigateTabs = (event: KeyboardEvent<HTMLButtonElement>, current: number) => {
    if (!['ArrowLeft', 'ArrowRight'].includes(event.key)) return
    event.preventDefault()
    const offset = event.key === 'ArrowRight' ? 1 : -1
    const next = TABS[(current + offset + TABS.length) % TABS.length]
    if (!next) return
    activate(next.id)
    document.getElementById(`${next.id}-tab`)?.focus()
  }

  const cycleTheme = () => {
    const order: ThemeMode[] = ['system', 'light', 'dark']
    setThemeMode(order[(order.indexOf(themeMode) + 1) % order.length] ?? 'system')
  }
  const themeIcon = themeMode === 'dark'
    ? <IconDarkOutline16 />
    : themeMode === 'light' ? <IconLightOutline16 /> : <IconFollowsystemOutline16 />

  const center = (
    <main className={css.main}>
        <header className={css.topbar}>
          <div className={css.titleRow}>
            <button
              type="button"
              className={css.sidebarToggle}
              aria-label="切换会话侧栏"
              onClick={() => {
                if (sidebarNarrow) appStore.setState(state => ({ sidebarOpen: !state.sidebarOpen }))
                else toggleSidebarCollapsed()
              }}
            >
              <IconPanelLeftOutline16 />
            </button>
            <div className={css.titleCluster}>
              <strong>{title}</strong>
              <span className={css.connection} data-kind={connectionKind}>{connectionText}</span>
            </div>
            <div className={css.topActions}>
              <button className={css.iconButton} type="button" onClick={cycleTheme} title={`主题：${themeMode}`} aria-label="切换主题">
                {themeIcon}
              </button>
              <span className={css.health} title={health ? `${health.tool_count} tools · ${health.skill_count} skills` : '服务不可用'}>
                <StateDot state={health?.llm_configured ? 'done' : 'error'} />
                {health?.llm_configured ? health.model : '服务不可用'}
              </span>
            </div>
          </div>
          <div className={css.tabs} role="tablist" aria-label="会话视图">
            {TABS.map((tab, index) => (
              <button
                id={`${tab.id}-tab`}
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={activeView === tab.id}
                aria-controls={`${tab.id}-panel`}
                tabIndex={activeView === tab.id ? 0 : -1}
                className={clsx(css.tab, activeView === tab.id && css.tabActive)}
                onClick={() => { activate(tab.id) }}
                onKeyDown={event => { navigateTabs(event, index) }}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </header>
        <div
          id={`${activeView}-panel`}
          className={css.view}
          role="tabpanel"
          aria-labelledby={`${activeView}-tab`}
        >
          {activeView === 'chat' ? <Conversation /> : <Trajectory />}
        </div>
      </main>
  )

  return (
    <>
      <AppFrame sidebar={<Sidebar />} center={center} details={<DetailsPanel />} />
      {toast && <div className={css.toast} role="status">{toast}</div>}
    </>
  )
}
