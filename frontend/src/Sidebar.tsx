import { useMemo, useState } from 'react'
import {
  IconNewChatOutline16,
  IconPanelLeftOutline16,
  IconSearchOutline16,
} from '@deepseek-ai/dsh-client-ui-primitives'
import clsx from 'clsx'
import { useStore } from 'zustand'
import css from './App.module.css'
import { newSession, openSession } from './runtime'
import { appStore, toggleSidebarCollapsed } from './store'

function formatTime(value: string): string {
  return new Intl.DateTimeFormat('zh-CN', {
    month: 'numeric', day: 'numeric', hour: '2-digit', minute: '2-digit',
  }).format(new Date(value))
}

export function Sidebar() {
  const sessions = useStore(appStore, state => state.sessions)
  const sessionId = useStore(appStore, state => state.sessionId)
  const userId = useStore(appStore, state => state.userId)
  const open = useStore(appStore, state => state.sidebarOpen)
  const collapsedPreference = useStore(appStore, state => state.sidebarCollapsed)
  const narrow = useStore(appStore, state => state.sidebarNarrow)
  const collapsed = collapsedPreference || (narrow && !open)
  const [query, setQuery] = useState('')
  const groups = useMemo(() => {
    const needle = query.trim().toLocaleLowerCase()
    const visible = sessions.filter(session => !needle
      || (session.title || '未命名研究').toLocaleLowerCase().includes(needle))
    const now = Date.now()
    const day = 86_400_000
    return [
      { label: '今天', items: visible.filter(item => now - new Date(item.updated_at).getTime() < day) },
      { label: '最近 7 天', items: visible.filter(item => {
        const age = now - new Date(item.updated_at).getTime()
        return age >= day && age < day * 7
      }) },
      { label: '更早', items: visible.filter(item => now - new Date(item.updated_at).getTime() >= day * 7) },
    ].filter(group => group.items.length > 0)
  }, [query, sessions])

  return (
    <aside className={clsx(css.sidebar, open && css.sidebarOpen)} aria-label="会话列表">
      <div className={css.brand}>
        <div className={css.brandMark} aria-hidden="true"><span>◇</span></div>
        <div className={css.brandText}>
          <strong>Research Harness</strong>
        </div>
        <button className={css.sidebarCollapse} type="button" onClick={() => {
          if (narrow) appStore.setState(state => ({ sidebarOpen: !state.sidebarOpen }))
          else toggleSidebarCollapsed()
        }} aria-label={collapsed ? '展开侧栏' : '收起侧栏'}>
          <IconPanelLeftOutline16 />
        </button>
      </div>
      <button type="button" className={css.newButton} onClick={newSession} title="新建研究">
        <IconNewChatOutline16 /> 新建研究
      </button>
      <label className={css.sidebarSearch}>
        <IconSearchOutline16 size={14} />
        <input value={query} onChange={event => { setQuery(event.target.value) }} placeholder="搜索会话" />
      </label>
      <nav className={css.sessions}>
        {groups.map(group => (
          <section className={css.sessionGroup} key={group.label}>
            <div className={css.sidebarLabel}>{group.label}</div>
            {group.items.map(session => (
              <button
                key={session.session_id}
                type="button"
                title={session.title || '未命名研究'}
                className={clsx(css.session, session.session_id === sessionId && css.sessionActive)}
                onClick={() => {
                  appStore.setState({ sidebarOpen: false })
                  void openSession(session.session_id)
                }}
              >
                <span className={css.sessionGlyph} aria-hidden="true" data-active={session.session_id === sessionId || undefined} />
                <span className={css.sessionCopy}>
                  <strong>{session.title || '未命名研究'}</strong>
                  <small>{formatTime(session.updated_at)}</small>
                </span>
              </button>
            ))}
          </section>
        ))}
        {!collapsed && sessions.length > 0 && groups.length === 0 && <div className={css.sidebarEmpty}>没有匹配的会话</div>}
      </nav>
      <div className={css.workspaceCard}>
        <div className={css.workspaceRow}>
          <div className={css.workspaceAvatar} aria-hidden="true">●</div>
          <div className={css.workspaceMeta}>
            <strong>本地工作区</strong>
            <span>{userId.slice(0, 20)}</span>
          </div>
        </div>
      </div>
    </aside>
  )
}
