import { produce } from 'immer'
import { createStore } from 'zustand/vanilla'
import { EMPTY_PROJECTION, foldEvent } from './projection'
import type {
  ConnectionKind, DetailSelection, HarnessEvent, HealthInfo, Projection, SessionSummary,
  ThemeMode, ViewName,
} from './types'

function stableId(prefix: string): string {
  const value = crypto.randomUUID?.() ?? `${Date.now()}_${Math.random().toString(16).slice(2)}`
  return `${prefix}_${value.replaceAll('-', '')}`
}

const storedUser = localStorage.getItem('rag-harness-user')
const userId = storedUser || stableId('usr')
localStorage.setItem('rag-harness-user', userId)

function storedNumber(key: string, fallback: number): number {
  const value = Number(localStorage.getItem(key))
  return Number.isFinite(value) && value > 0 ? value : fallback
}

function storedTheme(): ThemeMode {
  const value = localStorage.getItem('rag-harness-theme')
  return value === 'light' || value === 'dark' ? value : 'system'
}

export interface AppState {
  userId: string
  sessionId: string | null
  sessionTitle: string
  sessions: SessionSummary[]
  health: HealthInfo | null
  connectionText: string
  connectionKind: ConnectionKind
  activeView: ViewName
  sidebarOpen: boolean
  sidebarNarrow: boolean
  sidebarCollapsed: boolean
  sidebarWidth: number
  detailsWidth: number
  detailSelection: DetailSelection | null
  themeMode: ThemeMode
  sending: boolean
  toast: string | null
  lastSeq: number
  seenSeq: Record<string, true>
  projection: Projection
  setState: (patch: Partial<AppState>) => void
  appendEvent: (event: HarnessEvent) => void
  resetProjection: () => void
}

export const appStore = createStore<AppState>()((set) => ({
  userId,
  sessionId: localStorage.getItem('rag-harness-session'),
  sessionTitle: '新研究',
  sessions: [],
  health: null,
  connectionText: '正在连接',
  connectionKind: 'idle',
  activeView: 'chat',
  sidebarOpen: false,
  sidebarNarrow: window.innerWidth < 1024,
  sidebarCollapsed: localStorage.getItem('rag-harness-sidebar-collapsed') === 'true',
  sidebarWidth: storedNumber('rag-harness-sidebar-width', 280),
  detailsWidth: storedNumber('rag-harness-details-width', 360),
  detailSelection: null,
  themeMode: storedTheme(),
  sending: false,
  toast: null,
  lastSeq: 0,
  seenSeq: {},
  projection: EMPTY_PROJECTION,
  setState: patch => { set(patch) },
  appendEvent: event => {
    set(produce<AppState>(state => {
      const seq = Number(event.seq ?? 0)
      if (seq && state.seenSeq[String(seq)]) return
      if (seq) {
        state.seenSeq[String(seq)] = true
        state.lastSeq = Math.max(state.lastSeq, seq)
      }
      state.projection = foldEvent(state.projection, event)
    }))
  },
  resetProjection: () => {
    set({ lastSeq: 0, seenSeq: {}, projection: EMPTY_PROJECTION, detailSelection: null })
  },
}))

export function setSidebarWidth(width: number): void {
  const next = Math.max(264, Math.min(420, Math.round(width)))
  localStorage.setItem('rag-harness-sidebar-width', String(next))
  appStore.setState({ sidebarWidth: next })
}

export function toggleSidebarCollapsed(): void {
  const next = !appStore.getState().sidebarCollapsed
  localStorage.setItem('rag-harness-sidebar-collapsed', String(next))
  appStore.setState({ sidebarCollapsed: next })
}

export function setDetailsWidth(width: number): void {
  const next = Math.max(300, Math.min(520, Math.round(width)))
  localStorage.setItem('rag-harness-details-width', String(next))
  appStore.setState({ detailsWidth: next })
}

export function openDetails(selection: DetailSelection): void {
  appStore.setState({ detailSelection: selection })
}

export function closeDetails(): void {
  appStore.setState({ detailSelection: null })
}

export function setThemeMode(themeMode: ThemeMode): void {
  localStorage.setItem('rag-harness-theme', themeMode)
  appStore.setState({ themeMode })
}

let toastTimer: ReturnType<typeof setTimeout> | null = null

export function showToast(message: string): void {
  if (toastTimer) clearTimeout(toastTimer)
  appStore.setState({ toast: message })
  toastTimer = setTimeout(() => { appStore.setState({ toast: null }) }, 3_200)
}
