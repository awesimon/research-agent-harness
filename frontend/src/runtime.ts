import { appStore, showToast } from './store'
import type { HarnessEvent, HealthInfo, SessionSummary } from './types'

let source: EventSource | null = null
let openToken = 0

async function json<T>(response: Response): Promise<T> {
  if (!response.ok) {
    const body = await response.json().catch(() => ({})) as { detail?: string }
    throw new Error(body.detail || `HTTP ${response.status}`)
  }
  return response.json() as Promise<T>
}

export async function loadHealth(): Promise<void> {
  try {
    const health = await json<HealthInfo>(await fetch('/api/health'))
    appStore.setState({ health })
  } catch {
    appStore.setState({ health: null })
  }
}

export async function loadSessions(): Promise<SessionSummary[]> {
  const { userId } = appStore.getState()
  try {
    const sessions = await json<SessionSummary[]>(
      await fetch(`/api/sessions?user_id=${encodeURIComponent(userId)}`),
    )
    const currentId = appStore.getState().sessionId
    const current = sessions.find(session => session.session_id === currentId)
    appStore.setState({
      sessions,
      ...(current?.title ? { sessionTitle: current.title } : {}),
    })
    return sessions
  } catch (error) {
    showToast(`历史会话加载失败：${error instanceof Error ? error.message : String(error)}`)
    return []
  }
}

function connectStream(sessionId: string, after: number): void {
  source?.close()
  const { userId } = appStore.getState()
  source = new EventSource(
    `/api/sessions/${encodeURIComponent(sessionId)}/stream?user_id=${encodeURIComponent(userId)}&after=${after}`,
  )
  appStore.setState({ connectionText: '正在连接', connectionKind: 'idle' })
  source.onopen = () => {
    if (appStore.getState().sessionId === sessionId) {
      appStore.setState({ connectionText: '实时同步', connectionKind: 'live' })
    }
  }
  source.addEventListener('event', message => {
    try {
      const event = JSON.parse(message.data) as HarnessEvent
      appStore.getState().appendEvent(event)
      if (event.type === 'run_completed') void loadSessions()
    } catch (error) {
      console.error('Invalid stream event', error)
    }
  })
  source.onerror = () => {
    if (appStore.getState().sessionId === sessionId) {
      appStore.setState({ connectionText: '连接中断，自动重连…', connectionKind: 'reconnecting' })
    }
  }
}

export async function openSession(sessionId: string): Promise<void> {
  const token = ++openToken
  source?.close()
  source = null
  const state = appStore.getState()
  localStorage.setItem('rag-harness-session', sessionId)
  const summary = state.sessions.find(item => item.session_id === sessionId)
  appStore.setState({
    sessionId,
    sessionTitle: summary?.title || '研究会话',
    connectionText: '恢复历史…',
    connectionKind: 'idle',
    activeView: 'chat',
  })
  appStore.getState().resetProjection()
  try {
    while (true) {
      const current = appStore.getState()
      const response = await fetch(
        `/api/sessions/${encodeURIComponent(sessionId)}/events?user_id=${encodeURIComponent(current.userId)}&after=${current.lastSeq}&limit=1000`,
      )
      const events = await json<HarnessEvent[]>(response)
      if (token !== openToken) return
      for (const event of events) appStore.getState().appendEvent(event)
      if (events.length < 1000) break
    }
    if (token !== openToken) return
    connectStream(sessionId, appStore.getState().lastSeq)
  } catch (error) {
    if (token !== openToken) return
    appStore.setState({ connectionText: '恢复失败', connectionKind: 'error' })
    showToast(`会话恢复失败：${error instanceof Error ? error.message : String(error)}`)
  }
}

export function newSession(): void {
  ++openToken
  source?.close()
  source = null
  localStorage.removeItem('rag-harness-session')
  appStore.getState().resetProjection()
  appStore.setState({
    sessionId: null,
    sessionTitle: '新研究',
    connectionText: '等待问题',
    connectionKind: 'idle',
    activeView: 'chat',
    sidebarOpen: false,
  })
}

export interface SendOptions {
  requireSources: boolean
  retrievalMode: 'auto' | 'always' | 'never'
  responseMode: 'research' | 'concise'
}

export async function sendMessage(message: string, options: SendOptions): Promise<void> {
  const state = appStore.getState()
  appStore.setState({ sending: true, connectionText: '提交任务…', connectionKind: 'idle' })
  try {
    const started = await json<{ session_id: string }>(await fetch('/api/runs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        message,
        user_id: state.userId,
        session_id: state.sessionId,
        require_sources: options.requireSources,
        retrieval_mode: options.retrievalMode,
        response_mode: options.responseMode,
      }),
    }))
    if (state.sessionId !== started.session_id) {
      appStore.setState({ sessionId: started.session_id })
      localStorage.setItem('rag-harness-session', started.session_id)
      await loadSessions()
      await openSession(started.session_id)
    } else if (!source) {
      connectStream(started.session_id, appStore.getState().lastSeq)
    }
  } catch (error) {
    appStore.setState({ connectionText: '请求失败', connectionKind: 'error' })
    showToast(`请求失败：${error instanceof Error ? error.message : String(error)}`)
    throw error
  } finally {
    appStore.setState({ sending: false })
  }
}

export async function cancelRun(runId: string): Promise<void> {
  const { userId } = appStore.getState()
  try {
    await json(await fetch(
      `/api/runs/${encodeURIComponent(runId)}?user_id=${encodeURIComponent(userId)}`,
      { method: 'DELETE' },
    ))
    appStore.setState({ connectionText: '正在停止…', connectionKind: 'idle' })
  } catch (error) {
    showToast(`停止失败：${error instanceof Error ? error.message : String(error)}`)
  }
}

export async function bootstrap(): Promise<void> {
  await Promise.all([loadHealth(), loadSessions()])
  const sessionId = appStore.getState().sessionId
  if (sessionId) await openSession(sessionId)
  else appStore.setState({ connectionText: '等待问题', connectionKind: 'idle' })
}

export function closeRuntime(): void {
  source?.close()
  source = null
}
