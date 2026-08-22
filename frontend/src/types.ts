export type ViewName = 'chat' | 'trajectory'
export type ConnectionKind = 'idle' | 'live' | 'reconnecting' | 'error'
export type RunState = 'running' | 'done' | 'error'
export type ThemeMode = 'system' | 'light' | 'dark'

export interface HarnessEvent {
  id: string
  seq?: number | null
  thread_id: string
  session_id?: string | null
  run_id: string
  type: string
  payload: Record<string, unknown>
  created_at: string
}

export interface SessionSummary {
  session_id: string
  user_id: string
  title?: string | null
  created_at: string
  updated_at: string
  last_event_seq: number
}

export interface HealthInfo {
  status: string
  model: string
  llm_configured: boolean
  tool_count: number
  skill_count: number
}

export interface Citation {
  id: string
  display_index: number
  claim: string
  evidence_ids: string[]
  support_summary: string
  verification_status: string
  source_title: string
  source_type: string
  locator_label?: string | null
  open_url?: string | null
  source_ids?: string[]
  start_index: number
  end_index: number
}

export interface UrlCitationAnnotation {
  type: 'url_citation'
  start_index: number
  end_index: number
  url: string
  title: string
}

export interface OutputText {
  type: 'output_text'
  text: string
  annotations: UrlCitationAnnotation[]
}

export interface Evidence {
  id: string
  source_type: string
  title: string
  uri?: string | null
  excerpt: string
  summary: string
  published_at?: string | null
  locator?: { label?: string | null }
  metadata?: Record<string, unknown>
}

export interface CitationDetail extends Citation {
  evidence: Evidence[]
}

export interface CompletedAnswer {
  answer_id: string
  content: OutputText[]
  citations: Citation[]
  validation?: { valid?: boolean; warnings?: string[] }
  usage?: Record<string, number>
  turns?: number
}

export interface ToolView {
  id: string
  name: string
  arguments: Record<string, unknown>
  turn: number
  state: 'running' | 'ok' | 'error'
  output: string
  evidenceIds: string[]
  metadata: Record<string, unknown>
  contentTruncated: boolean
}

export interface RunView {
  id: string
  status: string
  state: RunState
  route: string
  currentTurn: number
  reasoning: string
  reasoningMessages: string[]
  draft: string
  draftMessageId: string
  draftStreaming: boolean
  tools: ToolView[]
  answer?: CompletedAnswer
  createdAt: string
}

export type ChatItem =
  | { key: string; kind: 'user'; runId?: string; text: string; seq: number; createdAt: string }
  | { key: string; kind: 'run'; runId: string; seq: number; createdAt: string }

export type TrajectoryNode =
  | { key: string; kind: 'user'; runId: string; turn: number; createdAt: string; text: string }
  | { key: string; kind: 'reasoning'; runId: string; turn: number; createdAt: string; text: string; streaming: boolean }
  | { key: string; kind: 'assistant'; runId: string; turn: number; createdAt: string; text: string; streaming: boolean; answer?: CompletedAnswer }
  | { key: string; kind: 'tool'; runId: string; turn: number; createdAt: string; tool: ToolView }
  | { key: string; kind: 'status'; runId: string; turn: number; createdAt: string; text: string; error: boolean }

export interface DetailSelection {
  nodeKey: string
  source: 'chat' | 'trajectory'
}

export interface Projection {
  chat: ChatItem[]
  runs: Record<string, RunView>
  trajectory: TrajectoryNode[]
}
