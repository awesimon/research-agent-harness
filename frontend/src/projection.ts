import { produce } from 'immer'
import type {
  CompletedAnswer, HarnessEvent, Projection, RunView, ToolView, TrajectoryNode,
} from './types'

export const EMPTY_PROJECTION: Projection = { chat: [], runs: {}, trajectory: [] }

const text = (value: unknown): string => typeof value === 'string' ? value : ''
const number = (value: unknown): number => typeof value === 'number' ? value : Number(value) || 0
const record = (value: unknown): Record<string, unknown> =>
  value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, unknown>
    : {}
const strings = (value: unknown): string[] => Array.isArray(value) ? value.map(String) : []

function answerFrom(payload: Record<string, unknown>): CompletedAnswer {
  return {
    answer_id: text(payload.answer_id),
    content: Array.isArray(payload.content) ? payload.content as CompletedAnswer['content'] : [],
    citations: Array.isArray(payload.citations) ? payload.citations as CompletedAnswer['citations'] : [],
    validation: record(payload.validation) as CompletedAnswer['validation'],
    usage: record(payload.usage) as Record<string, number>,
    turns: number(payload.turns),
  }
}

function ensureRun(draft: Projection, event: HarnessEvent): RunView {
  let run = draft.runs[event.run_id]
  if (run !== undefined) return run
  run = {
    id: event.run_id,
    status: '正在规划…',
    state: 'running',
    route: 'auto',
    currentTurn: 0,
    reasoning: '',
    reasoningMessages: [],
    draft: '',
    draftMessageId: '',
    draftStreaming: false,
    tools: [],
    createdAt: event.created_at,
  }
  draft.runs[event.run_id] = run
  if (!draft.chat.some(item => item.kind === 'run' && item.runId === event.run_id)) {
    draft.chat.push({
      key: `run:${event.run_id}`,
      kind: 'run',
      runId: event.run_id,
      seq: number(event.seq),
      createdAt: event.created_at,
    })
  }
  return run
}

function trajectoryKey(kind: string, event: HarnessEvent, identity: unknown): string {
  return `${kind}:${event.run_id}:${String(identity)}`
}

function findTrajectory<T extends TrajectoryNode['kind']>(
  draft: Projection,
  kind: T,
  key: string,
): Extract<TrajectoryNode, { kind: T }> | undefined {
  return draft.trajectory.find(node => node.kind === kind && node.key === key) as
    Extract<TrajectoryNode, { kind: T }> | undefined
}

function toolFromCall(payload: Record<string, unknown>): ToolView {
  return {
    id: text(payload.tool_call_id),
    name: text(payload.tool),
    arguments: record(payload.arguments),
    turn: number(payload.turn),
    state: 'running',
    output: '',
    evidenceIds: [],
    metadata: {},
    contentTruncated: false,
  }
}

function settleTool(tool: ToolView, payload: Record<string, unknown>): void {
  tool.state = payload.is_error ? 'error' : 'ok'
  tool.output = text(payload.content)
  tool.evidenceIds = strings(payload.evidence_ids)
  tool.metadata = record(payload.metadata)
  tool.contentTruncated = Boolean(payload.content_truncated)
}

function foldTrajectory(draft: Projection, event: HarnessEvent): void {
  const payload = event.payload
  const turn = number(payload.turn)
  const messageIdentity = text(payload.message_id) || `turn-${turn}`
  if ((event.type === 'run_queued' && payload.message) || event.type === 'user_message') {
    const key = trajectoryKey('user', event, 'input')
    if (!findTrajectory(draft, 'user', key)) {
      draft.trajectory.push({
        key, kind: 'user', runId: event.run_id, turn: 0,
        createdAt: event.created_at, text: text(payload.message),
      })
    }
    return
  }
  if (event.type === 'reasoning_delta' || (event.type === 'llm_message' && payload.reasoning)) {
    const key = trajectoryKey('reasoning', event, messageIdentity)
    let node = findTrajectory(draft, 'reasoning', key)
    if (!node) {
      node = {
        key, kind: 'reasoning', runId: event.run_id, turn,
        createdAt: event.created_at, text: '', streaming: true,
      }
      draft.trajectory.push(node)
    }
    if (event.type === 'llm_message') {
      node.text = text(payload.reasoning) || node.text
      node.streaming = false
    } else {
      node.text += text(payload.delta)
    }
  }
  if (event.type === 'assistant_delta' || (event.type === 'llm_message' && payload.content)) {
    const key = trajectoryKey('assistant', event, messageIdentity)
    let node = findTrajectory(draft, 'assistant', key)
    if (!node) {
      node = {
        key, kind: 'assistant', runId: event.run_id, turn,
        createdAt: event.created_at, text: '', streaming: true,
      }
      draft.trajectory.push(node)
    }
    if (event.type === 'llm_message') {
      node.text = text(payload.content) || node.text
      node.streaming = false
    } else {
      node.text += text(payload.delta)
    }
  }
  if (event.type === 'tool_call') {
    const call = toolFromCall(payload)
    const key = trajectoryKey('tool', event, call.id)
    if (!findTrajectory(draft, 'tool', key)) {
      draft.trajectory.push({
        key, kind: 'tool', runId: event.run_id, turn: call.turn,
        createdAt: event.created_at, tool: call,
      })
    }
  }
  if (event.type === 'tool_result' || event.type === 'skill_loaded') {
    const key = trajectoryKey('tool', event, payload.tool_call_id)
    const node = findTrajectory(draft, 'tool', key)
    if (node) settleTool(node.tool, payload)
  }
  if (event.type === 'run_completed') {
    const answer = answerFrom(payload)
    let node: Extract<TrajectoryNode, { kind: 'assistant' }> | undefined
    for (let index = draft.trajectory.length - 1; index >= 0; index -= 1) {
      const candidate = draft.trajectory[index]
      if (candidate?.kind === 'assistant' && candidate.runId === event.run_id) {
        node = candidate
        break
      }
    }
    if (!node) {
      node = {
        key: trajectoryKey('assistant', event, 'final'),
        kind: 'assistant', runId: event.run_id, turn: number(payload.turns),
        createdAt: event.created_at, text: answer.content[0]?.text ?? '', streaming: false,
      }
      draft.trajectory.push(node)
    }
    node.text = answer.content[0]?.text ?? ''
    node.answer = answer
    node.streaming = false
  }
  if (event.type === 'run_failed' || event.type === 'run_cancelled') {
    const key = trajectoryKey('status', event, event.type)
    if (!findTrajectory(draft, 'status', key)) {
      draft.trajectory.push({
        key, kind: 'status', runId: event.run_id, turn,
        createdAt: event.created_at,
        text: event.type === 'run_cancelled' ? '运行已停止' : `运行失败：${text(payload.message) || '未知错误'}`,
        error: event.type === 'run_failed',
      })
    }
  }
}

export function foldEvent(projection: Projection, event: HarnessEvent): Projection {
  return produce(projection, draft => {
    foldTrajectory(draft, event)
    const payload = event.payload
    const runId = event.run_id
    switch (event.type) {
      case 'answer_completed':
        return
      case 'run_queued': {
        const message = text(payload.message)
        // Historical queue events predate the prompt field. Defer creating
        // their run row until user_message/routing so restored chat order
        // remains User → Assistant.
        if (!message) return
        if (message && !draft.chat.some(item => item.kind === 'user' && item.runId === runId)) {
          draft.chat.push({
            key: `user:${runId}`,
            kind: 'user',
            runId,
            text: message,
            seq: number(event.seq),
            createdAt: event.created_at,
          })
        }
        const run = ensureRun(draft, event)
        run.status = '已进入队列…'
        return
      }
      case 'run_started': {
        const run = draft.runs[runId]
        if (!run) return
        run.status = '正在启动 Agent…'
        return
      }
      case 'user_message':
        if (!draft.chat.some(item => item.kind === 'user' && item.runId === runId)) {
          draft.chat.push({
            key: `user:${runId}`,
            kind: 'user',
            runId,
            text: text(payload.message),
            seq: number(event.seq),
            createdAt: event.created_at,
          })
        }
        return
      case 'routing_decision': {
        const run = ensureRun(draft, event)
        run.route = text(payload.route) || 'auto'
        run.status = run.route === 'direct'
          ? '无需检索，直接回答'
          : run.route === 'research' ? '已判断需要检索' : '正在判断是否需要检索'
        return
      }
      case 'turn_started': {
        const run = ensureRun(draft, event)
        run.currentTurn = number(payload.turn) || run.currentTurn
        run.status = payload.finalizing
          ? '正在整理最终答案…'
          : `第 ${run.currentTurn} 步 · ${payload.tools_enabled ? '正在规划…' : '正在整理答案…'}`
        if (run.reasoning && !run.reasoning.endsWith('\n\n')) run.reasoning += '\n\n'
        return
      }
      case 'reasoning_delta': {
        const run = ensureRun(draft, event)
        run.reasoning += text(payload.delta)
        const id = text(payload.message_id)
        if (id && !run.reasoningMessages.includes(id)) run.reasoningMessages.push(id)
        run.status = '模型正在思考…'
        return
      }
      case 'assistant_delta': {
        const run = ensureRun(draft, event)
        const messageId = text(payload.message_id)
        if (messageId && run.draftMessageId !== messageId) {
          run.draft = ''
          run.draftMessageId = messageId
        }
        run.draft += text(payload.delta)
        run.draftStreaming = true
        run.status = '正在生成…'
        return
      }
      case 'llm_message': {
        const run = ensureRun(draft, event)
        const reasoning = text(payload.reasoning)
        const content = text(payload.content)
        const messageId = text(payload.message_id)
        if (reasoning) run.reasoning = reasoning
        if (messageId && run.draftMessageId !== messageId) run.draft = ''
        if (messageId) run.draftMessageId = messageId
        if (content) run.draft = content
        run.draftStreaming = false
        if (Array.isArray(payload.tool_calls) && payload.tool_calls.length) {
          run.draft = ''
          run.status = `已规划 ${payload.tool_calls.length} 个工具调用…`
        }
        return
      }
      case 'tool_call': {
        const run = ensureRun(draft, event)
        const call = toolFromCall(payload)
        if (!run.tools.some(tool => tool.id === call.id)) run.tools.push(call)
        run.status = `正在调用 ${call.name}…`
        return
      }
      case 'tool_result':
      case 'skill_loaded': {
        const run = ensureRun(draft, event)
        const tool = run.tools.find(item => item.id === text(payload.tool_call_id))
        if (tool) settleTool(tool, payload)
        run.status = payload.is_error ? '工具返回错误，正在调整…' : '正在阅读证据…'
        return
      }
      case 'tool_disabled':
        ensureRun(draft, event).status = `${text(payload.tool) || '工具'} 连续失败，已切换其他策略…`
        return
      case 'citation_validation':
        ensureRun(draft, event).status = '正在校验引用…'
        return
      case 'run_completed': {
        const run = ensureRun(draft, event)
        run.draft = ''
        run.draftStreaming = false
        run.answer = answerFrom(payload)
        run.state = 'done'
        run.status = '已完成'
        return
      }
      case 'run_failed': {
        const run = ensureRun(draft, event)
        run.draftStreaming = false
        run.state = 'error'
        run.status = `运行失败：${text(payload.message) || '未知错误'}`
        return
      }
      case 'run_cancelled': {
        const run = ensureRun(draft, event)
        run.draftStreaming = false
        run.state = 'error'
        run.status = '已停止'
        return
      }
      default:
        if (runId) return
    }
  })
}
