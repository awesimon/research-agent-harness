import { describe, expect, it } from 'vitest'
import { EMPTY_PROJECTION, foldEvent } from './projection'
import { visibleAssistantText } from './streamingText'
import type { HarnessEvent } from './types'

function event(seq: number, type: string, payload: Record<string, unknown>): HarnessEvent {
  return {
    id: `evt-${seq}`,
    seq,
    thread_id: 'session-1',
    session_id: 'session-1',
    run_id: 'run-1',
    type,
    payload,
    created_at: '2026-08-21T00:00:00Z',
  }
}

describe('event projection', () => {
  it('projects a queued prompt immediately and de-duplicates its later user event', () => {
    const result = [
      event(1, 'run_queued', { message: 'queued question' }),
      event(2, 'run_started', {}),
      event(3, 'user_message', { message: 'queued question' }),
    ].reduce(foldEvent, EMPTY_PROJECTION)

    expect(result.chat.map(item => item.kind)).toEqual(['user', 'run'])
    expect(result.chat.filter(item => item.kind === 'user')).toHaveLength(1)
    expect(result.trajectory.filter(node => node.kind === 'user')).toHaveLength(1)
    expect(result.runs['run-1']?.status).toBe('正在启动 Agent…')
  })

  it('folds deltas into semantic chat and trajectory nodes', () => {
    const events = [
      event(1, 'user_message', { message: 'hello' }),
      event(2, 'routing_decision', { route: 'direct' }),
      event(3, 'reasoning_delta', { message_id: 'msg-1', turn: 1, delta: 'think ' }),
      event(4, 'reasoning_delta', { message_id: 'msg-1', turn: 1, delta: 'more' }),
      event(5, 'assistant_delta', { message_id: 'msg-1', turn: 1, delta: 'answer' }),
      event(6, 'llm_message', { message_id: 'msg-1', turn: 1, reasoning: 'think more', content: 'answer' }),
      event(7, 'run_completed', { answer_id: 'ans-1', answer: 'answer', citations: [], turns: 1, usage: {} }),
    ]
    const result = events.reduce(foldEvent, EMPTY_PROJECTION)
    expect(result.chat.map(item => item.kind)).toEqual(['user', 'run'])
    expect(result.trajectory.map(node => node.kind)).toEqual(['user', 'reasoning', 'assistant'])
    expect(result.runs['run-1']?.answer?.answer).toBe('answer')
    expect(result.runs['run-1']?.draft).toBe('')
    expect(result.runs['run-1']?.draftStreaming).toBe(false)
  })

  it('pairs tool calls and results in both views', () => {
    const events = [
      event(1, 'user_message', { message: 'find papers' }),
      event(2, 'tool_call', { tool_call_id: 'call-1', tool: 'openalex_search', turn: 1, arguments: { query: 'rag' } }),
      event(3, 'tool_result', { tool_call_id: 'call-1', content: 'one result', evidence_ids: ['ev-1'], metadata: { duration_ms: 120 } }),
    ]
    const result = events.reduce(foldEvent, EMPTY_PROJECTION)
    expect(result.runs['run-1']?.tools[0]?.state).toBe('ok')
    const tool = result.trajectory.find(node => node.kind === 'tool')
    expect(tool?.kind === 'tool' && tool.tool.evidenceIds).toEqual(['ev-1'])
  })

  it('isolates assistant drafts by model message and settles before run completion', () => {
    const events = [
      event(1, 'assistant_delta', { message_id: 'msg-tool', turn: 1, delta: 'I will search' }),
      event(2, 'llm_message', {
        message_id: 'msg-tool',
        turn: 1,
        content: 'I will search',
        tool_calls: [{ id: 'call-1', name: 'search', arguments: {} }],
      }),
      event(3, 'assistant_delta', { message_id: 'msg-final', turn: 2, delta: 'Final' }),
      event(4, 'assistant_delta', { message_id: 'msg-final', turn: 2, delta: ' answer' }),
      event(5, 'llm_message', { message_id: 'msg-final', turn: 2, content: 'Final answer' }),
    ]
    const result = events.reduce(foldEvent, EMPTY_PROJECTION)

    expect(result.runs['run-1']?.draft).toBe('Final answer')
    expect(result.runs['run-1']?.draftMessageId).toBe('msg-final')
    expect(result.runs['run-1']?.draftStreaming).toBe(false)
  })

  it('buffers partial evidence citation markers during streaming', () => {
    expect(visibleAssistantText('Answer [[')).toBe('Answer ')
    expect(visibleAssistantText('Answer [[cit')).toBe('Answer ')
    expect(visibleAssistantText('Answer [[cite:ev_123')).toBe('Answer ')
    expect(visibleAssistantText('Answer [[cite:ev_123]] next')).toBe('Answer  next')
  })
})
