import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import {
  DisclosureRow,
  IconChevronDownOutline14,
  IconCheckOutline16,
  IconCopyOutline16,
  IconDislikeFill16,
  IconDislikeOutline16,
  IconLikeFill16,
  IconLikeOutline16,
  IconSendOutline16,
  IconStopFill16,
  IconThinkOutline14,
  StateDot,
} from '@deepseek-ai/dsh-client-ui-primitives'
import clsx from 'clsx'
import { useStore } from 'zustand'
import css from './App.module.css'
import { CitedAnswer, StreamingAnswer } from './Answer'
import { cancelRun, sendMessage } from './runtime'
import { appStore, openDetails, showToast } from './store'
import { ToolCallRow } from './ToolCallRow'
import type { RunView, TrajectoryNode } from './types'

const SUGGESTIONS = [
  ['研究 Agentic RAG 架构', '比较近年 agentic RAG 的主流架构、评测方法与局限，并给出来源'],
  ['分析 RAG 幻觉与引用', '检索并总结 RAG 幻觉检测与引用可靠性的最新研究'],
] as const

function formatClock(value: string): string {
  const date = new Date(value)
  if (Number.isNaN(date.valueOf())) return ''
  return new Intl.DateTimeFormat('zh-CN', { hour: '2-digit', minute: '2-digit', hour12: false }).format(date)
}

async function copyText(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text)
    return true
  } catch {
    return false
  }
}

function MessageActions({ text, time, feedback = false }: { text: string; time: string; feedback?: boolean }) {
  const [copied, setCopied] = useState(false)
  const [rating, setRating] = useState<'up' | 'down' | null>(null)
  const copyTimer = useRef<number | null>(null)

  useEffect(() => () => {
    if (copyTimer.current !== null) window.clearTimeout(copyTimer.current)
  }, [])

  const copy = async () => {
    if (!text || copied) return
    if (!await copyText(text)) {
      showToast('复制失败，请检查浏览器剪贴板权限。')
      return
    }
    setCopied(true)
    if (copyTimer.current !== null) window.clearTimeout(copyTimer.current)
    copyTimer.current = window.setTimeout(() => { setCopied(false) }, 1_000)
  }

  return (
    <div className={css.messageActions}>
      <button type="button" onClick={() => { void copy() }} aria-label={copied ? '已复制' : '复制'}>
        {copied ? <IconCheckOutline16 /> : <IconCopyOutline16 />}
      </button>
      {feedback && (
        <>
          <button type="button" data-active={rating === 'up' || undefined} onClick={() => { setRating(value => value === 'up' ? null : 'up') }} aria-label="有帮助">
            {rating === 'up' ? <IconLikeFill16 /> : <IconLikeOutline16 />}
          </button>
          <button type="button" data-active={rating === 'down' || undefined} onClick={() => { setRating(value => value === 'down' ? null : 'down') }} aria-label="没帮助">
            {rating === 'down' ? <IconDislikeFill16 /> : <IconDislikeOutline16 />}
          </button>
        </>
      )}
      <time>{formatClock(time)}</time>
    </div>
  )
}

function reasoningPreview(reasoning: string): string {
  const lines = reasoning.split('\n').map(line => line.trim()).filter(Boolean)
  return lines.at(-1) || '正在分析问题…'
}

function ReasoningNode({ node }: { node: Extract<TrajectoryNode, { kind: 'reasoning' }> }) {
  const [open, setOpen] = useState(node.streaming)
  useEffect(() => {
    if (node.streaming) setOpen(true)
  }, [node.streaming])
  return (
    <div className={css.reasoningBlock} data-streaming={node.streaming || undefined}>
      <DisclosureRow
        icon={<IconThinkOutline14 />}
        title={node.streaming ? '正在思考' : '思考过程'}
        open={open}
        expandable
        expandOnRowClick
        onToggle={() => { setOpen(value => !value) }}
        collapsedContent={<span className={css.reasoningPreview}>{reasoningPreview(node.text)}</span>}
      >
        <div className={css.reasoningBody}>{node.text || '正在分析问题…'}</div>
      </DisclosureRow>
      {!node.streaming && (
        <button type="button" className={css.nodeInspect} onClick={() => { openDetails({ nodeKey: node.key, source: 'chat' }) }}>
          查看完整过程
        </button>
      )}
    </div>
  )
}

function AssistantNode({ node }: { node: Extract<TrajectoryNode, { kind: 'assistant' }> }) {
  if (!node.text && !node.answer) return null
  const text = node.answer?.content[0]?.text ?? node.text
  return (
    <div className={css.assistantNode} data-streaming={node.streaming || undefined}>
      {node.answer
        ? <CitedAnswer answer={node.answer} />
        : <StreamingAnswer text={node.text} streaming={node.streaming} />}
      {!node.streaming && <MessageActions text={text} time={node.createdAt} feedback />}
    </div>
  )
}

function StatusNode({ node }: { node: Extract<TrajectoryNode, { kind: 'status' }> }) {
  return (
    <div className={clsx(css.turnNotice, node.error && css.turnNoticeError)} role="status">
      <StateDot state={node.error ? 'error' : 'done'} />
      <span>{node.text}</span>
    </div>
  )
}

function semanticNode(node: TrajectoryNode, showThinking: boolean): ReactNode {
  if (node.kind === 'reasoning') return showThinking ? <ReasoningNode node={node} /> : null
  if (node.kind === 'assistant') return <AssistantNode node={node} />
  if (node.kind === 'tool') {
    return (
      <ToolCallRow
        tool={node.tool}
        onInspect={() => { openDetails({ nodeKey: node.key, source: 'chat' }) }}
      />
    )
  }
  if (node.kind === 'status') return <StatusNode node={node} />
  return null
}

function RunFlow({ run, nodes, showThinking }: { run: RunView; nodes: TrajectoryNode[]; showThinking: boolean }) {
  // Validation/retry turns may produce several complete assistant candidates.
  // They belong in the trajectory, while chat keeps one authoritative answer
  // so an old candidate never flashes below a newly streaming replacement.
  const latestAssistant = [...nodes].reverse().find(node => node.kind === 'assistant')
  const visibleNodes = nodes.filter(node => (
    node.kind !== 'user' && (node.kind !== 'assistant' || node.key === latestAssistant?.key)
  ))
  const dotState = run.state === 'running' ? 'ongoing' : run.state === 'error' ? 'error' : 'done'
  return (
    <article className={clsx(css.message, css.run)} data-run-id={run.id} data-chat-anchor-key={`run:${run.id}`}>
      <div className={css.semanticFlow}>
        {visibleNodes.map(node => <div key={node.key} className={css.semanticNode}>{semanticNode(node, showThinking)}</div>)}
      </div>
      {run.state === 'running' && (
        <div className={css.runStatus} role="status">
          <StateDot state={dotState} />
          <span>{run.status}</span>
        </div>
      )}
      {visibleNodes.length === 0 && run.state !== 'running' && (
        <div className={css.turnNotice}><StateDot state={dotState} /><span>{run.status}</span></div>
      )}
    </article>
  )
}

interface ComposerProps {
  draft: string
  setDraft: (value: string) => void
  showThinking: boolean
  setShowThinking: (value: boolean) => void
  runningRun: RunView | null
}

function Composer({ draft, setDraft, showThinking, setShowThinking, runningRun }: ComposerProps) {
  const sending = useStore(appStore, state => state.sending)
  const model = useStore(appStore, state => state.health?.model)
  const [requireSources, setRequireSources] = useState(true)
  const [retrievalMode, setRetrievalMode] = useState<'auto' | 'always' | 'never'>('auto')
  const [responseMode, setResponseMode] = useState<'research' | 'concise'>('research')
  const inputRef = useRef<HTMLTextAreaElement>(null)

  useEffect(() => {
    const input = inputRef.current
    if (!input) return
    input.style.height = 'auto'
    input.style.height = `${Math.min(input.scrollHeight, 210)}px`
  }, [draft])

  const submit = async () => {
    const message = draft.trim()
    if (!message || sending) return
    setDraft('')
    try {
      await sendMessage(message, { requireSources, retrievalMode, responseMode })
    } catch {
      setDraft(message)
    } finally {
      inputRef.current?.focus()
    }
  }

  return (
    <div className={css.composerSeat} data-composer-seat>
      <form
        className={css.composer}
        onSubmit={event => {
          event.preventDefault()
          void submit()
        }}
      >
        <textarea
          ref={inputRef}
          rows={1}
          value={draft}
          placeholder={runningRun ? '继续输入会进入当前会话队列…' : '给 Agent 一个研究问题…'}
          onChange={event => { setDraft(event.target.value) }}
          onKeyDown={event => {
            if (event.key !== 'Enter' || event.shiftKey || event.nativeEvent.isComposing) return
            event.preventDefault()
            void submit()
          }}
        />
        <div className={css.composerRow}>
          <div className={css.composerOptions}>
            <label className={css.select}>输出&nbsp;
              <select value={responseMode} onChange={event => { setResponseMode(event.target.value as typeof responseMode) }}>
                <option value="research">研究</option>
                <option value="concise">简洁</option>
              </select>
            </label>
            <label className={css.select}>检索&nbsp;
              <select value={retrievalMode} onChange={event => { setRetrievalMode(event.target.value as typeof retrievalMode) }}>
                <option value="auto">自动</option>
                <option value="always">始终</option>
                <option value="never">关闭</option>
              </select>
            </label>
            <label className={css.check}>
              <input type="checkbox" checked={requireSources} onChange={event => { setRequireSources(event.target.checked) }} />引用
            </label>
            <label className={css.check}>
              <input type="checkbox" checked={showThinking} onChange={event => { setShowThinking(event.target.checked) }} />思考
            </label>
            {model && <span className={css.modelChip}>{model}</span>}
          </div>
          {runningRun && !draft.trim() ? (
            <button className={clsx(css.send, css.stop)} type="button" onClick={() => { void cancelRun(runningRun.id) }} aria-label="停止生成">
              <IconStopFill16 />
            </button>
          ) : (
            <button className={css.send} type="submit" disabled={!draft.trim() || sending} aria-label="发送消息">
              <IconSendOutline16 />
            </button>
          )}
        </div>
      </form>
    </div>
  )
}

export function Conversation() {
  const projection = useStore(appStore, state => state.projection)
  const [draft, setDraft] = useState('')
  const [showThinking, setShowThinking] = useState(true)
  const scrollRef = useRef<HTMLDivElement>(null)
  const followRef = useRef(true)
  const [atBottom, setAtBottom] = useState(true)
  const nodesByRun = useMemo(() => {
    const result = new Map<string, TrajectoryNode[]>()
    for (const node of projection.trajectory) {
      const list = result.get(node.runId) ?? []
      list.push(node)
      result.set(node.runId, list)
    }
    return result
  }, [projection.trajectory])
  const runningRun = useMemo(
    () => Object.values(projection.runs).filter(run => run.state === 'running').at(-1) ?? null,
    [projection.runs],
  )
  const eventSignature = useMemo(
    () => projection.trajectory.map(node => {
      if (node.kind === 'tool') return `${node.key}:${node.tool.state}:${node.tool.output.length}`
      return `${node.key}:${node.text.length}:${'streaming' in node ? Number(node.streaming) : 0}`
    }).join('|'),
    [projection.trajectory],
  )

  useEffect(() => {
    if (!followRef.current) return
    const frame = requestAnimationFrame(() => {
      const scroller = scrollRef.current
      if (scroller) {
        scroller.scrollTop = scroller.scrollHeight
        setAtBottom(true)
      }
    })
    return () => { cancelAnimationFrame(frame) }
  }, [eventSignature])

  return (
    <section className={css.conversation} aria-label="对话">
      <div
        ref={scrollRef}
        className={css.messageScroll}
        data-conversation-scroll
        onScroll={event => {
          const element = event.currentTarget
          const nextAtBottom = element.scrollHeight - element.scrollTop - element.clientHeight < 80
          followRef.current = nextAtBottom
          setAtBottom(nextAtBottom)
        }}
      >
        <div className={css.messages}>
          {projection.chat.length === 0 ? (
            <div className={css.empty}>
              <div className={css.heroMark} aria-hidden="true">◇</div>
              <h1>从证据出发，得到可核验的回答</h1>
              <p>Agent 会判断问题是否需要检索，规划合适的数据源，并为事实结论生成可悬停验证的引用标签。</p>
              <div className={css.suggestions}>
                {SUGGESTIONS.map(([label, prompt]) => (
                  <button key={label} type="button" className={css.suggestion} onClick={() => { setDraft(prompt) }}>
                    {label}
                  </button>
                ))}
              </div>
            </div>
          ) : projection.chat.map(item => item.kind === 'user' ? (
            <article key={item.key} className={clsx(css.message, css.userMessage)} data-chat-anchor-key={item.key}>
              <div className={css.userStack}>
                <div className={css.userBubble}>{item.text}</div>
                <MessageActions text={item.text} time={item.createdAt} />
              </div>
            </article>
          ) : (
            projection.runs[item.runId]
              ? <RunFlow key={item.key} run={projection.runs[item.runId]} nodes={nodesByRun.get(item.runId) ?? []} showThinking={showThinking} />
              : null
          ))}
        </div>
      </div>
      {!atBottom && (
        <button
          type="button"
          className={css.toBottom}
          aria-label="滚动到最新消息"
          onClick={() => {
            const scroller = scrollRef.current
            if (!scroller) return
            followRef.current = true
            scroller.scrollTo({ top: scroller.scrollHeight, behavior: 'smooth' })
            setAtBottom(true)
          }}
        >
          <IconChevronDownOutline14 />
        </button>
      )}
      <Composer draft={draft} setDraft={setDraft} showThinking={showThinking} setShowThinking={setShowThinking} runningRun={runningRun} />
    </section>
  )
}
