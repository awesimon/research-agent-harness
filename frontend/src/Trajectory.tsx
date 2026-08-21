import { useMemo, useRef, useState, type ReactNode } from 'react'
import { useVirtualizer } from '@tanstack/react-virtual'
import {
  IconApiOutline14,
  IconSearchOutline16,
  IconSparkle16,
  IconThinkOutline14,
  IconUserOutline16,
  IconWarningOutline16,
  StateDot,
} from '@deepseek-ai/dsh-client-ui-primitives'
import clsx from 'clsx'
import { useStore } from 'zustand'
import css from './App.module.css'
import { appStore, openDetails } from './store'
import { formatDuration, toolDetail, toolTitle } from './ToolCallRow'
import type { TrajectoryNode } from './types'

const LABELS: Record<TrajectoryNode['kind'], string> = {
  user: 'USER',
  reasoning: 'REASONING',
  assistant: 'ASSISTANT',
  tool: 'TOOL',
  status: 'STATUS',
}

const FILTERS: readonly { kind: 'all' | TrajectoryNode['kind']; label: string }[] = [
  { kind: 'all', label: '全部' },
  { kind: 'reasoning', label: '思考' },
  { kind: 'tool', label: '工具' },
  { kind: 'assistant', label: '回答' },
  { kind: 'status', label: '状态' },
]

function nodeIcon(node: TrajectoryNode): ReactNode {
  if (node.kind === 'user') return <IconUserOutline16 size={13} />
  if (node.kind === 'reasoning') return <IconThinkOutline14 size={13} />
  if (node.kind === 'assistant') return <IconSparkle16 size={13} />
  if (node.kind === 'status') return <IconWarningOutline16 size={13} />
  if (node.tool.state === 'running') return <StateDot state="ongoing" />
  if (node.tool.state === 'error') return <StateDot state="error" />
  return <IconApiOutline14 size={13} />
}

function nodeText(node: TrajectoryNode): string {
  if (node.kind === 'tool') {
    return [toolTitle(node.tool.name), toolDetail(node.tool), node.tool.output].filter(Boolean).join(' · ')
  }
  return node.text
}

function preview(node: TrajectoryNode): string {
  const value = nodeText(node).replace(/\s+/g, ' ').trim()
  return value || (node.kind === 'reasoning' ? '正在思考…' : node.kind === 'tool' ? '等待工具返回…' : '')
}

function formatClock(value: string): string {
  return new Intl.DateTimeFormat('zh-CN', {
    hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false,
  }).format(new Date(value))
}

type LedgerItem =
  | { key: string; type: 'group'; label: string }
  | { key: string; type: 'node'; node: TrajectoryNode; index: number }

function ledgerItems(nodes: TrajectoryNode[]): LedgerItem[] {
  const result: LedgerItem[] = []
  let previous = ''
  nodes.forEach((node, index) => {
    const group = `${node.runId}:${node.turn}`
    if (group !== previous) {
      result.push({
        key: `group:${group}:${node.key}`,
        type: 'group',
        label: `${node.turn ? `Turn ${node.turn}` : 'User input'} · ${node.runId.slice(-8)}`,
      })
      previous = group
    }
    result.push({ key: node.key, type: 'node', node, index })
  })
  return result
}

export function Trajectory() {
  const nodes = useStore(appStore, state => state.projection.trajectory)
  const selectedKey = useStore(appStore, state => state.detailSelection?.nodeKey ?? null)
  const [query, setQuery] = useState('')
  const [kind, setKind] = useState<'all' | TrajectoryNode['kind']>('all')
  const scrollRef = useRef<HTMLDivElement>(null)
  const filtered = useMemo(() => {
    const needle = query.trim().toLocaleLowerCase()
    return nodes.filter(node => {
      if (kind !== 'all' && node.kind !== kind) return false
      return !needle || `${LABELS[node.kind]} ${nodeText(node)}`.toLocaleLowerCase().includes(needle)
    })
  }, [kind, nodes, query])
  const items = useMemo(() => ledgerItems(filtered), [filtered])
  const virtualizer = useVirtualizer({
    count: items.length,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => 30,
    overscan: 12,
  })

  const scrollToNode = (node: TrajectoryNode) => {
    const itemIndex = items.findIndex(item => item.type === 'node' && item.node.key === node.key)
    if (itemIndex >= 0) virtualizer.scrollToIndex(itemIndex, { align: 'center' })
    openDetails({ nodeKey: node.key, source: 'trajectory' })
  }

  return (
    <section className={css.trajectoryRoot} aria-label="Agent 轨迹">
      <header className={css.trajectoryToolbar}>
        <div className={css.trajectoryTitle}>
          <h2>Agent 轨迹</h2>
          <span className={css.trajectoryCount}>{filtered.length} / {nodes.length} records</span>
        </div>
        <div className={css.trajectoryFilters} role="group" aria-label="轨迹类型">
          {FILTERS.map(filter => (
            <button
              key={filter.kind}
              type="button"
              data-active={kind === filter.kind || undefined}
              onClick={() => { setKind(filter.kind) }}
            >
              {filter.label}
            </button>
          ))}
        </div>
        <label className={css.trajectorySearch}>
          <IconSearchOutline16 size={14} />
          <input value={query} onChange={event => { setQuery(event.target.value) }} placeholder="筛选轨迹" />
        </label>
      </header>
      <div className={css.trajectoryMap} aria-label="轨迹总览">
        <div className={css.trajectoryMapLabels} aria-hidden="true">
          <span>Input</span><span>Model</span><span>Tools</span>
        </div>
        <div className={css.trajectoryMapPlot}>
          {filtered.map((node, index) => (
            <button
              key={node.key}
              type="button"
              data-kind={node.kind}
              data-selected={selectedKey === node.key || undefined}
              style={{
                left: `${filtered.length ? index / filtered.length * 100 : 0}%`,
                width: `${Math.max(2, filtered.length ? 100 / filtered.length : 100)}%`,
              }}
              title={`${LABELS[node.kind]} · ${preview(node).slice(0, 80)}`}
              onClick={() => { scrollToNode(node) }}
            />
          ))}
        </div>
      </div>
      <div className={css.ledgerHeader}>
        <span>#</span><span>Kind</span><span>Content</span><span>Time</span>
      </div>
      <div ref={scrollRef} className={css.ledger}>
        {items.length === 0 ? (
          <div className={css.ledgerEmpty}>没有匹配的轨迹记录</div>
        ) : (
          <div className={css.virtualLedger} style={{ height: virtualizer.getTotalSize() }}>
            {virtualizer.getVirtualItems().map(item => {
              const row = items[item.index]
              if (!row) return null
              if (row.type === 'group') {
                return (
                  <div
                    key={row.key}
                    ref={virtualizer.measureElement}
                    data-index={item.index}
                    className={css.turnHeader}
                    style={{ transform: `translateY(${item.start}px)` }}
                  >
                    {row.label}
                  </div>
                )
              }
              const duration = row.node.kind === 'tool' ? formatDuration(row.node.tool.metadata.duration_ms) : ''
              return (
                <button
                  key={row.key}
                  ref={virtualizer.measureElement}
                  data-index={item.index}
                  type="button"
                  aria-label={`${String(row.index + 1).padStart(3, '0')} ${LABELS[row.node.kind]} ${preview(row.node).slice(0, 200)} ${duration || formatClock(row.node.createdAt)}`}
                  className={clsx(css.ledgerRow, selectedKey === row.node.key && css.ledgerRowSelected)}
                  style={{ transform: `translateY(${item.start}px)` }}
                  onClick={() => { openDetails({ nodeKey: row.node.key, source: 'trajectory' }) }}
                >
                  <span className={css.ledgerIndex}>{String(row.index + 1).padStart(3, '0')}</span>
                  <span className={css.ledgerKind}>{nodeIcon(row.node)} {LABELS[row.node.kind]}</span>
                  <span className={css.ledgerPreview}>{preview(row.node)}</span>
                  <span className={css.ledgerTime}>{duration || formatClock(row.node.createdAt)}</span>
                </button>
              )
            })}
          </div>
        )}
      </div>
    </section>
  )
}
