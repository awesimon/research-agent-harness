import { useState, type ReactNode } from 'react'
import {
  DisclosureRow,
  IconApiOutline14,
  IconChevronRightOutline14,
  IconSearchOutline16,
  IconSkillOutline16,
  JsonTree,
  StateDot,
} from '@deepseek-ai/dsh-client-ui-primitives'
import clsx from 'clsx'
import css from './App.module.css'
import type { ToolView } from './types'

const TITLES: Record<string, string> = {
  openalex_search: 'OpenAlex',
  arxiv_search: 'arXiv',
  ncbi_pubmed_search: 'PubMed',
  load_skill: 'Skill',
}

export function toolTitle(name: string): string {
  return TITLES[name] || name || 'Tool call'
}

function toolIcon(name: string, state: ToolView['state']): ReactNode {
  if (state === 'error') return <StateDot state="error" />
  if (state === 'running') return <StateDot state="ongoing" />
  if (name === 'load_skill') return <IconSkillOutline16 size={14} />
  if (name.includes('search')) return <IconSearchOutline16 size={14} />
  return <IconApiOutline14 size={14} />
}

export function toolDetail(tool: ToolView): string {
  const institution = String(tool.arguments.institution ?? '')
  const query = String(tool.arguments.query ?? tool.arguments.name ?? tool.arguments.id ?? '')
  if (institution) return query ? `${institution} · ${query}` : institution
  if (query) return query
  const raw = JSON.stringify(tool.arguments)
  return raw === '{}' ? '' : raw
}

export function formatDuration(value: unknown): string {
  const milliseconds = Number(value)
  if (!Number.isFinite(milliseconds) || milliseconds < 0) return ''
  if (milliseconds < 1_000) return `${Math.round(milliseconds)} ms`
  return `${(milliseconds / 1_000).toFixed(milliseconds < 10_000 ? 1 : 0)} s`
}

function metric(value: unknown): number | null {
  const result = Number(value)
  return Number.isFinite(result) && result >= 0 ? result : null
}

function ToolMetrics({ tool }: { tool: ToolView }) {
  const results = metric(tool.metadata.result_count)
  const candidates = metric(tool.metadata.candidate_count)
  const backend = typeof tool.metadata.backend === 'string' ? tool.metadata.backend : ''
  const skill = typeof tool.metadata.skill === 'string' ? tool.metadata.skill : ''
  if (results === null && candidates === null && !backend && !skill) return null
  return (
    <div className={css.toolMetrics}>
      {results !== null && <span><strong>{results}</strong> results</span>}
      {candidates !== null && <span><strong>{candidates}</strong> candidates</span>}
      {backend && <span>{backend}</span>}
      {skill && <span>{skill}</span>}
    </div>
  )
}

export function ToolCallRow({ tool, onInspect }: { tool: ToolView; onInspect?: () => void }) {
  const [open, setOpen] = useState(false)
  const duration = formatDuration(tool.metadata.duration_ms)
  const stateLabel = tool.state === 'running'
    ? '运行中'
    : tool.state === 'error'
      ? '失败'
      : tool.evidenceIds.length ? `${tool.evidenceIds.length} 条证据` : '完成'
  const expandable = Object.keys(tool.arguments).length > 0 || Boolean(tool.output) || Object.keys(tool.metadata).length > 0

  return (
    <div className={css.toolRow} data-state={tool.state}>
      <DisclosureRow
        icon={toolIcon(tool.name, tool.state)}
        title={toolTitle(tool.name)}
        open={open}
        expandable={expandable}
        expandOnRowClick
        keepContentWhenOpen
        onToggle={() => { setOpen(value => !value) }}
        collapsedContent={(
          <>
            <span className={css.toolSummary}>{toolDetail(tool)}</span>
            <span className={clsx(css.toolState, tool.state === 'error' && css.toolStateError)}>
              {[stateLabel, duration].filter(Boolean).join(' · ')}
            </span>
          </>
        )}
      >
        <div className={css.toolBody}>
          <ToolMetrics tool={tool} />
          <section className={css.toolSection}>
            <span className={css.toolLabel}>IN</span>
            <JsonTree data={tool.arguments} label={`${toolTitle(tool.name)} input`} copyable expandTopLevel />
          </section>
          <section className={css.toolSection}>
            <span className={css.toolLabel}>OUT</span>
            <pre className={css.toolOutput}>
              {tool.output || (tool.state === 'running' ? '等待工具返回…' : '工具已完成，没有文本输出。')}
              {tool.contentTruncated ? '\n\n… 输出已截断' : ''}
            </pre>
          </section>
          {tool.evidenceIds.length > 0 && (
            <div className={css.toolEvidence}>
              <span>证据</span>
              {tool.evidenceIds.map(id => <code key={id}>{id}</code>)}
            </div>
          )}
        </div>
      </DisclosureRow>
      {onInspect && (
        <button type="button" className={css.toolInspect} onClick={onInspect} aria-label={`查看 ${toolTitle(tool.name)} 详情`}>
          详情 <IconChevronRightOutline14 />
        </button>
      )}
    </div>
  )
}
