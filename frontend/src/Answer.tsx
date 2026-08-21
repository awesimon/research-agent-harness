import { useEffect, useMemo, useState } from 'react'
import { HoverCard, MarkdownText } from '@deepseek-ai/dsh-client-ui-primitives'
import { useStore } from 'zustand'
import css from './App.module.css'
import { appStore } from './store'
import { visibleAssistantText } from './streamingText'
import type { Citation, CitationDetail, CompletedAnswer } from './types'

const CITATION_PATTERN = /(\{\{cite:cit_\d+\}\})/g

function CitationCard({ answerId, citation }: { answerId: string; citation: Citation }) {
  const userId = useStore(appStore, state => state.userId)
  const [detail, setDetail] = useState<CitationDetail | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    void fetch(
      `/api/answers/${encodeURIComponent(answerId)}/citations/${encodeURIComponent(citation.id)}?user_id=${encodeURIComponent(userId)}`,
      { signal: controller.signal },
    ).then(async response => {
      if (!response.ok) throw new Error(`HTTP ${response.status}`)
      setDetail(await response.json() as CitationDetail)
    }).catch(reason => {
      if (reason instanceof DOMException && reason.name === 'AbortError') return
      setError(reason instanceof Error ? reason.message : String(reason))
    })
    return () => { controller.abort() }
  }, [answerId, citation.id, userId])

  return (
    <div className={css.citationCard}>
      <h3>{citation.source_title}</h3>
      {!detail && !error && <p>{citation.support_summary}</p>}
      {error && <p>引用详情加载失败：{error}</p>}
      {detail && (
        <div className={css.citationSources}>
          {detail.evidence.map(item => {
            const showEvidenceTitle = detail.evidence.length > 1 || item.title !== citation.source_title
            const summary = item.summary || citation.support_summary
            const normalizedExcerpt = item.excerpt.trim().replace(/\s+/g, ' ')
            const normalizedSummary = summary.trim().replace(/\s+/g, ' ')
            const showExcerpt = normalizedExcerpt
              && normalizedExcerpt !== normalizedSummary
              && !normalizedSummary.startsWith(normalizedExcerpt)
            return (
              <section key={item.id} className={css.citationSource}>
                {showEvidenceTitle && <h3>{item.title}</h3>}
                <small>{[item.source_type, item.locator?.label, item.published_at].filter(Boolean).join(' · ')}</small>
                {summary && <p>{summary}</p>}
                {showExcerpt && <blockquote>{item.excerpt.length > 320 ? `${item.excerpt.slice(0, 320)}…` : item.excerpt}</blockquote>}
                {item.uri && <a href={item.uri} target="_blank" rel="noreferrer">打开原始来源 ↗</a>}
              </section>
            )
          })}
        </div>
      )}
    </div>
  )
}

function CitationTag({ answerId, citation }: { answerId: string; citation: Citation }) {
  return (
    <span className={css.citationWrap}>
      <HoverCard
        openDelayMs={220}
        anchor={(
          <button
            type="button"
            className={css.citation}
            aria-label={`查看引用 ${citation.display_index}`}
          >
            {citation.display_index}
          </button>
        )}
        content={<CitationCard answerId={answerId} citation={citation} />}
      />
    </span>
  )
}

export function CitedAnswer({ answer }: { answer: CompletedAnswer }) {
  const citationMap = useMemo(
    () => new Map(answer.citations.map(citation => [citation.id, citation])),
    [answer.citations],
  )
  const parts = answer.answer.split(CITATION_PATTERN)
  const rendered: React.ReactNode[] = []
  for (let index = 0; index < parts.length; index += 1) {
    const part = parts[index] ?? ''
    const match = /^\{\{cite:(cit_\d+)\}\}$/.exec(part)
    if (match) {
      const citation = citationMap.get(match[1] ?? '')
      if (citation) rendered.push(<CitationTag key={`${citation.id}:${index}`} answerId={answer.answer_id} citation={citation} />)
      continue
    }
    if (part) {
      rendered.push(
        <div key={`text:${index}`} className={css.answerFragment}>
          <MarkdownText text={part} />
        </div>,
      )
    }
  }

  const warnings = answer.validation?.warnings ?? []
  return (
    <div className={css.answer}>
      <div className={css.citedAnswer}>{rendered}</div>
      {warnings.length > 0 && <div className={css.validation}>校验提示：{warnings.join(' ')}</div>}
      <div className={css.answerMeta}>
        {answer.turns ?? 0} steps · {answer.citations.length} citations · {answer.usage?.output_tokens ?? 0} output tokens
      </div>
    </div>
  )
}

export function StreamingAnswer({ text, streaming }: { text: string; streaming: boolean }) {
  return <MarkdownText text={visibleAssistantText(text)} streaming={streaming} />
}
