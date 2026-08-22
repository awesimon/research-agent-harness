import { MarkdownText } from '@deepseek-ai/dsh-client-ui-primitives'
import css from './App.module.css'
import { visibleAssistantText } from './streamingText'
import type { CompletedAnswer } from './types'

/** Render finalized OpenAI-style output text and its structured URL citations. */
export function CitedAnswer({ answer }: { answer: CompletedAnswer }) {
  const output = answer.content[0]
  const warnings = answer.validation?.warnings ?? []
  return (
    <div className={css.answer}>
      <MarkdownText text={output?.text ?? ''} />
      {(output?.annotations.length ?? 0) > 0 && (
        <div className={css.citedAnswer} aria-label="引用来源">
          {output?.annotations.map((annotation, index) => (
            <a
              key={`${annotation.url}:${String(index)}`}
              className={css.citation}
              href={annotation.url}
              target="_blank"
              rel="noopener noreferrer"
              title={annotation.title}
              aria-label={`来源 ${String(index + 1)}：${annotation.title}`}
            >
              {index + 1}
            </a>
          ))}
        </div>
      )}
      {warnings.length > 0 && <div className={css.validation}>校验提示：{warnings.join(' ')}</div>}
      <div className={css.answerMeta}>
        {answer.turns ?? 0} steps · {output?.annotations.length ?? 0} citations · {answer.usage?.output_tokens ?? 0} output tokens
      </div>
    </div>
  )
}

export function StreamingAnswer({ text, streaming }: { text: string; streaming: boolean }) {
  return <MarkdownText text={visibleAssistantText(text)} streaming={streaming} />
}
