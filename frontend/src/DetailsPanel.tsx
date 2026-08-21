import {
  IconApiOutline14,
  IconCloseOutline16,
  IconSparkle16,
  IconThinkOutline14,
  IconUserOutline16,
  JsonTree,
  MarkdownText,
  StateDot,
} from '@deepseek-ai/dsh-client-ui-primitives'
import { useStore } from 'zustand'
import css from './App.module.css'
import { CitedAnswer } from './Answer'
import { appStore, closeDetails } from './store'
import { toolTitle } from './ToolCallRow'
import type { TrajectoryNode } from './types'

function title(node: TrajectoryNode): string {
  if (node.kind === 'tool') return toolTitle(node.tool.name)
  if (node.kind === 'reasoning') return '思考过程'
  if (node.kind === 'assistant') return 'Assistant'
  if (node.kind === 'user') return 'User'
  return '运行状态'
}

function icon(node: TrajectoryNode) {
  if (node.kind === 'tool') {
    if (node.tool.state === 'running') return <StateDot state="ongoing" />
    if (node.tool.state === 'error') return <StateDot state="error" />
    return <IconApiOutline14 />
  }
  if (node.kind === 'reasoning') return <IconThinkOutline14 />
  if (node.kind === 'assistant') return <IconSparkle16 />
  if (node.kind === 'user') return <IconUserOutline16 />
  return <StateDot state={node.error ? 'error' : 'done'} />
}

export function DetailsPanel() {
  const selection = useStore(appStore, state => state.detailSelection)
  const node = useStore(appStore, state => selection
    ? state.projection.trajectory.find(item => item.key === selection.nodeKey)
    : undefined)

  return (
    <aside className={css.detailsPanel} aria-label="详情">
      {node ? (
        <>
          <header className={css.detailsHeader}>
            <span className={css.detailsIcon}>{icon(node)}</span>
            <div>
              <strong>{title(node)}</strong>
              <span>{node.turn ? `Turn ${node.turn}` : 'Session input'}</span>
            </div>
            <button type="button" onClick={closeDetails} aria-label="关闭详情"><IconCloseOutline16 /></button>
          </header>
          <div className={css.detailsBody}>
            <dl className={css.inspectorMeta}>
              <dt>Run</dt><dd>{node.runId}</dd>
              <dt>Time</dt><dd>{new Date(node.createdAt).toLocaleString('zh-CN')}</dd>
              <dt>Source</dt><dd>{selection?.source ?? 'trajectory'}</dd>
            </dl>
            {node.kind === 'tool' && (
              <>
                <section className={css.inspectorSection}>
                  <h3>Input</h3>
                  <JsonTree className={css.jsonTree} data={node.tool.arguments} label="Tool input" copyable expandTopLevel />
                </section>
                <section className={css.inspectorSection}>
                  <h3>Output</h3>
                  <pre className={css.detailsOutput}>{node.tool.output || '等待工具返回…'}</pre>
                </section>
                {Object.keys(node.tool.metadata).length > 0 && (
                  <section className={css.inspectorSection}>
                    <h3>Metadata</h3>
                    <JsonTree className={css.jsonTree} data={node.tool.metadata} label="Tool metadata" copyable expandTopLevel />
                  </section>
                )}
                {node.tool.evidenceIds.length > 0 && (
                  <section className={css.inspectorSection}>
                    <h3>Evidence</h3>
                    <div className={css.evidenceGrid}>
                      {node.tool.evidenceIds.map(id => <code key={id}>{id}</code>)}
                    </div>
                  </section>
                )}
              </>
            )}
            {node.kind === 'assistant' && (
              node.answer ? <CitedAnswer answer={node.answer} /> : <MarkdownText text={node.text} streaming={node.streaming} />
            )}
            {(node.kind === 'reasoning' || node.kind === 'user' || node.kind === 'status') && (
              <div className={css.inspectorText}>{node.text}</div>
            )}
          </div>
        </>
      ) : <div className={css.detailsEmpty}>选择一条工具调用或轨迹记录查看完整详情。</div>}
    </aside>
  )
}
