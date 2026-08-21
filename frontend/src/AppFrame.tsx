import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import { useStore } from 'zustand'
import css from './App.module.css'
import {
  appStore, setDetailsWidth, setSidebarWidth,
} from './store'

const CENTER_MIN = 640
const SIDEBAR_MIN = 264
const SIDEBAR_MAX = 420
const SIDEBAR_COLLAPSED = 56
const DETAILS_MIN = 300
const DETAILS_MAX = 520

function clampWidth(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, Math.round(value)))
}

function computeColumns(viewport: number, sidebar: number, details: number) {
  const resolvedSidebar = sidebar === 0
    ? SIDEBAR_COLLAPSED
    : clampWidth(sidebar, SIDEBAR_MIN, SIDEBAR_MAX)
  const preferredDetails = details === 0 ? 0 : clampWidth(details, DETAILS_MIN, DETAILS_MAX)
  if (resolvedSidebar + preferredDetails + CENTER_MIN <= viewport) {
    return { sidebar: resolvedSidebar, center: viewport - resolvedSidebar - preferredDetails, details: preferredDetails }
  }
  const shrunkDetails = preferredDetails === 0
    ? 0
    : Math.max(DETAILS_MIN, viewport - resolvedSidebar - CENTER_MIN)
  if (resolvedSidebar + shrunkDetails + CENTER_MIN <= viewport) {
    return { sidebar: resolvedSidebar, center: CENTER_MIN, details: shrunkDetails }
  }
  return { sidebar: resolvedSidebar, center: Math.max(0, viewport - resolvedSidebar), details: 0 }
}

function DragHandle({ side, left }: { side: 'sidebar' | 'details'; left: number }) {
  const [dragging, setDragging] = useState(false)
  const origin = useRef(0)
  const base = useRef(0)
  const latest = useRef(0)
  const frame = useRef<number | null>(null)

  const write = useCallback((clientX: number) => {
    const delta = clientX - origin.current
    if (side === 'sidebar') setSidebarWidth(base.current + delta)
    else setDetailsWidth(base.current - delta)
  }, [side])

  const onPointerDown = useCallback((event: React.PointerEvent<HTMLDivElement>) => {
    event.preventDefault()
    event.currentTarget.setPointerCapture(event.pointerId)
    origin.current = event.clientX
    latest.current = event.clientX
    const state = appStore.getState()
    base.current = side === 'sidebar' ? state.sidebarWidth : state.detailsWidth
    setDragging(true)
  }, [side])

  const onPointerMove = useCallback((event: React.PointerEvent<HTMLDivElement>) => {
    if (!event.currentTarget.hasPointerCapture(event.pointerId)) return
    latest.current = event.clientX
    frame.current ??= requestAnimationFrame(() => {
      frame.current = null
      write(latest.current)
    })
  }, [write])

  const onPointerUp = useCallback((event: React.PointerEvent<HTMLDivElement>) => {
    if (!event.currentTarget.hasPointerCapture(event.pointerId)) return
    event.currentTarget.releasePointerCapture(event.pointerId)
    if (frame.current !== null) cancelAnimationFrame(frame.current)
    frame.current = null
    write(latest.current)
    setDragging(false)
  }, [write])

  return (
    <div
      className={css.resizeHandle}
      style={{ left }}
      data-side={side}
      data-dragging={dragging || undefined}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
    />
  )
}

export function AppFrame({ sidebar, center, details }: {
  sidebar: ReactNode
  center: ReactNode
  details: ReactNode
}) {
  const rootRef = useRef<HTMLDivElement>(null)
  const sidebarWidth = useStore(appStore, state => state.sidebarWidth)
  const sidebarCollapsed = useStore(appStore, state => state.sidebarCollapsed)
  const sidebarOpen = useStore(appStore, state => state.sidebarOpen)
  const detailsWidth = useStore(appStore, state => state.detailsWidth)
  const detailsOpen = useStore(appStore, state => state.detailSelection !== null)
  const [viewport, setViewport] = useState(() => window.innerWidth)

  useEffect(() => {
    const root = rootRef.current
    if (!root) return
    let animation: number | null = null
    const observer = new ResizeObserver(() => {
      animation ??= requestAnimationFrame(() => {
        animation = null
        const width = root.getBoundingClientRect().width
        setViewport(width)
        appStore.setState(state => ({
          sidebarNarrow: width < 1024,
          sidebarOpen: width >= 1024 && state.sidebarOpen ? false : state.sidebarOpen,
        }))
      })
    })
    observer.observe(root)
    return () => {
      observer.disconnect()
      if (animation !== null) cancelAnimationFrame(animation)
    }
  }, [])

  const narrow = viewport < 1024
  const effectiveCollapsed = sidebarCollapsed || (narrow && !sidebarOpen)
  const columns = computeColumns(
    viewport,
    effectiveCollapsed ? 0 : sidebarWidth,
    detailsOpen ? detailsWidth : 0,
  )

  return (
    <div
      ref={rootRef}
      className={css.appFrame}
      style={{ gridTemplateColumns: `${columns.sidebar}px minmax(0, ${columns.center}px) ${columns.details}px` }}
      data-sidebar-collapsed={effectiveCollapsed || undefined}
      data-details-open={columns.details > 0 || undefined}
    >
      <div className={css.frameSidebar}>{sidebar}</div>
      <div className={css.frameCenter}>{center}</div>
      <div className={css.frameDetails}>{details}</div>
      {!effectiveCollapsed && <DragHandle side="sidebar" left={columns.sidebar} />}
      {columns.details > 0 && <DragHandle side="details" left={viewport - columns.details} />}
    </div>
  )
}
