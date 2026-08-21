const EVIDENCE_CITATION_PATTERN = /\[\[cite:[^\]]+\]\]/gi
const EVIDENCE_CITATION_START = '[[cite:'

export function visibleAssistantText(value: string): string {
  const visible = value.replace(EVIDENCE_CITATION_PATTERN, '')
  const lower = visible.toLocaleLowerCase()
  const openMarker = lower.lastIndexOf(EVIDENCE_CITATION_START)
  if (openMarker >= 0 && !lower.slice(openMarker).includes(']]')) {
    return visible.slice(0, openMarker)
  }

  // A stream chunk can end before `[[cite:` is complete. Buffer that suffix
  // instead of briefly painting `[`, `[[c`, etc. and removing it next frame.
  const suffixStart = Math.max(0, lower.length - EVIDENCE_CITATION_START.length + 1)
  for (let index = suffixStart; index < lower.length; index += 1) {
    if (EVIDENCE_CITATION_START.startsWith(lower.slice(index))) {
      return visible.slice(0, index)
    }
  }
  return visible
}
