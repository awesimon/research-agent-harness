import { fileURLToPath, URL } from 'node:url'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// Mirrors DeepSeek Harness' Vite chunk policy: stable Markdown/math/highlight
// dependencies live in vendor, while optional Shiki grammars stay lazy.
const VENDOR_PACKAGES: ReadonlySet<string> = new Set([
  'katex',
  'shiki',
  'mdast-util-from-markdown',
  'mdast-util-gfm',
  'mdast-util-math',
  'micromark-core-commonmark',
  'micromark-extension-gfm',
  'micromark-extension-math',
  'micromark-factory-space',
  'micromark-util-character',
  'micromark-util-classify-character',
  'micromark-util-sanitize-uri',
  'micromark-util-symbol',
  'micromark-util-types',
])

const BOOT_GRAMMAR_FILES = [
  'dist/typescript.mjs',
  'dist/shellscript.mjs',
  'dist/json.mjs',
] as const

function npmPackageOf(id: string): string | undefined {
  const parts = id.split('/node_modules/')
  if (parts.length === 1) return undefined
  const [first, second] = (parts.at(-1) ?? '').split('/')
  if (!first || first.startsWith('.')) return undefined
  return first.startsWith('@') ? second ? `${first}/${second}` : undefined : first
}

export default defineConfig({
  base: '/static/',
  plugins: [react()],
  build: {
    outDir: fileURLToPath(new URL('../app/static', import.meta.url)),
    emptyOutDir: false,
    sourcemap: true,
    rollupOptions: {
      output: {
        chunkFileNames(chunk) {
          if (chunk.name === 'index' || chunk.name === 'vendor') return 'assets/[name]-[hash].js'
          const language = chunk.moduleIds.some(id => id.includes('/node_modules/@shikijs/langs/'))
          return language ? 'assets/langs/[name]-[hash].js' : 'assets/[name]-[hash].js'
        },
        assetFileNames(asset) {
          const name = asset.names[0] ?? ''
          return /\.(woff2?|ttf)$/.test(name)
            ? 'assets/fonts/[name]-[hash][extname]'
            : 'assets/[name]-[hash][extname]'
        },
        manualChunks(id) {
          const packageName = npmPackageOf(id)
          if (!packageName) return undefined
          if (packageName === '@shikijs/langs') {
            return BOOT_GRAMMAR_FILES.some(file => id.endsWith(`/${file}`)) ? 'vendor' : undefined
          }
          return VENDOR_PACKAGES.has(packageName) ? 'vendor' : undefined
        },
      },
    },
  },
  resolve: {
    dedupe: ['react', 'react-dom'],
  },
})
