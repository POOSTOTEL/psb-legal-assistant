<script setup lang="ts">
import { computed, nextTick, ref, watch } from 'vue'
import { api } from '../api'
import type { DocumentFocus, DocumentFull, Span } from '../types'

const props = defineProps<{ focus: DocumentFocus | null }>()
defineEmits<{ close: [] }>()

interface Segment {
  text: string
  kind: 'plain' | 'evidence' | 'injection'
}

const doc = ref<DocumentFull | null>(null)
const loading = ref(false)
const error = ref('')
const body = ref<HTMLElement | null>(null)
const cache = new Map<string, DocumentFull>()

watch(
  () => props.focus,
  async (focus) => {
    error.value = ''
    if (!focus) {
      doc.value = null
      return
    }
    try {
      if (!cache.has(focus.docId)) {
        loading.value = true
        cache.set(focus.docId, await api.document(focus.docId))
      }
      if (props.focus?.docId !== focus.docId) return // пока грузили, открыли другой документ
      doc.value = cache.get(focus.docId)!
      await nextTick()
      const target = body.value?.querySelector('mark.evidence')
      if (target) target.scrollIntoView({ block: 'center', behavior: 'smooth' })
      else body.value?.scrollTo({ top: 0 })
    } catch (e) {
      error.value = e instanceof Error ? e.message : 'Не удалось загрузить документ'
    } finally {
      loading.value = false
    }
  },
  { immediate: true },
)

/** Режет текст на куски: обычный, подтверждающий ответ, исключённая инструкция для ИИ. */
const segments = computed<Segment[]>(() => {
  if (!doc.value) return []
  const text = doc.value.text
  const marks: (Span & { kind: Segment['kind'] })[] = [
    ...(props.focus?.spans ?? []).map((s) => ({ ...s, kind: 'evidence' as const })),
    ...doc.value.injection_spans.map((s) => ({ ...s, kind: 'injection' as const })),
  ].sort((a, b) => a.start - b.start)

  const result: Segment[] = []
  let position = 0
  for (const mark of marks) {
    const start = Math.max(mark.start, position)
    const end = Math.min(mark.end, text.length)
    if (end <= start) continue
    if (start > position) result.push({ text: text.slice(position, start), kind: 'plain' })
    result.push({ text: text.slice(start, end), kind: mark.kind })
    position = end
  }
  if (position < text.length) result.push({ text: text.slice(position), kind: 'plain' })
  return result
})

const evidenceCount = computed(() => segments.value.filter((s) => s.kind === 'evidence').length)
</script>

<template>
  <section class="panel">
    <div v-if="!focus" class="placeholder">
      <h2>Просмотр документа</h2>
      <p>Выберите документ в базе знаний или нажмите на источник под ответом — подтверждающий фрагмент будет подсвечен.</p>
    </div>

    <template v-else>
      <header>
        <div class="heading">
          <h2>{{ doc?.title ?? 'Загрузка…' }}</h2>
          <button class="close" aria-label="Закрыть документ" @click="$emit('close')">✕</button>
        </div>
        <div v-if="doc" class="meta">
          <span class="badge neutral">{{ doc.category }}</span>
          <span v-if="doc.status" class="badge" :class="doc.status === 'утратил силу' ? 'danger' : 'ok'">
            {{ doc.status }}
          </span>
          <span v-if="evidenceCount" class="badge warn">подсвечено фрагментов: {{ evidenceCount }}</span>
        </div>
        <p v-if="doc?.has_injection" class="notice">
          В документе есть текст, адресованный ИИ-ассистенту. Он исключён из поиска и не учитывается в ответах.
        </p>
      </header>

      <p v-if="error" class="error" role="alert">{{ error }}</p>
      <div v-else ref="body" class="body" :class="{ dim: loading }">
        <template v-for="(segment, index) in segments" :key="index">
          <mark v-if="segment.kind === 'evidence'" class="evidence">{{ segment.text }}</mark>
          <mark v-else-if="segment.kind === 'injection'" class="injection" title="Исключено из контекста модели">{{ segment.text }}</mark>
          <span v-else>{{ segment.text }}</span>
        </template>
      </div>
    </template>
  </section>
</template>

<style scoped>
.panel {
  display: flex;
  flex-direction: column;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  overflow: hidden;
}

.placeholder {
  margin: auto;
  max-width: 380px;
  padding: 24px;
  text-align: center;
  color: var(--muted);
}

.placeholder h2 {
  color: var(--text);
  margin: 0 0 6px;
}

header {
  padding: 12px 16px;
  border-bottom: 1px solid var(--border);
  background: var(--surface-2);
}

.heading {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 12px;
}

h2 {
  margin: 0;
  font-size: 16px;
}

.close {
  padding: 2px 8px;
  border-radius: 8px;
  color: var(--muted);
}

.close:hover {
  background: var(--border);
}

.meta {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 8px;
}

.notice {
  margin: 8px 0 0;
  padding: 6px 10px;
  border-radius: 8px;
  background: var(--danger-soft);
  color: var(--danger);
  font-size: 13px;
}

.body {
  flex: 1;
  min-height: 0;
  overflow-y: auto;
  padding: 16px;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  font-size: 14px;
  line-height: 1.65;
}

.body.dim {
  opacity: 0.5;
}

mark.evidence {
  background: var(--mark);
  padding: 2px 0;
  border-radius: 3px;
  box-shadow: 0 0 0 2px var(--mark);
}

mark.injection {
  background: var(--danger-soft);
  color: var(--danger);
  text-decoration: line-through;
}

.error {
  margin: 0;
  padding: 12px 16px;
  color: var(--danger);
}
</style>
