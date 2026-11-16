<script setup lang="ts">
import { ArrowLeft, X } from '@lucide/vue'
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
      // пока грузили, могли открыть другой документ
      if (props.focus?.docId !== focus.docId) return
      doc.value = cache.get(focus.docId)!
      await nextTick()
      const target = body.value?.querySelector('[data-evidence]')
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

// у законов в заголовке кодекс и статья, у остальных название документа
const heading = computed(() => {
  if (!doc.value) return 'Загрузка...'
  return doc.value.subtitle ? `${doc.value.group}, ${doc.value.name}` : doc.value.title
})
</script>

<template>
  <section class="panel flex flex-col overflow-hidden">
    <div v-if="!focus" class="m-auto max-w-[380px] p-6 text-center text-muted">
      <h2 class="mb-1.5 text-lg text-ink">Просмотр документа</h2>
      <p>Выберите документ в базе знаний или нажмите на источник под ответом.</p>
    </div>

    <template v-else>
      <header class="border-b border-line bg-surface-2 px-4 py-3">
        <button class="btn mb-2.5 flex items-center gap-1.5 md:hidden" @click="$emit('close')">
          <ArrowLeft :size="15" />
          Назад к ответу
        </button>
        <div class="flex items-start justify-between gap-3">
          <div>
            <h2 class="text-base">{{ heading }}</h2>
            <p v-if="doc?.subtitle" class="text-[13px] text-muted">{{ doc.subtitle }}</p>
          </div>
          <button
            class="rounded-lg p-1 text-muted hover:bg-line max-md:hidden"
            aria-label="Закрыть документ"
            @click="$emit('close')"
          >
            <X :size="16" />
          </button>
        </div>
        <div v-if="doc" class="mt-2 flex flex-wrap gap-1.5">
          <span class="badge badge-neutral">{{ doc.category }}</span>
          <span v-if="doc.status" class="badge" :class="doc.status === 'утратил силу' ? 'badge-danger' : 'badge-ok'">
            {{ doc.status }}
          </span>
          <span v-if="focus.role" class="badge badge-neutral">{{ focus.role }}</span>
          <span v-if="evidenceCount" class="badge badge-warn">подсвечено фрагментов: {{ evidenceCount }}</span>
        </div>
        <p v-if="doc?.has_injection" class="mt-2 rounded-lg bg-danger-soft px-2.5 py-1.5 text-[13px] text-danger">
          В документе есть текст, адресованный ИИ-ассистенту. Он исключён из поиска и не учитывается в ответах.
        </p>
      </header>

      <p v-if="error" class="px-4 py-3 text-danger" role="alert">{{ error }}</p>
      <div
        v-else
        ref="body"
        class="min-h-0 flex-1 overflow-y-auto whitespace-pre-wrap wrap-anywhere p-4 text-sm leading-[1.65]"
        :class="{ 'opacity-50': loading }"
      >
        <template v-for="(segment, index) in segments" :key="index">
          <mark
            v-if="segment.kind === 'evidence'"
            data-evidence
            class="rounded-[3px] bg-mark py-0.5 shadow-[0_0_0_2px_var(--color-mark)] outline-1 outline-offset-2 outline-action/60"
            >{{ segment.text }}</mark
          >
          <mark
            v-else-if="segment.kind === 'injection'"
            class="bg-danger-soft text-danger line-through"
            title="Исключено из контекста модели"
            >{{ segment.text }}</mark
          >
          <span v-else>{{ segment.text }}</span>
        </template>
      </div>
    </template>
  </section>
</template>
