<script setup lang="ts">
import { BookOpen } from '@lucide/vue'
import { onMounted, onUnmounted, ref } from 'vue'
import { api } from './api'
import ChatPanel from './components/ChatPanel.vue'
import DocumentList from './components/DocumentList.vue'
import DocumentViewer from './components/DocumentViewer.vue'
import type { ChatMessage, DocumentFocus, DocumentInfo, Health } from './types'

const health = ref<Health | null>(null)
const documents = ref<DocumentInfo[]>([])
const messages = ref<ChatMessage[]>([])
const loading = ref(false)
const error = ref('')
const draft = ref('')
const focus = ref<DocumentFocus | null>(null)
// на узком экране список документов открывается поверх чата
const listOpen = ref(false)

onMounted(async () => {
  try {
    ;[health.value, documents.value] = await Promise.all([api.health(), api.documents()])
  } catch {
    error.value = 'Сервер недоступен. Проверьте, что бэкенд запущен на порту 8000.'
  }
})

async function send(text: string) {
  if (loading.value) return
  error.value = ''
  messages.value.push({ role: 'user', content: text })
  loading.value = true
  const started = performance.now()
  try {
    const response = await api.chat(messages.value)
    messages.value.push({
      role: 'assistant',
      content: response.answer,
      status: response.status,
      sources: response.sources,
      seconds: (performance.now() - started) / 1000,
    })
    const first = response.sources.find((s) => s.cited) ?? response.sources[0]
    if (first) focus.value = { docId: first.doc_id, spans: first.spans }
  } catch (e) {
    error.value = e instanceof Error ? e.message : 'Не удалось получить ответ'
    messages.value.pop()
    // вопрос не ушел, возвращаем его в поле ввода
    if (!draft.value) draft.value = text
  } finally {
    loading.value = false
  }
}

function openDocument(target: DocumentFocus) {
  focus.value = target
  listOpen.value = false
}

function onKeydown(event: KeyboardEvent) {
  if (event.key === 'Escape') listOpen.value = false
}

onMounted(() => window.addEventListener('keydown', onKeydown))
onUnmounted(() => window.removeEventListener('keydown', onKeydown))

function reset() {
  messages.value = []
  focus.value = null
  error.value = ''
}
</script>

<template>
  <div class="flex h-full flex-col">
    <header class="flex items-center justify-between gap-3 border-b border-line bg-surface px-5 py-2.5 max-md:px-3">
      <div class="flex min-w-0 items-center gap-3">
        <span class="grid size-[38px] shrink-0 place-items-center rounded-[10px] bg-accent text-[15px] font-bold text-white">ЮА</span>
        <strong class="truncate">Юридический ассистент</strong>
      </div>
      <button
        class="flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg border border-line px-2.5 py-1.5 text-[13px] font-semibold hover:border-accent wide:hidden"
        :aria-expanded="listOpen"
        @click="listOpen = true"
      >
        <BookOpen :size="16" />
        База знаний
      </button>
      <div v-if="health" class="flex flex-wrap justify-end gap-1.5 max-wide:hidden">
        <span class="badge badge-neutral">Документов: {{ health.documents }}</span>
        <span class="badge" :class="health.llm ? 'badge-ok' : 'badge-warn'">
          {{ health.llm ? `Модель: ${health.model}` : 'Модель не подключена' }}
        </span>
        <span class="badge" :class="health.embeddings ? 'badge-ok' : 'badge-neutral'">
          {{ health.embeddings ? 'Гибридный поиск' : 'Полнотекстовый поиск' }}
        </span>
      </div>
    </header>

    <main
      class="grid min-h-0 flex-1 grid-cols-[300px_minmax(360px,1fr)_minmax(360px,1fr)] gap-3 p-3 *:min-h-0 max-wide:grid-cols-2 max-md:auto-rows-[minmax(60vh,1fr)] max-md:grid-cols-1 max-md:overflow-y-auto"
    >
      <div class="max-wide:fixed max-wide:inset-0 max-wide:z-20" :class="listOpen ? 'max-wide:flex' : 'max-wide:hidden'">
        <DocumentList
          class="h-full max-wide:w-80 max-wide:max-w-[85vw] max-wide:rounded-none max-wide:border-y-0 max-wide:border-l-0"
          :documents="documents"
          :active-id="focus?.docId ?? null"
          @open="openDocument"
          @close="listOpen = false"
        />
        <button class="flex-1 cursor-default bg-ink/40 wide:hidden" aria-label="Закрыть базу знаний" @click="listOpen = false" />
      </div>
      <ChatPanel
        v-model:draft="draft"
        :messages="messages"
        :loading="loading"
        :error="error"
        @send="send"
        @reset="reset"
        @open="(f) => (focus = f)"
      />
      <DocumentViewer :focus="focus" @close="focus = null" />
    </main>
  </div>
</template>
