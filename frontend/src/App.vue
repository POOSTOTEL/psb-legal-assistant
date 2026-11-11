<script setup lang="ts">
import { onMounted, ref } from 'vue'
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
const focus = ref<DocumentFocus | null>(null)

onMounted(async () => {
  try {
    ;[health.value, documents.value] = await Promise.all([api.health(), api.documents()])
  } catch (e) {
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
    // Сразу показываем первый подтверждающий документ.
    const first = response.sources.find((s) => s.cited) ?? response.sources[0]
    if (first) focus.value = { docId: first.doc_id, spans: first.spans }
  } catch (e) {
    error.value = e instanceof Error ? e.message : 'Не удалось получить ответ'
    messages.value.pop() // вопрос не отправлен — возвращаем его пользователю
  } finally {
    loading.value = false
  }
}

function reset() {
  messages.value = []
  focus.value = null
  error.value = ''
}
</script>

<template>
  <div class="layout">
    <header class="topbar">
      <div class="brand">
        <span class="logo">§</span>
        <div>
          <strong>Юридический ассистент</strong>
          <small>Ответы только по базе знаний, со ссылками на положения</small>
        </div>
      </div>
      <div class="status" v-if="health">
        <span class="badge neutral">Документов: {{ health.documents }}</span>
        <span class="badge" :class="health.llm ? 'ok' : 'warn'">
          {{ health.llm ? `Модель: ${health.model}` : 'Модель не подключена' }}
        </span>
        <span class="badge" :class="health.embeddings ? 'ok' : 'neutral'">
          {{ health.embeddings ? 'Гибридный поиск' : 'Полнотекстовый поиск' }}
        </span>
      </div>
    </header>

    <main class="columns">
      <DocumentList
        class="col-docs"
        :documents="documents"
        :active-id="focus?.docId ?? null"
        @open="(id) => (focus = { docId: id, spans: [] })"
      />
      <ChatPanel
        class="col-chat"
        :messages="messages"
        :loading="loading"
        :error="error"
        @send="send"
        @reset="reset"
        @open="(f) => (focus = f)"
      />
      <DocumentViewer class="col-viewer" :focus="focus" @close="focus = null" />
    </main>
  </div>
</template>

<style scoped>
.layout {
  display: flex;
  flex-direction: column;
  height: 100%;
}

.topbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 10px 20px;
  background: var(--surface);
  border-bottom: 1px solid var(--border);
}

.brand {
  display: flex;
  align-items: center;
  gap: 12px;
}

.brand small {
  display: block;
  color: var(--muted);
}

.logo {
  display: grid;
  place-items: center;
  width: 38px;
  height: 38px;
  border-radius: 10px;
  background: var(--accent);
  color: #fff;
  font-size: 22px;
  font-weight: 700;
}

.status {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  justify-content: flex-end;
}

.columns {
  flex: 1;
  min-height: 0;
  display: grid;
  grid-template-columns: 260px minmax(360px, 1fr) minmax(360px, 1fr);
  gap: 12px;
  padding: 12px;
}

.columns > * {
  min-height: 0;
}

@media (max-width: 1100px) {
  .columns {
    grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
  }
  .col-docs {
    display: none;
  }
}

@media (max-width: 760px) {
  .columns {
    grid-template-columns: minmax(0, 1fr);
    grid-auto-rows: minmax(60vh, 1fr);
    overflow-y: auto;
  }
  .status {
    display: none;
  }
}
</style>
