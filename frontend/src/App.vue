<script setup lang="ts">
import { BookOpen } from '@lucide/vue'
import { computed, onMounted, onUnmounted, ref } from 'vue'
import { api } from './api'
import logo from './assets/psb-logo-dark.svg'
import ChatHistory from './components/ChatHistory.vue'
import ChatPanel from './components/ChatPanel.vue'
import DocumentList from './components/DocumentList.vue'
import DocumentViewer from './components/DocumentViewer.vue'
import { loadChats, saveChats, upsertChat, type SavedChat } from './history'
import { editionRoles } from './sources'
import type { ChatMessage, DocumentFocus, DocumentInfo, Health } from './types'

const LIST_MIN = 220
const LIST_MAX = 460
const VIEWER_MIN = 320
const CHAT_MIN = 360
const KEY_STEP = 24
const STORAGE_KEY = 'legal-assistant-panels'
const NARROW = '(max-width: 767px)'

const health = ref<Health | null>(null)
const documents = ref<DocumentInfo[]>([])
const messages = ref<ChatMessage[]>([])
const chats = ref<SavedChat[]>(loadChats())
// сохраненный диалог, который сейчас открыт; у нового диалога его еще нет
const chatId = ref<string | null>(null)
const loading = ref(false)
const error = ref('')
const draft = ref('')
// вопрос, на который не удалось получить ответ: его можно отправить повторно
const failed = ref('')
const focus = ref<DocumentFocus | null>(null)
// на узком экране список документов открывается поверх чата
const listOpen = ref(false)

// ширина боковых панелей на широком экране, чат занимает остальное
const listWidth = ref(300)
const viewerWidth = ref(Math.max(VIEWER_MIN, Math.round(window.innerWidth * 0.36)))
const dragging = ref<'list' | 'viewer' | null>(null)

const columns = computed(() => ({
  '--list-width': `${listWidth.value}px`,
  '--viewer-width': `${viewerWidth.value}px`,
}))

function restorePanels() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? 'null')
    if (typeof saved?.list === 'number') listWidth.value = saved.list
    if (typeof saved?.viewer === 'number') viewerWidth.value = saved.viewer
  } catch {
    // без сохраненных размеров остаются значения по умолчанию
  }
  resize('list', listWidth.value)
  resize('viewer', viewerWidth.value)
}

function savePanels() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify({ list: listWidth.value, viewer: viewerWidth.value }))
  } catch {
    // хранилище может быть недоступно, размеры просто не запомнятся
  }
}

function resize(panel: 'list' | 'viewer', width: number) {
  if (panel === 'list') {
    listWidth.value = Math.min(LIST_MAX, Math.max(LIST_MIN, width))
    return
  }
  const room = window.innerWidth - listWidth.value - CHAT_MIN - 48
  viewerWidth.value = Math.min(Math.max(VIEWER_MIN, room), Math.max(VIEWER_MIN, width))
}

function startDrag(panel: 'list' | 'viewer', event: PointerEvent) {
  dragging.value = panel
  ;(event.currentTarget as HTMLElement).setPointerCapture(event.pointerId)
}

function onDrag(event: PointerEvent) {
  if (dragging.value === 'list') resize('list', event.clientX - 12)
  if (dragging.value === 'viewer') resize('viewer', window.innerWidth - event.clientX - 12)
}

function stopDrag() {
  if (!dragging.value) return
  dragging.value = null
  savePanels()
}

function onSplitterKey(panel: 'list' | 'viewer', event: KeyboardEvent) {
  if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return
  event.preventDefault()
  const step = event.key === 'ArrowRight' ? KEY_STEP : -KEY_STEP
  if (panel === 'list') resize('list', listWidth.value + step)
  else resize('viewer', viewerWidth.value - step)
  savePanels()
}

onMounted(async () => {
  restorePanels()
  try {
    ;[health.value, documents.value] = await Promise.all([api.health(), api.documents()])
  } catch {
    error.value = 'Сервер недоступен. Проверьте, что бэкенд запущен на порту 8000.'
  }
})

async function send(text: string) {
  if (loading.value) return
  error.value = ''
  failed.value = ''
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
    rememberChat()
    // сразу показываем документ, на который опирается ответ; для вопроса о прошлом это
    // редакция, действовавшая на дату события
    const roles = editionRoles(response.answer, response.sources)
    const cited = response.sources.filter((s) => s.cited)
    const first = cited.find((s) => roles[s.ref] === 'Действовала на дату события') ?? cited[0]
    // на узком экране документ открылся бы поверх ответа, поэтому там ждем нажатия
    if (first && !window.matchMedia(NARROW).matches) {
      focus.value = { docId: first.doc_id, spans: first.spans, role: roles[first.ref] }
    }
  } catch (e) {
    error.value = e instanceof Error ? e.message : 'Не удалось получить ответ'
    messages.value.pop()
    failed.value = text
  } finally {
    loading.value = false
  }
}

function retry() {
  if (failed.value) send(failed.value)
}

function openDocument(target: DocumentFocus) {
  focus.value = target
  listOpen.value = false
}

function onKeydown(event: KeyboardEvent) {
  if (event.key !== 'Escape') return
  if (listOpen.value) listOpen.value = false
  else if (window.matchMedia(NARROW).matches) focus.value = null
}

onMounted(() => window.addEventListener('keydown', onKeydown))
onUnmounted(() => window.removeEventListener('keydown', onKeydown))

function rememberChat() {
  chatId.value ??= crypto.randomUUID()
  chats.value = upsertChat(chats.value, chatId.value, messages.value)
  saveChats(chats.value)
}

function openChat(chat: SavedChat) {
  if (loading.value) return
  reset()
  chatId.value = chat.id
  messages.value = chat.messages.map((message) => ({ ...message }))
  listOpen.value = false
}

function removeChat(id: string) {
  chats.value = chats.value.filter((chat) => chat.id !== id)
  saveChats(chats.value)
  if (chatId.value === id) reset()
}

function reset() {
  messages.value = []
  chatId.value = null
  focus.value = null
  error.value = ''
  failed.value = ''
}
</script>

<template>
  <div class="flex h-full flex-col">
    <header class="flex items-center justify-between gap-3 bg-brand px-5 py-1.5 text-white max-md:px-3">
      <div class="flex min-w-0 items-center gap-2">
        <img :src="logo" alt="ПСБ" class="h-12 w-auto shrink-0" />
        <span class="h-6 w-px shrink-0 bg-white/30" aria-hidden="true" />
        <strong class="truncate text-[15px] font-semibold">Юридический ассистент</strong>
      </div>
      <button
        class="flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg border border-white/40 px-2.5 py-1.5 text-[13px] font-semibold hover:bg-white/10 wide:hidden"
        :aria-expanded="listOpen"
        @click="listOpen = true"
      >
        <BookOpen :size="16" />
        База и история
      </button>
      <div v-if="health" class="flex flex-wrap justify-end gap-1.5 text-xs max-wide:hidden">
        <span class="rounded-full bg-white/12 px-2.5 py-0.5">Документов: {{ health.documents }}</span>
        <span class="rounded-full bg-white/12 px-2.5 py-0.5">
          {{ health.llm ? `Модель: ${health.model}` : 'Модель не подключена' }}
        </span>
        <span class="rounded-full bg-white/12 px-2.5 py-0.5">
          {{ health.embeddings ? 'Гибридный поиск' : 'Полнотекстовый поиск' }}
        </span>
      </div>
    </header>

    <main
      class="flex min-h-0 flex-1 p-3 *:min-h-0 max-wide:gap-3"
      :style="columns"
      @pointermove="onDrag"
      @pointerup="stopDrag"
      @pointercancel="stopDrag"
    >
      <div
        class="wide:w-(--list-width) wide:shrink-0 max-wide:fixed max-wide:inset-0 max-wide:z-20"
        :class="listOpen ? 'max-wide:flex' : 'max-wide:hidden'"
      >
        <div class="flex h-full min-h-0 flex-col gap-3 max-wide:w-80 max-wide:max-w-[85vw] max-wide:gap-0 max-wide:bg-surface">
          <ChatHistory
            class="max-h-[36%] shrink-0 max-wide:rounded-none max-wide:border-x-0 max-wide:border-t-0"
            :chats="chats"
            :active-id="chatId"
            @open="openChat"
            @remove="removeChat"
          />
          <DocumentList
            class="min-h-0 flex-1 max-wide:rounded-none max-wide:border-0"
            :documents="documents"
            :active-id="focus?.docId ?? null"
            @open="openDocument"
            @close="listOpen = false"
          />
        </div>
        <button class="flex-1 cursor-default bg-brand-deep/40 wide:hidden" aria-label="Закрыть панель" @click="listOpen = false" />
      </div>

      <div
        class="splitter max-wide:hidden"
        role="separator"
        aria-orientation="vertical"
        aria-label="Ширина базы знаний"
        tabindex="0"
        :data-active="dragging === 'list'"
        @pointerdown="startDrag('list', $event)"
        @keydown="onSplitterKey('list', $event)"
      />

      <ChatPanel
        v-model:draft="draft"
        class="min-w-0 flex-1"
        :messages="messages"
        :loading="loading"
        :error="error"
        :can-retry="!!failed"
        @send="send"
        @retry="retry"
        @reset="reset"
        @open="(f) => (focus = f)"
      />

      <div
        class="splitter max-wide:hidden"
        role="separator"
        aria-orientation="vertical"
        aria-label="Ширина просмотра документа"
        tabindex="0"
        :data-active="dragging === 'viewer'"
        @pointerdown="startDrag('viewer', $event)"
        @keydown="onSplitterKey('viewer', $event)"
      />

      <!-- на узком экране документ открывается на весь экран поверх чата -->
      <DocumentViewer
        class="wide:w-(--viewer-width) wide:shrink-0 max-wide:min-w-0 max-wide:flex-1 max-md:fixed max-md:inset-0 max-md:z-30 max-md:rounded-none max-md:border-0"
        :class="{ 'max-md:hidden': !focus }"
        :focus="focus"
        @close="focus = null"
      />
    </main>
  </div>
</template>
