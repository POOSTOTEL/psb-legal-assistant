<script setup lang="ts">
import { nextTick, ref, watch } from 'vue'
import type { ChatMessage, DocumentFocus, Source } from '../types'

const props = defineProps<{ messages: ChatMessage[]; loading: boolean; error: string }>()
const emit = defineEmits<{ send: [text: string]; reset: []; open: [focus: DocumentFocus] }>()

const examples = [
  'Какая арендная плата по договору с ООО «Северный Склад» и до какого числа её нужно вносить?',
  'Договор на 12 млн рублей заключали в августе 2024 года. Нужно ли было одобрение генерального директора?',
  'Какой максимальный срок испытания можно установить главному бухгалтеру?',
  'Какой размер пособия по беременности и родам?',
]

const draft = ref('')
const scroller = ref<HTMLElement | null>(null)

watch(
  () => [props.messages.length, props.loading],
  async () => {
    await nextTick()
    scroller.value?.scrollTo({ top: scroller.value.scrollHeight, behavior: 'smooth' })
  },
)

function submit() {
  const text = draft.value.trim()
  if (!text || props.loading) return
  draft.value = ''
  emit('send', text)
}

function onKeydown(event: KeyboardEvent) {
  if (event.key === 'Enter' && !event.shiftKey) {
    event.preventDefault()
    submit()
  }
}

function open(source: Source) {
  emit('open', { docId: source.doc_id, spans: source.spans })
}

function sourceLabel(source: Source) {
  return source.label ? `${source.title} · ${source.label}` : source.title
}
</script>

<template>
  <section class="panel">
    <div ref="scroller" class="messages">
      <div v-if="!messages.length" class="welcome">
        <h2>Задайте вопрос по документам</h2>
        <p>
          Ассистент отвечает только на основании базы знаний, указывает документ и пункт и прямо
          сообщает, если сведений недостаточно.
        </p>
        <button v-for="example in examples" :key="example" class="example" @click="emit('send', example)">
          {{ example }}
        </button>
      </div>

      <article v-for="(message, index) in messages" :key="index" class="message" :class="message.role">
        <div class="bubble">
          <span v-if="message.status === 'no_llm'" class="badge warn">модель не подключена</span>
          <span v-if="message.status === 'error'" class="badge danger">техническая ошибка</span>
          <p>{{ message.content }}</p>

          <div v-if="message.sources?.length" class="sources">
            <h4>
              {{ message.sources.some((s) => s.cited) ? 'Подтверждающие документы' : 'Найденные фрагменты' }}
            </h4>
            <button
              v-for="source in message.sources"
              :key="source.ref"
              class="source"
              :class="{ cited: source.cited }"
              :title="source.snippet"
              @click="open(source)"
            >
              <span class="source-title">{{ sourceLabel(source) }}</span>
              <span v-if="source.doc_status === 'утратил силу'" class="badge danger">утратил силу</span>
              <span v-if="source.cited" class="badge ok">использован в ответе</span>
            </button>
          </div>
          <small v-if="message.seconds" class="time">{{ message.seconds.toFixed(1) }} с</small>
        </div>
      </article>

      <article v-if="loading" class="message assistant">
        <div class="bubble typing">Ищу положения в базе знаний…</div>
      </article>
    </div>

    <p v-if="error" class="error" role="alert">{{ error }}</p>

    <form class="composer" @submit.prevent="submit">
      <textarea
        v-model="draft"
        rows="2"
        placeholder="Например: до какого числа вносится арендная плата по договору А-08/2024?"
        aria-label="Вопрос ассистенту"
        @keydown="onKeydown"
      />
      <div class="actions">
        <button type="submit" class="primary" :disabled="loading || !draft.trim()">Отправить</button>
        <button type="button" class="ghost" :disabled="loading || !messages.length" @click="emit('reset')">
          Новый диалог
        </button>
      </div>
    </form>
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

.messages {
  flex: 1;
  min-height: 0;
  overflow-y: auto;
  padding: 16px;
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.welcome {
  margin: auto;
  max-width: 520px;
  text-align: center;
}

.welcome h2 {
  margin: 0 0 6px;
}

.welcome p {
  color: var(--muted);
  margin: 0 0 14px;
}

.example {
  display: block;
  width: 100%;
  text-align: left;
  margin-top: 8px;
  padding: 10px 12px;
  border: 1px solid var(--border);
  border-radius: 10px;
  background: var(--surface-2);
}

.example:hover {
  border-color: var(--accent);
}

.message {
  display: flex;
}

.message.user {
  justify-content: flex-end;
}

.bubble {
  max-width: 88%;
  padding: 10px 14px;
  border-radius: 14px;
  background: var(--surface-2);
  border: 1px solid var(--border);
}

.user .bubble {
  background: var(--accent);
  border-color: var(--accent);
  color: #fff;
}

.bubble p {
  margin: 0;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}

.bubble .badge {
  margin-bottom: 6px;
}

.typing {
  color: var(--muted);
  font-style: italic;
}

.sources {
  margin-top: 10px;
  padding-top: 8px;
  border-top: 1px dashed var(--border);
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.sources h4 {
  margin: 0;
  font-size: 12px;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--muted);
}

.source {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
  text-align: left;
  padding: 6px 10px;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: var(--surface);
  font-size: 13.5px;
}

.source:hover {
  border-color: var(--accent);
}

.source.cited {
  border-color: var(--ok);
}

.source-title {
  flex: 1;
  min-width: 160px;
}

.time {
  display: block;
  margin-top: 6px;
  color: var(--muted);
}

.error {
  margin: 0;
  padding: 8px 16px;
  background: var(--danger-soft);
  color: var(--danger);
}

.composer {
  display: flex;
  gap: 10px;
  padding: 12px;
  border-top: 1px solid var(--border);
  background: var(--surface-2);
}

textarea {
  flex: 1;
  resize: none;
  font: inherit;
  padding: 10px 12px;
  border-radius: 10px;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--text);
}

.actions {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.primary,
.ghost {
  padding: 8px 14px;
  border-radius: 10px;
  font-weight: 600;
}

.primary {
  background: var(--accent);
  color: #fff;
}

.ghost {
  border: 1px solid var(--border);
  background: var(--surface);
  font-size: 13px;
}

button:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}
</style>
