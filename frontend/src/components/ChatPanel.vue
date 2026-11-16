<script setup lang="ts">
import { Check, Copy, RotateCw } from '@lucide/vue'
import { nextTick, reactive, ref, watch } from 'vue'
import {
  answerWithSources,
  clarifyOptions,
  clausesBySource,
  editionRoles,
  findClause,
  loadDocument,
  resolveClause,
  splitAnswer,
} from '../sources'
import type { ChatMessage, DocumentFocus, Source } from '../types'

const props = defineProps<{ messages: ChatMessage[]; loading: boolean; error: string; canRetry: boolean }>()
const emit = defineEmits<{ send: [text: string]; reset: []; retry: []; open: [focus: DocumentFocus] }>()

const examples = [
  'Какая арендная плата по договору с ООО "Северный Склад" и до какого числа её нужно вносить?',
  'Договор на 12 млн рублей заключали в августе 2024 года. Нужно ли было одобрение генерального директора?',
  'Какой максимальный срок испытания можно установить главному бухгалтеру?',
  'Какой размер пособия по беременности и родам?',
]

const COPIED_MS = 2000

const draft = defineModel<string>('draft', { default: '' })
const scroller = ref<HTMLElement | null>(null)
// номера пунктов по каждому использованному документу: ключ - номер сообщения
const clauses = reactive<Record<number, Record<number, string[]>>>({})
const copied = ref<number | null>(null)

watch(
  () => [props.messages.length, props.loading],
  async () => {
    props.messages.forEach((message, index) => {
      if (message.role !== 'assistant' || !message.sources || clauses[index]) return
      clauses[index] = {}
      clausesBySource(message.content, message.sources).then((found) => (clauses[index] = found))
    })
    if (!props.messages.length) Object.keys(clauses).forEach((key) => delete clauses[Number(key)])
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

function cited(message: ChatMessage): Source[] {
  return (message.sources ?? []).filter((source) => source.cited)
}

function others(message: ChatMessage): Source[] {
  return (message.sources ?? []).filter((source) => !source.cited)
}

function role(message: ChatMessage, source: Source): string | undefined {
  return editionRoles(message.content, message.sources ?? [])[source.ref]
}

function open(message: ChatMessage, source: Source) {
  emit('open', { docId: source.doc_id, spans: source.spans, role: role(message, source) })
}

// Нажатие на номер пункта: открываем документ и подсвечиваем именно этот пункт.
async function openClause(message: ChatMessage, clause: string, position: number) {
  const found = await resolveClause(message.content, message.sources ?? [], clause, position)
  if (found) emit('open', { docId: found.source.doc_id, spans: [found.span], role: role(message, found.source) })
}

async function openSourceClause(message: ChatMessage, source: Source, clause: string) {
  const span = findClause((await loadDocument(source.doc_id)).text, clause)
  emit('open', { docId: source.doc_id, spans: span ? [span] : source.spans, role: role(message, source) })
}

function options(index: number) {
  const message = props.messages[index]
  // кнопки нужны только под последним ответом, пока пользователь не ответил
  if (index !== props.messages.length - 1 || props.loading) return []
  return clarifyOptions(message.content, message.sources ?? [])
}

async function copy(index: number) {
  const message = props.messages[index]
  const text = answerWithSources(message.content, message.sources ?? [], clauses[index] ?? {})
  try {
    await navigator.clipboard.writeText(text)
  } catch {
    return
  }
  copied.value = index
  setTimeout(() => {
    if (copied.value === index) copied.value = null
  }, COPIED_MS)
}
</script>

<template>
  <section class="panel flex flex-col overflow-hidden">
    <div ref="scroller" class="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto p-4">
      <div v-if="!messages.length" class="m-auto max-w-[520px] text-center">
        <h2 class="mb-1 text-lg">Задайте вопрос по документам</h2>
        <p class="mb-2 text-muted">Ассистент отвечает только по базе знаний и показывает пункт, на который опирается.</p>
        <button
          v-for="example in examples"
          :key="example"
          class="mt-2 block w-full rounded-[10px] border border-line bg-surface-2 px-3 py-2.5 text-left hover:border-accent"
          @click="emit('send', example)"
        >
          {{ example }}
        </button>
      </div>

      <article
        v-for="(message, index) in messages"
        :key="index"
        class="flex"
        :class="{ 'justify-end': message.role === 'user' }"
      >
        <div
          class="max-w-[88%] rounded-[14px] border px-3.5 py-2.5"
          :class="message.role === 'user' ? 'border-brand bg-brand text-white' : 'border-line bg-surface-2'"
        >
          <span v-if="message.status === 'no_llm'" class="badge badge-warn mb-1.5">модель не подключена</span>
          <span v-if="message.status === 'error'" class="badge badge-danger mb-1.5">техническая ошибка</span>
          <span v-if="message.status === 'unverified'" class="badge badge-warn mb-1.5">ответ не прошёл проверку</span>

          <p v-if="message.role === 'user'" class="whitespace-pre-wrap wrap-anywhere">{{ message.content }}</p>
          <p v-else class="whitespace-pre-wrap wrap-anywhere">
            <template v-for="(part, at) in splitAnswer(message.content)" :key="at">
              <button
                v-if="part.clause && cited(message).length"
                class="ref-link"
                :title="`Открыть пункт ${part.clause} в документе`"
                @click="openClause(message, part.clause, part.position ?? 0)"
              >
                {{ part.text }}
              </button>
              <template v-else>{{ part.text }}</template>
            </template>
          </p>

          <div v-if="options(index).length" class="mt-2.5 flex flex-wrap gap-1.5">
            <button v-for="option in options(index)" :key="option.label" class="btn" @click="emit('send', option.reply)">
              {{ option.label }}
            </button>
          </div>

          <div v-if="cited(message).length" class="mt-2.5 flex flex-col gap-1.5 border-t border-dashed border-line pt-2">
            <h4 class="text-xs uppercase tracking-wide text-muted">Подтверждающие документы</h4>
            <div
              v-for="source in cited(message)"
              :key="source.ref"
              class="flex flex-wrap items-center gap-1.5 rounded-lg border border-ok bg-surface px-2.5 py-1.5 text-[13px]"
            >
              <button class="min-w-40 flex-1 text-left hover:text-accent" :title="source.snippet" @click="open(message, source)">
                {{ source.title }}
              </button>
              <button
                v-for="clause in clauses[index]?.[source.ref] ?? []"
                :key="clause"
                class="badge badge-neutral hover:bg-accent hover:text-white"
                :title="`Открыть пункт ${clause}`"
                @click="openSourceClause(message, source, clause)"
              >
                п. {{ clause }}
              </button>
              <span v-if="role(message, source)" class="badge badge-ok">{{ role(message, source) }}</span>
              <span v-else-if="source.doc_status === 'утратил силу'" class="badge badge-danger">утратил силу</span>
            </div>
          </div>

          <details v-if="others(message).length" class="mt-2 text-[13px]">
            <summary class="cursor-pointer rounded text-muted hover:text-ink">
              Другие результаты поиска: {{ others(message).length }}
            </summary>
            <div class="mt-1.5 flex flex-col gap-1.5">
              <button
                v-for="source in others(message)"
                :key="source.ref"
                class="flex flex-wrap items-center gap-1.5 rounded-lg border border-line bg-surface px-2.5 py-1.5 text-left hover:border-accent"
                :title="source.snippet"
                @click="open(message, source)"
              >
                <span class="min-w-40 flex-1">{{ source.label ? `${source.title}, ${source.label}` : source.title }}</span>
                <span v-if="source.doc_status === 'утратил силу'" class="badge badge-danger">утратил силу</span>
              </button>
            </div>
          </details>

          <div v-if="message.role === 'assistant'" class="mt-1.5 flex items-center justify-between gap-2 text-muted">
            <small>{{ message.seconds ? `${message.seconds.toFixed(1)} с` : '' }}</small>
            <button
              v-if="message.status !== 'error'"
              class="flex items-center gap-1 rounded px-1 py-0.5 text-xs hover:bg-line hover:text-ink"
              @click="copy(index)"
            >
              <component :is="copied === index ? Check : Copy" :size="13" />
              {{ copied === index ? 'Скопировано' : 'Скопировать со ссылками' }}
            </button>
          </div>
        </div>
      </article>

      <article v-if="loading" class="flex">
        <div class="max-w-[88%] rounded-[14px] border border-line bg-surface-2 px-3.5 py-2.5 text-muted" role="status">
          Ищу положения в базе знаний<span class="wait-dots" aria-hidden="true"
            ><span>.</span><span>.</span><span>.</span></span
          >
        </div>
      </article>
    </div>

    <div v-if="error" class="flex flex-wrap items-center gap-3 bg-danger-soft px-4 py-2 text-danger" role="alert">
      <span class="min-w-40 flex-1">{{ error }}</span>
      <button v-if="canRetry" class="btn flex items-center gap-1.5" @click="emit('retry')">
        <RotateCw :size="14" />
        Повторить
      </button>
    </div>

    <form class="flex gap-2.5 border-t border-line bg-surface-2 p-3" @submit.prevent="submit">
      <textarea
        v-model="draft"
        rows="2"
        placeholder="Например: до какого числа вносится арендная плата по договору А-08/2024?"
        aria-label="Вопрос ассистенту"
        class="flex-1 resize-none rounded-[10px] border border-line bg-surface px-3 py-2.5"
        @keydown="onKeydown"
      />
      <div class="flex flex-col gap-1.5">
        <button type="submit" class="btn-primary" :disabled="loading || !draft.trim()">Отправить</button>
        <button type="button" class="btn" :disabled="loading || !messages.length" @click="emit('reset')">
          Новый диалог
        </button>
      </div>
    </form>
  </section>
</template>
