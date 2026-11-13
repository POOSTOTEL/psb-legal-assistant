<script setup lang="ts">
import { nextTick, ref, watch } from 'vue'
import type { ChatMessage, DocumentFocus, Source } from '../types'

const props = defineProps<{ messages: ChatMessage[]; loading: boolean; error: string }>()
const emit = defineEmits<{ send: [text: string]; reset: []; open: [focus: DocumentFocus] }>()

const examples = [
  'Какая арендная плата по договору с ООО "Северный Склад" и до какого числа её нужно вносить?',
  'Договор на 12 млн рублей заключали в августе 2024 года. Нужно ли было одобрение генерального директора?',
  'Какой максимальный срок испытания можно установить главному бухгалтеру?',
  'Какой размер пособия по беременности и родам?',
]

const draft = defineModel<string>('draft', { default: '' })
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
  return source.label ? `${source.title}, ${source.label}` : source.title
}
</script>

<template>
  <section class="panel flex flex-col overflow-hidden">
    <div ref="scroller" class="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto p-4">
      <div v-if="!messages.length" class="m-auto max-w-[520px] text-center">
        <h2 class="mb-1.5 text-lg font-bold">Задайте вопрос по документам</h2>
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
          :class="message.role === 'user' ? 'border-accent bg-accent text-white' : 'border-line bg-surface-2'"
        >
          <span v-if="message.status === 'no_llm'" class="badge badge-warn mb-1.5">модель не подключена</span>
          <span v-if="message.status === 'error'" class="badge badge-danger mb-1.5">техническая ошибка</span>
          <span v-if="message.status === 'unverified'" class="badge badge-warn mb-1.5">ответ не прошёл проверку</span>
          <p class="whitespace-pre-wrap wrap-anywhere">{{ message.content }}</p>

          <div v-if="message.sources?.length" class="mt-2.5 flex flex-col gap-1.5 border-t border-dashed border-line pt-2">
            <h4 class="text-xs uppercase tracking-wide text-muted">
              {{ message.sources.some((s) => s.cited) ? 'Подтверждающие документы' : 'Найденные фрагменты' }}
            </h4>
            <button
              v-for="source in message.sources"
              :key="source.ref"
              class="flex flex-wrap items-center gap-1.5 rounded-lg border bg-surface px-2.5 py-1.5 text-left text-[13.5px] hover:border-accent"
              :class="source.cited ? 'border-ok' : 'border-line'"
              :title="source.snippet"
              @click="open(source)"
            >
              <span class="min-w-40 flex-1">{{ sourceLabel(source) }}</span>
              <span v-if="source.doc_status === 'утратил силу'" class="badge badge-danger">утратил силу</span>
              <span v-if="source.cited" class="badge badge-ok">использован в ответе</span>
            </button>
          </div>
          <small v-if="message.seconds" class="mt-1.5 block text-muted">{{ message.seconds.toFixed(1) }} с</small>
        </div>
      </article>

      <article v-if="loading" class="flex">
        <div class="max-w-[88%] rounded-[14px] border border-line bg-surface-2 px-3.5 py-2.5 italic text-muted">
          Ищу положения в базе знаний...
        </div>
      </article>
    </div>

    <p v-if="error" class="bg-danger-soft px-4 py-2 text-danger" role="alert">{{ error }}</p>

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
        <button
          type="submit"
          class="rounded-[10px] bg-accent px-3.5 py-2 font-semibold text-white disabled:cursor-not-allowed disabled:opacity-50"
          :disabled="loading || !draft.trim()"
        >
          Отправить
        </button>
        <button
          type="button"
          class="rounded-[10px] border border-line bg-surface px-3.5 py-2 text-[13px] font-semibold disabled:cursor-not-allowed disabled:opacity-50"
          :disabled="loading || !messages.length"
          @click="emit('reset')"
        >
          Новый диалог
        </button>
      </div>
    </form>
  </section>
</template>
