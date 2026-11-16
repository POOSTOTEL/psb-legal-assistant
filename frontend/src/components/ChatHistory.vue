<script setup lang="ts">
import { Trash2 } from '@lucide/vue'
import type { SavedChat } from '../history'

defineProps<{ chats: SavedChat[]; activeId: string | null }>()
const emit = defineEmits<{ open: [chat: SavedChat]; remove: [id: string] }>()

const dateFormat = new Intl.DateTimeFormat('ru', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })

function answers(chat: SavedChat) {
  return chat.messages.filter((message) => message.role === 'assistant').length
}
</script>

<template>
  <aside class="panel flex flex-col overflow-hidden p-3">
    <div class="mb-1.5 flex items-center justify-between">
      <h2 class="text-base">История диалогов</h2>
      <span v-if="chats.length" class="text-xs text-muted">{{ chats.length }}</span>
    </div>

    <p v-if="!chats.length" class="text-[13px] text-muted">Диалоги появятся здесь после первого ответа.</p>

    <ul v-else class="min-h-0 flex-1 overflow-y-auto">
      <li v-for="chat in chats" :key="chat.id" class="group flex items-start gap-1">
        <button
          class="flex min-w-0 flex-1 flex-col items-start gap-0.5 rounded-lg px-2 py-1.5 text-left text-[13px] hover:bg-surface-2"
          :class="{ 'bg-accent-soft! text-accent': chat.id === activeId }"
          @click="emit('open', chat)"
        >
          <span class="line-clamp-2 font-semibold">{{ chat.title }}</span>
          <span class="text-xs text-muted">{{ dateFormat.format(chat.updatedAt) }}, ответов: {{ answers(chat) }}</span>
        </button>
        <button
          class="mt-1 rounded p-1 text-muted opacity-0 hover:bg-line hover:text-danger focus-visible:opacity-100 group-hover:opacity-100"
          :aria-label="`Удалить диалог: ${chat.title}`"
          @click="emit('remove', chat.id)"
        >
          <Trash2 :size="14" />
        </button>
      </li>
    </ul>
  </aside>
</template>
