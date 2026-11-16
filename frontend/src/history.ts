import type { ChatMessage } from './types'

export interface SavedChat {
  id: string
  title: string
  updatedAt: number
  messages: ChatMessage[]
}

const STORAGE_KEY = 'legal-assistant-chats'
const MAX_CHATS = 30
const TITLE_CHARS = 80

export function loadChats(): SavedChat[] {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '[]')
    return Array.isArray(saved) ? saved : []
  } catch {
    return []
  }
}

export function saveChats(chats: SavedChat[]) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(chats.slice(0, MAX_CHATS)))
  } catch {
    // хранилище недоступно или переполнено: история останется только до перезагрузки
  }
}

// Диалог называется по первому вопросу.
export function chatTitle(messages: ChatMessage[]): string {
  const first = messages.find((message) => message.role === 'user')?.content.trim() ?? 'Диалог'
  return first.length > TITLE_CHARS ? `${first.slice(0, TITLE_CHARS).trimEnd()}...` : first
}

// Сохраняет диалог и ставит его первым в списке.
export function upsertChat(chats: SavedChat[], id: string, messages: ChatMessage[]): SavedChat[] {
  const chat = { id, title: chatTitle(messages), updatedAt: Date.now(), messages }
  return [chat, ...chats.filter((item) => item.id !== id)].slice(0, MAX_CHATS)
}
