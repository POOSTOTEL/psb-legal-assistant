import type { ChatMessage, ChatResponse, DocumentFull, DocumentInfo, Health, SearchHit } from './types'

// в модель уходит только хвост диалога, иначе длинная беседа упирается в лимит запроса
const HISTORY_LIMIT = 20

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init)
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    const detail = typeof body?.detail === 'string' ? body.detail : `Ошибка сервера (${response.status})`
    throw new Error(detail)
  }
  return response.json()
}

export const api = {
  health: () => request<Health>('/api/health'),
  documents: () => request<DocumentInfo[]>('/api/documents'),
  document: (id: string) => request<DocumentFull>(`/api/documents/${encodeURIComponent(id)}`),
  search: (query: string, category: string) => {
    const params = new URLSearchParams({ q: query, category })
    return request<SearchHit[]>(`/api/search?${params}`)
  },
  chat: (messages: ChatMessage[]) =>
    request<ChatResponse>('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        messages: messages.slice(-HISTORY_LIMIT).map(({ role, content }) => ({ role, content })),
      }),
    }),
}
