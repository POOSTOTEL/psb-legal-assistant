import type { ChatMessage, ChatResponse, DocumentFull, DocumentInfo, Health } from './types'

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init)
  if (!response.ok) {
    let detail = `Ошибка сервера (${response.status})`
    try {
      const body = await response.json()
      if (typeof body.detail === 'string') detail = body.detail
    } catch {
      /* тело не JSON — оставляем общий текст */
    }
    throw new Error(detail)
  }
  return response.json() as Promise<T>
}

export const api = {
  health: () => request<Health>('/api/health'),
  documents: () => request<DocumentInfo[]>('/api/documents'),
  document: (id: string) => request<DocumentFull>(`/api/documents/${encodeURIComponent(id)}`),
  chat: (messages: ChatMessage[]) =>
    request<ChatResponse>('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        messages: messages.map(({ role, content }) => ({ role, content })),
      }),
    }),
}
