export interface Span {
  start: number
  end: number
}

export interface Source {
  ref: number
  doc_id: string
  title: string
  doc_status: string
  label: string
  cited: boolean
  spans: Span[]
  snippet: string
}

export type AnswerStatus = 'ok' | 'no_llm' | 'unverified' | 'error'

export interface ChatResponse {
  answer: string
  status: AnswerStatus
  sources: Source[]
}

export interface ChatMessage {
  role: 'user' | 'assistant'
  content: string
  status?: AnswerStatus
  sources?: Source[]
  seconds?: number
}

export interface DocumentInfo {
  id: string
  title: string
  category: string
  status: string
  has_injection: boolean
}

export interface DocumentFull extends DocumentInfo {
  text: string
  injection_spans: Span[]
}

export interface Health {
  documents: number
  llm: boolean
  embeddings: boolean
  model: string | null
}

export interface DocumentFocus {
  docId: string
  spans: Span[]
}
