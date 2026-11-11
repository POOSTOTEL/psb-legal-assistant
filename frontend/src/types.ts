export interface Span {
  start: number
  end: number
}

export interface Source {
  ref: number
  doc_id: string
  title: string
  category: string
  doc_status: string
  label: string
  cited: boolean
  spans: Span[]
  snippet: string
}

export interface ChatResponse {
  answer: string
  status: 'ok' | 'no_llm' | 'error'
  sources: Source[]
  timings: Record<string, number>
}

export interface ChatMessage {
  role: 'user' | 'assistant'
  content: string
  status?: ChatResponse['status']
  sources?: Source[]
  seconds?: number
}

export interface DocumentInfo {
  id: string
  title: string
  category: string
  status: string
  chars: number
  has_injection: boolean
}

export interface DocumentFull extends DocumentInfo {
  text: string
  source_line: string
  injection_spans: Span[]
}

export interface Health {
  status: string
  documents: number
  chunks: number
  llm: boolean
  embeddings: boolean
  model: string | null
}

/** Что открыть в панели документа: сам документ и подтверждающие фрагменты. */
export interface DocumentFocus {
  docId: string
  spans: Span[]
}
