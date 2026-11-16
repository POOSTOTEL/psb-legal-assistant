// Разбор ответа ассистента: ссылки на пункты, источники под ответом, варианты уточнения.

import { api } from './api'
import type { DocumentFull, Source, Span } from './types'

export interface AnswerPart {
  text: string
  // номер пункта, если часть является ссылкой
  clause?: string
  // где ссылка стоит в тексте ответа
  position?: number
}

export interface ClarifyOption {
  label: string
  reply: string
}

const CLAUSE_NO = String.raw`\d{1,2}(?:\.\d{1,2}){1,3}`
// "п. 3.1", "пп. 3.1, 3.2 и 3.4", "пунктом 6.2"
const CLAUSE_GROUP = new RegExp(
  String.raw`(?:пп?\.|пункт[а-я]*|подпункт[а-я]*)\s*(?:${CLAUSE_NO}(?:\s*(?:,|и|-)\s*)?)+`,
  'gi',
)
const CONTRACT_TITLE = /([А-ЯЁA-Z]{1,3})-(\d{1,4})-(\d{4})\s+(.+)$/
const DOC_CODE = /[А-ЯЁA-Z]{1,3}-\d+(?:[-/]\d{4})?/g

const cache = new Map<string, Promise<DocumentFull>>()

export function loadDocument(id: string): Promise<DocumentFull> {
  if (!cache.has(id)) {
    const request = api.document(id)
    // неудачную загрузку не запоминаем, чтобы можно было повторить
    request.catch(() => cache.delete(id))
    cache.set(id, request)
  }
  return cache.get(id)!
}

// Делит текст ответа на обычные куски и номера пунктов, по которым можно нажать.
export function splitAnswer(text: string): AnswerPart[] {
  const parts: AnswerPart[] = []
  let position = 0
  for (const group of text.matchAll(CLAUSE_GROUP)) {
    const start = group.index
    for (const number of group[0].matchAll(new RegExp(CLAUSE_NO, 'g'))) {
      const at = start + number.index
      if (at > position) parts.push({ text: text.slice(position, at) })
      parts.push({ text: number[0], clause: number[0], position: at })
      position = at + number[0].length
    }
  }
  if (position < text.length) parts.push({ text: text.slice(position) })
  return parts
}

// Строка документа, с которой начинается пункт с таким номером.
export function findClause(text: string, clause: string): Span | null {
  const escaped = clause.replace(/\./g, String.raw`\.`)
  const match = new RegExp(String.raw`^[^\w\n]?${escaped}\.?\s.*$`, 'm').exec(text)
  return match ? { start: match.index, end: match.index + match[0].length } : null
}

// Как документ могли назвать в ответе: "П-17/2024", "К-12", год редакции.
function mentions(source: Source): string[] {
  const codes = (source.title.match(DOC_CODE) ?? []).map((code) => code.replace(/-(\d{4})$/, '/$1'))
  const years = source.title.match(/\b20\d{2}\b/g) ?? []
  return [...codes, ...years]
}

// Пункт 3.1 есть почти в каждом договоре. Берём документ, который назван в ответе
// ближе всего перед ссылкой, а если такого нет - первый использованный.
export async function resolveClause(
  answer: string,
  sources: Source[],
  clause: string,
  position: number,
): Promise<{ source: Source; span: Span } | null> {
  const before = answer.slice(0, position)
  let best: { source: Source; span: Span; score: number } | null = null
  for (const source of sources.filter((s) => s.cited)) {
    let span: Span | null
    try {
      span = findClause((await loadDocument(source.doc_id)).text, clause)
    } catch {
      continue
    }
    if (!span) continue
    const score = Math.max(-1, ...mentions(source).map((mention) => before.lastIndexOf(mention)))
    if (!best || score > best.score) best = { source, span, score }
  }
  return best
}

// Номера пунктов из ответа по документам: каждая ссылка относится к тому документу,
// который назван в ответе перед ней.
export async function clausesBySource(answer: string, sources: Source[]): Promise<Record<number, string[]>> {
  const result: Record<number, string[]> = {}
  for (const part of splitAnswer(answer)) {
    if (!part.clause) continue
    const found = await resolveClause(answer, sources, part.clause, part.position ?? 0)
    if (!found) continue
    const list = (result[found.source.ref] ??= [])
    if (!list.includes(part.clause)) list.push(part.clause)
  }
  return result
}

// Когда в ответе приведены обе редакции документа, подписываем, какая зачем.
export function editionRoles(answer: string, sources: Source[]): Record<number, string> {
  const roles: Record<number, string> = {}
  if (!/не применя/i.test(answer)) return roles
  const cited = sources.filter((s) => s.cited)
  for (const old of cited.filter((s) => s.doc_status === 'утратил силу')) {
    const family = old.title.slice(0, 20)
    const current = cited.find((s) => s !== old && s.title.startsWith(family))
    if (!current) continue
    roles[old.ref] = 'Действовала на дату события'
    roles[current.ref] = 'Для сравнения'
  }
  return roles
}

// Если ассистент просит уточнить договор, предлагаем готовые варианты ответа.
export function clarifyOptions(answer: string, sources: Source[]): ClarifyOption[] {
  if (!/уточн/i.test(answer)) return []
  const options: ClarifyOption[] = []
  for (const source of sources) {
    const match = source.title.startsWith('Договор') ? CONTRACT_TITLE.exec(source.title) : null
    if (!match) continue
    const number = `${match[1]}-${match[2]}/${match[3]}`
    if (!answer.includes(number) || options.some((option) => option.label.endsWith(number))) continue
    options.push({ label: `${match[4]}, ${number}`, reply: `${match[4]}, договор ${number}` })
  }
  return options.length >= 2 ? options : []
}

// Ответ вместе с названиями документов, редакциями и номерами пунктов.
export function answerWithSources(answer: string, sources: Source[], clauses: Record<number, string[]>): string {
  const lines = sources
    .filter((s) => s.cited)
    .map((source) => {
      const status = source.doc_status ? ` (${source.doc_status})` : ''
      const points = clauses[source.ref]?.length ? `, п. ${clauses[source.ref].join(', ')}` : ''
      return `- ${source.title}${status}${points}`
    })
  return lines.length ? `${answer}\n\nИсточники:\n${lines.join('\n')}` : answer
}
