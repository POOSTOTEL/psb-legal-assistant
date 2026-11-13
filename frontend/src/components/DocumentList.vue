<script setup lang="ts">
import { ChevronRight, Search, X } from '@lucide/vue'
import { computed, reactive, watch } from 'vue'
import { api } from '../api'
import type { DocumentFocus, DocumentInfo, SearchHit } from '../types'

const props = defineProps<{ documents: DocumentInfo[]; activeId: string | null }>()
const emit = defineEmits<{ open: [focus: DocumentFocus]; close: [] }>()

interface Group {
  key: string
  title: string
  docs: DocumentInfo[]
}

interface Section {
  category: string
  title: string
  total: number
  groups: Group[]
}

const SEARCH_DELAY = 250
const MIN_QUERY = 2

// документы компании показываем первыми, законы после них
function sectionOrder(category: string) {
  return category.startsWith('документы') ? 0 : 1
}

const sections = computed<Section[]>(() => {
  const byCategory = new Map<string, Map<string, DocumentInfo[]>>()
  for (const doc of props.documents) {
    if (!byCategory.has(doc.category)) byCategory.set(doc.category, new Map())
    const groups = byCategory.get(doc.category)!
    if (!groups.has(doc.group)) groups.set(doc.group, [])
    groups.get(doc.group)!.push(doc)
  }

  const result: Section[] = []
  for (const [category, groups] of byCategory) {
    const list = [...groups.entries()]
      .map(([title, docs]) => ({ key: `${category}/${title}`, title, docs }))
      .sort((a, b) => a.title.localeCompare(b.title, 'ru'))
    result.push({
      category,
      title: category.charAt(0).toUpperCase() + category.slice(1),
      total: list.reduce((sum, group) => sum + group.docs.length, 0),
      groups: list,
    })
  }
  return result.sort((a, b) => sectionOrder(a.category) - sectionOrder(b.category))
})

const closedSections = reactive(new Set<string>())
const openGroups = reactive(new Set<string>())

function toggle(set: Set<string>, key: string) {
  if (set.has(key)) set.delete(key)
  else set.add(key)
}

// открытый документ должен быть виден в дереве
watch(
  () => [props.activeId, props.documents] as const,
  ([id]) => {
    const doc = props.documents.find((d) => d.id === id)
    if (!doc) return
    closedSections.delete(doc.category)
    openGroups.add(`${doc.category}/${doc.group}`)
  },
)

const queries = reactive<Record<string, string>>({})
const results = reactive<Record<string, SearchHit[] | undefined>>({})
const timers: Record<string, number> = {}
const requestIds: Record<string, number> = {}

function matchesByName(category: string, query: string): SearchHit[] {
  const needle = query.toLowerCase()
  return props.documents
    .filter((doc) => doc.category === category)
    .filter((doc) => `${doc.title} ${doc.group} ${doc.subtitle}`.toLowerCase().includes(needle))
    .map((doc) => ({ ...doc, label: '', snippet: '', span: null }))
}

function onSearch(category: string) {
  const query = (queries[category] ?? '').trim()
  window.clearTimeout(timers[category])
  if (query.length < MIN_QUERY) {
    results[category] = undefined
    return
  }
  // совпадения по названию показываем сразу, поиск по тексту подтягивается следом
  const byName = matchesByName(category, query)
  results[category] = byName
  const id = (requestIds[category] = (requestIds[category] ?? 0) + 1)
  timers[category] = window.setTimeout(async () => {
    try {
      const byText = await api.search(query, category)
      if (requestIds[category] !== id) return
      const known = new Set(byName.map((hit) => hit.id))
      results[category] = [...byName, ...byText.filter((hit) => !known.has(hit.id))]
    } catch {
      // поиск по тексту не обязателен, совпадения по названию уже показаны
    }
  }, SEARCH_DELAY)
}

function clearSearch(category: string) {
  queries[category] = ''
  onSearch(category)
}

function open(doc: DocumentInfo, hit?: SearchHit) {
  emit('open', { docId: doc.id, spans: hit?.span ? [hit.span] : [] })
}
</script>

<template>
  <aside class="panel overflow-y-auto p-3">
    <div class="mb-2 flex items-center justify-between">
      <h2 class="text-base font-bold">База знаний</h2>
      <button
        class="rounded-lg p-1 text-muted hover:bg-line wide:hidden"
        aria-label="Закрыть базу знаний"
        @click="emit('close')"
      >
        <X :size="16" />
      </button>
    </div>
    <p v-if="!documents.length" class="text-muted">Документы не загружены</p>

    <section v-for="section in sections" :key="section.category" class="mt-3 first:mt-0">
      <button
        class="flex w-full items-center gap-1.5 rounded-lg px-1.5 py-1 text-left text-xs font-bold uppercase tracking-wide text-muted hover:bg-surface-2"
        :aria-expanded="!closedSections.has(section.category)"
        @click="toggle(closedSections, section.category)"
      >
        <ChevronRight
          :size="14"
          class="shrink-0 transition-transform"
          :class="{ 'rotate-90': !closedSections.has(section.category) }"
        />
        <span class="flex-1">{{ section.title }}</span>
        <span class="font-normal">{{ section.total }}</span>
      </button>

      <div v-if="!closedSections.has(section.category)" class="mt-1.5">
        <label class="relative block">
          <Search :size="14" class="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2 text-muted" />
          <input
            v-model="queries[section.category]"
            type="search"
            class="w-full rounded-lg border border-line bg-surface-2 py-1.5 pl-8 pr-7 text-[13px] placeholder:text-muted [&::-webkit-search-cancel-button]:hidden"
            :placeholder="`Поиск: ${section.title.toLowerCase()}`"
            :aria-label="`Поиск в разделе ${section.title}`"
            @input="onSearch(section.category)"
          />
          <button
            v-if="queries[section.category]"
            type="button"
            class="absolute right-1.5 top-1/2 -translate-y-1/2 rounded p-0.5 text-muted hover:bg-line"
            aria-label="Очистить поиск"
            @click="clearSearch(section.category)"
          >
            <X :size="14" />
          </button>
        </label>

        <ul v-if="results[section.category]" class="mt-1.5">
          <li v-if="!results[section.category]!.length" class="px-2 py-1.5 text-[13px] text-muted">
            Ничего не найдено
          </li>
          <li v-for="hit in results[section.category]" :key="hit.id">
            <button
              class="flex w-full flex-col items-start gap-0.5 rounded-lg px-2 py-1.5 text-left text-[13.5px] hover:bg-surface-2"
              :class="{ 'bg-accent-soft! text-accent': hit.id === activeId }"
              @click="open(hit, hit)"
            >
              <span class="font-semibold">{{ hit.name }}</span>
              <span class="text-xs text-muted">
                {{ hit.subtitle || hit.group }}<template v-if="hit.label">, {{ hit.label }}</template>
              </span>
              <span v-if="hit.snippet" class="line-clamp-2 text-xs text-muted">{{ hit.snippet }}</span>
              <span v-if="hit.status === 'утратил силу'" class="badge badge-danger">утратил силу</span>
            </button>
          </li>
        </ul>

        <ul v-else class="mt-1">
          <li v-for="group in section.groups" :key="group.key">
            <button
              class="flex w-full items-center gap-1.5 rounded-lg px-1.5 py-1.5 text-left text-[13.5px] font-semibold hover:bg-surface-2"
              :aria-expanded="openGroups.has(group.key)"
              @click="toggle(openGroups, group.key)"
            >
              <ChevronRight
                :size="14"
                class="shrink-0 text-muted transition-transform"
                :class="{ 'rotate-90': openGroups.has(group.key) }"
              />
              <span class="flex-1">{{ group.title }}</span>
              <span class="text-xs font-normal text-muted">{{ group.docs.length }}</span>
            </button>

            <ul v-if="openGroups.has(group.key)" class="mb-1 ml-3 border-l border-line pl-2">
              <li v-for="doc in group.docs" :key="doc.id">
                <button
                  class="flex w-full flex-col items-start gap-0.5 rounded-lg px-2 py-1.5 text-left text-[13.5px] hover:bg-surface-2"
                  :class="{ 'bg-accent-soft! font-semibold text-accent': doc.id === activeId }"
                  @click="open(doc)"
                >
                  <span>{{ doc.name }}</span>
                  <span v-if="doc.subtitle" class="text-xs font-normal text-muted">{{ doc.subtitle }}</span>
                  <span v-if="doc.status === 'утратил силу'" class="badge badge-danger">утратил силу</span>
                </button>
              </li>
            </ul>
          </li>
        </ul>
      </div>
    </section>
  </aside>
</template>
