<script setup lang="ts">
import { computed } from 'vue'
import type { DocumentInfo } from '../types'

const props = defineProps<{ documents: DocumentInfo[]; activeId: string | null }>()
defineEmits<{ open: [id: string] }>()

const groups = computed(() => {
  const map = new Map<string, DocumentInfo[]>()
  for (const doc of props.documents) {
    if (!map.has(doc.category)) map.set(doc.category, [])
    map.get(doc.category)!.push(doc)
  }
  return [...map.entries()]
})
</script>

<template>
  <aside class="panel">
    <h2>База знаний</h2>
    <p v-if="!documents.length" class="empty">Документы не загружены</p>
    <section v-for="[category, docs] in groups" :key="category">
      <h3>{{ category }} <span>{{ docs.length }}</span></h3>
      <ul>
        <li v-for="doc in docs" :key="doc.id">
          <button :class="{ active: doc.id === activeId }" @click="$emit('open', doc.id)">
            <span class="title">{{ doc.title }}</span>
            <span v-if="doc.status === 'утратил силу'" class="badge danger">утратил силу</span>
          </button>
        </li>
      </ul>
    </section>
  </aside>
</template>

<style scoped>
.panel {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 14px;
  overflow-y: auto;
}

h2 {
  margin: 0 0 10px;
  font-size: 16px;
}

h3 {
  margin: 14px 0 6px;
  font-size: 12px;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--muted);
}

h3 span {
  font-weight: 400;
}

ul {
  list-style: none;
  margin: 0;
  padding: 0;
}

li button {
  width: 100%;
  text-align: left;
  padding: 6px 8px;
  border-radius: 8px;
  font-size: 13.5px;
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 2px;
}

li button:hover {
  background: var(--surface-2);
}

li button.active {
  background: var(--accent-soft);
  color: var(--accent);
  font-weight: 600;
}

.empty {
  color: var(--muted);
}
</style>
