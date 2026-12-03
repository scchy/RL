<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, ref, watch } from 'vue'
import { withBase } from 'vitepress'

const props = withDefaults(defineProps<{
  src: string
  alt: string
  caption?: string
  baseWidth?: number
}>(), {
  caption: '',
  baseWidth: 1100
})

const isOpen = ref(false)
const scale = ref(1)
const closeButton = ref<HTMLButtonElement | null>(null)
const previewButton = ref<HTMLButtonElement | null>(null)
const dialog = ref<HTMLElement | null>(null)
let previousOverflow = ''

const title = computed(() => props.caption || props.alt)
const zoomText = computed(() => `${Math.round(scale.value * 100)}%`)

function openDiagram() {
  scale.value = 1
  isOpen.value = true
}

function closeDiagram() {
  isOpen.value = false
}

function resetZoom() {
  scale.value = 1
}

function increaseZoom() {
  scale.value = Math.min(3, scale.value + 0.25)
}

function decreaseZoom() {
  scale.value = Math.max(0.75, scale.value - 0.25)
}

function onKeydown(event: KeyboardEvent) {
  if (event.key === 'Escape') {
    event.preventDefault()
    closeDiagram()
    return
  }
  if (event.key !== 'Tab' || !dialog.value) return

  const buttons = Array.from(dialog.value.querySelectorAll<HTMLButtonElement>('button:not([disabled])'))
  if (!buttons.length) return
  const first = buttons[0]
  const last = buttons[buttons.length - 1]
  if (event.shiftKey && document.activeElement === first) {
    event.preventDefault()
    last.focus()
  } else if (!event.shiftKey && document.activeElement === last) {
    event.preventDefault()
    first.focus()
  }
}

watch(isOpen, async (open) => {
  if (typeof document === 'undefined') return
  if (open) {
    previousOverflow = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    document.addEventListener('keydown', onKeydown)
    await nextTick()
    closeButton.value?.focus()
  } else {
    document.body.style.overflow = previousOverflow
    document.removeEventListener('keydown', onKeydown)
    previewButton.value?.focus()
  }
})

onBeforeUnmount(() => {
  if (typeof document !== 'undefined') {
    document.body.style.overflow = previousOverflow
    document.removeEventListener('keydown', onKeydown)
  }
})
</script>

<template>
  <figure class="diagram-view">
    <button
      ref="previewButton"
      type="button"
      class="diagram-preview"
      :aria-label="`放大查看：${alt}`"
      @click="openDiagram"
    >
      <img :src="withBase(src)" :alt="alt" loading="lazy" />
    </button>
    <figcaption v-if="caption">{{ caption }}</figcaption>

    <Teleport to="body">
      <div v-if="isOpen" class="diagram-modal" role="dialog" aria-modal="true" :aria-label="title">
        <div ref="dialog" class="diagram-dialog">
          <div class="diagram-toolbar">
            <strong>{{ title }}</strong>
            <div class="diagram-actions">
              <button type="button" :disabled="scale <= 0.75" @click="decreaseZoom">缩小</button>
              <span class="diagram-zoom" aria-live="polite">{{ zoomText }}</span>
              <button type="button" @click="resetZoom">适应</button>
              <button type="button" :disabled="scale >= 3" @click="increaseZoom">放大</button>
              <button ref="closeButton" type="button" class="diagram-close" @click="closeDiagram">关闭</button>
            </div>
          </div>
          <div class="diagram-stage">
            <img
              :src="withBase(src)"
              :alt="alt"
              :style="{ width: `${baseWidth * scale}px` }"
            />
          </div>
          <p class="diagram-hint">Esc 关闭 · 点击“关闭”退出 · 可横向滚动查看</p>
        </div>
      </div>
    </Teleport>
  </figure>
</template>

<style scoped>
.diagram-view {
  margin: 24px 0;
}

.diagram-preview {
  display: block;
  width: 100%;
  padding: 0;
  overflow: hidden;
  border: 1px solid var(--vp-c-divider);
  border-radius: 14px;
  background: #f8fafc;
  cursor: zoom-in;
  transition: border-color 0.2s ease, box-shadow 0.2s ease;
}

.diagram-preview:hover {
  border-color: var(--vp-c-brand-1);
  box-shadow: 0 10px 28px rgba(76, 29, 149, 0.08);
}

.diagram-preview img {
  display: block;
  width: 100%;
}

.diagram-view figcaption {
  margin-top: 8px;
  color: var(--vp-c-text-2);
  font-size: 13px;
  text-align: center;
}

.diagram-modal {
  position: fixed;
  inset: 0;
  z-index: 1000;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 24px;
  background: rgba(15, 23, 42, 0.72);
  backdrop-filter: blur(6px);
}

.diagram-dialog {
  display: flex;
  flex-direction: column;
  width: min(96vw, 1500px);
  max-height: 94vh;
  overflow: hidden;
  border: 1px solid var(--vp-c-divider);
  border-radius: 16px;
  background: var(--vp-c-bg);
  box-shadow: 0 28px 80px rgba(15, 23, 42, 0.35);
}

.diagram-toolbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 12px 16px;
  border-bottom: 1px solid var(--vp-c-divider);
}

.diagram-toolbar strong {
  overflow: hidden;
  font-size: 14px;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.diagram-actions {
  display: flex;
  flex: none;
  align-items: center;
  gap: 6px;
}

.diagram-actions button {
  padding: 5px 10px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 7px;
  background: var(--vp-c-bg-soft);
  color: var(--vp-c-text-1);
  font-size: 12px;
  cursor: pointer;
}

.diagram-actions button:hover:not([disabled]) {
  border-color: var(--vp-c-brand-1);
  color: var(--vp-c-brand-1);
}

.diagram-actions button:disabled {
  cursor: not-allowed;
  opacity: 0.45;
}

.diagram-actions .diagram-close {
  margin-left: 6px;
  border-color: var(--vp-c-brand-1);
  background: var(--vp-c-brand-1);
  color: var(--vp-button-brand-text);
}

.diagram-zoom {
  min-width: 42px;
  color: var(--vp-c-text-2);
  font-size: 12px;
  text-align: center;
}

.diagram-stage {
  overflow: auto;
  padding: 20px;
  background: #f8fafc;
  cursor: zoom-out;
}

.diagram-stage img {
  display: block;
  max-width: none;
  height: auto;
  margin: 0;
}

.diagram-hint {
  margin: 0;
  padding: 8px 16px;
  color: var(--vp-c-text-2);
  font-size: 12px;
  text-align: center;
}

@media (max-width: 720px) {
  .diagram-modal {
    padding: 8px;
  }

  .diagram-toolbar {
    align-items: flex-start;
    flex-direction: column;
    gap: 10px;
  }

  .diagram-actions {
    width: 100%;
    flex-wrap: wrap;
  }

  .diagram-actions .diagram-close {
    margin-left: auto;
  }

  .diagram-stage {
    padding: 8px;
  }
}
</style>
