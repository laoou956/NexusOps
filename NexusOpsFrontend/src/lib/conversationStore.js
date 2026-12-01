export const MAX_CONVERSATIONS = 30

function defaultStorage() {
  try {
    return typeof globalThis !== 'undefined' ? globalThis.localStorage : null
  } catch {
    return null
  }
}

function cloneJson(value) {
  if (value === null || value === undefined) return value
  return JSON.parse(JSON.stringify(value))
}

export function conversationScopeKey(settings, baseUrl) {
  const backend = settings?.backend || 'python'
  const endpoint = String(baseUrl || '').replace(/\/+$/, '')
  const userId = settings?.userId || 'anonymous'
  return `echomind.frontend.conversations:${backend}:${endpoint}:${userId}`
}

export function deriveConversationTitle(messages) {
  if (!Array.isArray(messages)) return '新协同会话'
  const firstUser = messages.find(item => item && item.role === 'user' && String(item.content || '').trim())
  if (!firstUser) return '新协同会话'
  const normalized = String(firstUser.content).replace(/\s+/g, ' ').trim()
  if (!normalized) return '新协同会话'
  return normalized.length > 26 ? `${normalized.slice(0, 26)}…` : normalized
}

export function sanitizeMessages(messages) {
  if (!Array.isArray(messages)) return []
  const cleaned = messages.filter(item => {
    if (!item || typeof item !== 'object') return false
    const isEmptyStreamPlaceholder = item.role === 'assistant' && !String(item.content || '').trim() && !item.meta && !item.error
    return !isEmptyStreamPlaceholder
  })
  return cloneJson(cleaned)
}

export function loadConversations(scopeKey, storage = defaultStorage()) {
  if (!scopeKey || !storage) return []
  try {
    const raw = storage.getItem(scopeKey)
    if (!raw) return []
    const parsed = JSON.parse(raw)
    if (!Array.isArray(parsed)) return []
    return parsed
      .filter(item => item && typeof item === 'object' && Array.isArray(item.messages) && item.messages.length > 0 && item.id)
      .map(item => ({
        id: String(item.id),
        conversationId: String(item.conversationId || ''),
        title: String(item.title || deriveConversationTitle(item.messages)),
        createdAt: Number(item.createdAt) || Date.now(),
        updatedAt: Number(item.updatedAt) || Number(item.createdAt) || Date.now(),
        messages: sanitizeMessages(item.messages),
        lastResponse: item.lastResponse ? cloneJson(item.lastResponse) : null,
        lastTrace: item.lastTrace ? cloneJson(item.lastTrace) : null
      }))
      .filter(item => item.messages.length > 0)
      .sort((a, b) => b.updatedAt - a.updatedAt)
      .slice(0, MAX_CONVERSATIONS)
  } catch {
    return []
  }
}

export function saveConversations(scopeKey, conversations, storage = defaultStorage()) {
  if (!scopeKey || !storage || !Array.isArray(conversations)) return false
  const payload = [...conversations]
    .sort((a, b) => (Number(b.updatedAt) || 0) - (Number(a.updatedAt) || 0))
    .slice(0, MAX_CONVERSATIONS)
  try {
    storage.setItem(scopeKey, JSON.stringify(payload))
    return true
  } catch {
    return false
  }
}

export function upsertConversation(list, { id = '', conversationId = '', messages = [], lastResponse = null, lastTrace = null, now = Date.now() } = {}) {
  const currentList = Array.isArray(list) ? list : []
  const cleanMessages = sanitizeMessages(messages)
  if (!cleanMessages.length) return currentList

  const resolvedId = String(conversationId || id || '').trim()
  if (!resolvedId) return currentList

  const existing = currentList.find(item =>
    item.id === id ||
    item.id === resolvedId ||
    (conversationId && (item.conversationId === conversationId || item.id === conversationId))
  )

  const updated = {
    id: resolvedId,
    conversationId: String(conversationId || existing?.conversationId || ''),
    title: deriveConversationTitle(cleanMessages),
    createdAt: existing?.createdAt || now,
    updatedAt: now,
    messages: cleanMessages,
    lastResponse: lastResponse ? cloneJson(lastResponse) : null,
    lastTrace: lastTrace ? cloneJson(lastTrace) : null
  }

  const remaining = currentList.filter(item => item !== existing && item.id !== resolvedId && (!updated.conversationId || item.conversationId !== updated.conversationId))
  return [updated, ...remaining]
    .sort((a, b) => b.updatedAt - a.updatedAt)
    .slice(0, MAX_CONVERSATIONS)
}

export function findConversation(list, targetId) {
  if (!Array.isArray(list) || !targetId) return null
  return list.find(item => item.id === targetId || (item.conversationId && item.conversationId === targetId)) || null
}

export function removeConversation(list, targetId) {
  if (!Array.isArray(list) || !targetId) return Array.isArray(list) ? list : []
  return list.filter(item => item.id !== targetId && item.conversationId !== targetId)
}

export function formatSessionTime(timestamp, now = Date.now()) {
  const ts = Number(timestamp)
  if (!ts || Number.isNaN(ts)) return ''
  const date = new Date(ts)
  const ref = new Date(now)
  const pad = n => String(n).padStart(2, '0')
  const sameYear = date.getFullYear() === ref.getFullYear()
  const sameDay = sameYear && date.getMonth() === ref.getMonth() && date.getDate() === ref.getDate()
  if (sameDay) return `${pad(date.getHours())}:${pad(date.getMinutes())}`
  if (sameYear) return `${pad(date.getMonth() + 1)}-${pad(date.getDate())}`
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`
}
