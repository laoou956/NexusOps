import { test } from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import { compileScript, compileTemplate, parse } from '../node_modules/vue/compiler-sfc/index.mjs'
import {
  conversationScopeKey,
  deriveConversationTitle,
  findConversation,
  formatSessionTime,
  loadConversations,
  removeConversation,
  sanitizeMessages,
  saveConversations,
  upsertConversation
} from '../src/lib/conversationStore.js'

function createMemoryStorage() {
  const data = new Map()
  return {
    getItem: key => (data.has(key) ? data.get(key) : null),
    setItem: (key, value) => data.set(key, String(value)),
    removeItem: key => data.delete(key)
  }
}

test('local draft session upgrades seamlessly to backend conversationId without duplicates', () => {
  const storage = createMemoryStorage()
  const scope = conversationScopeKey({ backend: 'python', userId: 'u1001' }, '/api/python/')
  let list = []

  // Step 1: User sends first message before backend assigns conv_id
  list = upsertConversation(list, {
    id: 'local-100',
    conversationId: '',
    messages: [
      { id: 'm1', role: 'user', content: '登录一直 401，而且刚才还重复扣款了' },
      { id: 'm2', role: 'assistant', content: '', meta: '' } // empty streaming placeholder should be stripped
    ],
    now: 1000
  })
  assert.equal(list.length, 1)
  assert.equal(list[0].id, 'local-100')
  assert.equal(list[0].messages.length, 1)

  // Step 2: Backend returns real conv_id and full assistant message
  list = upsertConversation(list, {
    id: 'local-100',
    conversationId: 'conv-abc-123',
    messages: [
      { id: 'm1', role: 'user', content: '登录一直 401，而且刚才还重复扣款了' },
      { id: 'm2', role: 'assistant', content: '已为你协同排查', meta: 'technical · 技术可靠性 Agent' }
    ],
    lastResponse: { conversationId: 'conv-abc-123', intent: 'technical_login' },
    lastTrace: { requestId: 'req-1', found: true, trace: { toolsUsed: ['lookup_error_code'] } },
    now: 2000
  })
  saveConversations(scope, list, storage)

  const reloaded = loadConversations(scope, storage)
  assert.equal(reloaded.length, 1)
  assert.equal(reloaded[0].id, 'conv-abc-123')
  assert.equal(reloaded[0].conversationId, 'conv-abc-123')
  assert.equal(reloaded[0].createdAt, 1000)
  assert.equal(reloaded[0].updatedAt, 2000)
  assert.equal(reloaded[0].messages.length, 2)
  assert.equal(reloaded[0].lastResponse.intent, 'technical_login')
  assert.deepEqual(reloaded[0].lastTrace.trace.toolsUsed, ['lookup_error_code'])
})

test('starting a new session preserves previous sessions and allows switching back', () => {
  const storage = createMemoryStorage()
  const scope = conversationScopeKey({ backend: 'python', userId: 'u1001' }, '/api/python')
  let list = []

  // First conversation archived before clicking New Collaborative Session
  list = upsertConversation(list, {
    id: 'conv-1',
    conversationId: 'conv-1',
    messages: [
      { id: 'm1', role: 'user', content: '我的订单 #12345 什么时候到？' },
      { id: 'm2', role: 'assistant', content: '请核验物流系统。', meta: 'logistics' }
    ],
    lastResponse: { conversationId: 'conv-1', intent: 'logistics' },
    lastTrace: { requestId: 'req-1', trace: { toolsUsed: [] } },
    now: 1000
  })

  // Second conversation started after clearing stage
  list = upsertConversation(list, {
    id: 'conv-2',
    conversationId: 'conv-2',
    messages: [
      { id: 'm3', role: 'user', content: '帮我开发票，抬头需要修改' },
      { id: 'm4', role: 'assistant', content: '已说明发票抬头修改流程。', meta: 'invoice' }
    ],
    lastResponse: { conversationId: 'conv-2', intent: 'invoice' },
    lastTrace: { requestId: 'req-2', trace: { toolsUsed: ['search_knowledge_base'] } },
    now: 3000
  })

  saveConversations(scope, list, storage)
  const reloaded = loadConversations(scope, storage)
  assert.equal(reloaded.length, 2)
  assert.equal(reloaded[0].id, 'conv-2')
  assert.equal(reloaded[1].id, 'conv-1')

  const restoredFirst = findConversation(reloaded, 'conv-1')
  assert.ok(restoredFirst)
  assert.equal(restoredFirst.messages[0].content, '我的订单 #12345 什么时候到？')
  assert.equal(restoredFirst.lastResponse.intent, 'logistics')
  assert.equal(restoredFirst.lastTrace.requestId, 'req-1')
})

test('deleting sessions and isolating conversations across userIds', () => {
  const storage = createMemoryStorage()
  const scopeA = conversationScopeKey({ backend: 'python', userId: 'alice' }, '/api/python')
  const scopeB = conversationScopeKey({ backend: 'python', userId: 'bob' }, '/api/python')

  const listA = upsertConversation([], {
    id: 'conv-a1',
    conversationId: 'conv-a1',
    messages: [{ id: '1', role: 'user', content: 'Alice 的会话' }],
    now: 1000
  })
  const listB = upsertConversation([], {
    id: 'conv-b1',
    conversationId: 'conv-b1',
    messages: [{ id: '2', role: 'user', content: 'Bob 的会话' }],
    now: 2000
  })

  saveConversations(scopeA, listA, storage)
  saveConversations(scopeB, listB, storage)

  assert.equal(loadConversations(scopeA, storage).length, 1)
  assert.equal(loadConversations(scopeB, storage).length, 1)
  assert.equal(loadConversations(scopeA, storage)[0].id, 'conv-a1')
  assert.equal(loadConversations(scopeB, storage)[0].id, 'conv-b1')

  const afterDelete = removeConversation(loadConversations(scopeA, storage), 'conv-a1')
  saveConversations(scopeA, afterDelete, storage)
  assert.equal(loadConversations(scopeA, storage).length, 0)
  assert.equal(loadConversations(scopeB, storage).length, 1)
})

test('helper utilities sanitize messages, derive titles, and format timestamps', () => {
  assert.equal(deriveConversationTitle([]), '新协同会话')
  assert.equal(
    deriveConversationTitle([{ role: 'user', content: '  这是一段非常非常非常非常非常非常非常长的问题描述用于测试标题截断  ' }]),
    '这是一段非常非常非常非常非常非常非常长的问题描述用于…'
  )
  assert.equal(sanitizeMessages([{ role: 'assistant', content: '', meta: '' }]).length, 0)

  const base = new Date(2026, 10, 20, 14, 5, 0).getTime()
  assert.equal(formatSessionTime(new Date(2026, 10, 20, 9, 8, 0).getTime(), base), '09:08')
  assert.equal(formatSessionTime(new Date(2026, 9, 3, 9, 8, 0).getTime(), base), '10-03')
  assert.equal(formatSessionTime(new Date(2025, 0, 5, 9, 8, 0).getTime(), base), '2025-01-05')
})

test('App.vue compiles cleanly with vue/compiler-sfc', () => {
  const appPath = new URL('../src/App.vue', import.meta.url)
  const source = fs.readFileSync(appPath, 'utf8')
  const { descriptor, errors } = parse(source, { filename: 'App.vue' })
  assert.deepEqual(errors, [])

  const script = compileScript(descriptor, { id: 'app-vue-test' })
  assert.ok(script.content.length > 0)

  const template = compileTemplate({
    id: 'app-vue-test',
    filename: 'App.vue',
    source: descriptor.template.content,
    compilerOptions: { bindingMetadata: script.bindings }
  })
  assert.deepEqual(template.errors, [])
  assert.ok(template.code.length > 0)
})
