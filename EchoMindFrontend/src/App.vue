<template>
  <div class="app-shell" :class="`view-${activeView}`">
    <aside class="navigation-rail" aria-label="主导航">
      <a class="brand" href="#" @click.prevent="activeView = 'chat'" aria-label="NexusOps 首页">
        <span class="brand-mark">N</span>
        <span class="brand-copy">
          <span class="brand-name">NexusOps</span>
          <small class="brand-subtitle">智能运营协同中枢</small>
        </span>
      </a>
      <button class="new-chat-button" @click="activeView = 'chat'; clearConversation()">
        <AppIcon name="plus" />
        <span>新协同会话</span>
      </button>
      <span class="nav-caption">工作空间</span>
      <nav class="view-nav">
        <button
          v-for="view in views"
          :key="view.id"
          :aria-label="view.label"
          :class="{ active: activeView === view.id }"
          :aria-current="activeView === view.id ? 'page' : undefined"
          @click="activeView = view.id"
        >
          <AppIcon :name="view.icon" />
          <span>{{ view.label }}</span>
          <AppIcon class="nav-chevron" name="chevron" />
        </button>
      </nav>
      <section class="rail-sessions" aria-label="历史协同会话">
        <div class="rail-sessions-head">
          <span class="nav-caption">历史会话</span>
          <span v-if="conversations.length" class="session-count-badge">{{ conversations.length }}</span>
        </div>
        <div v-if="conversations.length" class="session-list" role="list">
          <div
            v-for="session in conversations"
            :key="session.id"
            role="listitem"
            class="session-item"
            :class="{ active: activeView === 'chat' && (activeSessionId === session.id || (settings.conversationId && settings.conversationId === session.conversationId)) }"
          >
            <button
              type="button"
              class="session-select"
              :title="session.title"
              @click="selectConversation(session.id)"
            >
              <AppIcon name="chat" />
              <span class="session-copy">
                <strong>{{ session.title }}</strong>
                <small>{{ session.messages.length }} 条 · {{ formatSessionTime(session.updatedAt) }}</small>
              </span>
            </button>
            <button
              type="button"
              class="icon-button session-delete"
              aria-label="删除会话"
              title="删除此会话"
              @click.stop="deleteConversation(session.id)"
            >
              <AppIcon name="trash" />
            </button>
          </div>
        </div>
        <p v-else class="session-empty">对话将自动保存在此处</p>
      </section>
      <div class="rail-bottom">
        <a class="docs-link" aria-label="API 文档" :href="docsUrl" target="_blank" rel="noreferrer">
          <AppIcon name="document" />
          <span>API 文档</span>
          <AppIcon name="northeast" />
        </a>
        <button class="user-button" aria-label="当前用户与会话配置" @click="openConnection">
          <span class="avatar">{{ userInitial }}</span>
          <span>
            <strong>{{ settings.userId || 'anonymous' }}</strong>
            <small>NexusOps 工作台</small>
          </span>
          <AppIcon name="sliders" />
        </button>
      </div>
    </aside>
    <main class="workspace">
      <header class="topbar">
        <div class="page-breadcrumb">
          <span>NexusOps 中枢</span>
          <AppIcon name="chevron" />
          <strong>{{ currentView.label }}</strong>
        </div>
        <a class="mobile-brand" href="#" @click.prevent="activeView = 'chat'" aria-label="NexusOps 首页">
          <span class="brand-mark">N</span>
          <span>NexusOps</span>
        </a>
        <div class="topbar-tools">
          <span class="connection-status" :title="statusText || healthLabel">
            <i :class="healthOk ? 'online' : 'offline'"></i>
            {{ healthOk ? '已连接' : healthLabel === '未检查' ? '连接中' : '未连接' }}
          </span>
          <button class="icon-button settings-button" aria-label="连接配置" title="连接配置" @click="openConnection">
            <AppIcon name="sliders" />
          </button>
        </div>
      </header>
      <div v-if="toast" class="toast" role="status">
        <AppIcon name="chat" />
        {{ toast }}
      </div>
      <section v-if="activeView === 'chat'" class="page-chat">
        <div class="chat-toolbar">
          <span class="conversation-label">
            <span class="conversation-title-text" :title="messages.length ? currentConversationTitle : '新协同会话'">{{ messages.length ? currentConversationTitle : '新协同会话' }}</span>
            <span v-if="messages.length" class="conversation-count">{{ messages.length }} 条消息</span>
          </span>
          <div class="chat-toolbar-actions">
            <details v-if="conversations.length" ref="sessionDropdown" class="session-dropdown">
              <summary class="trace-toggle">
                <AppIcon name="chat" />
                <span>历史会话</span>
                <span class="count-tag">{{ conversations.length }}</span>
              </summary>
              <div class="session-dropdown-menu" role="list">
                <div
                  v-for="session in conversations"
                  :key="session.id"
                  role="listitem"
                  class="session-item"
                  :class="{ active: activeSessionId === session.id || (settings.conversationId && settings.conversationId === session.conversationId) }"
                >
                  <button
                    type="button"
                    class="session-select"
                    :title="session.title"
                    @click="selectConversation(session.id)"
                  >
                    <span class="session-copy">
                      <strong>{{ session.title }}</strong>
                      <small>{{ session.messages.length }} 条 · {{ formatSessionTime(session.updatedAt) }}</small>
                    </span>
                  </button>
                  <button
                    type="button"
                    class="icon-button session-delete"
                    aria-label="删除会话"
                    title="删除此会话"
                    @click.stop="deleteConversation(session.id)"
                  >
                    <AppIcon name="trash" />
                  </button>
                </div>
              </div>
            </details>
            <button class="trace-toggle new-session-action" @click="clearConversation" aria-label="新协同会话" title="新协同会话">
              <AppIcon name="compose" />
              <span>新会话</span>
            </button>
            <button class="trace-toggle" @click="inspectorDialog.showModal()">
              <AppIcon name="panel" />
              <span>运行详情</span>
            </button>
          </div>
        </div>
        <div class="conversation-layout" :class="{ 'has-conversation': messages.length }">
          <section class="conversation" :class="{ 'is-empty': !messages.length }" aria-label="智能运营协同对话">
            <div class="messages" ref="messageList" role="log" aria-label="对话消息" aria-live="polite" :aria-busy="busy && pendingAction === 'chat'">
              <div v-if="!messages.length" class="welcome">
                <div class="welcome-mark" aria-hidden="true">N</div>
                <h1>NexusOps 企业智能运营协同中枢</h1>
                <p>面向企业多团队协作场景的 Multi-Agent 智能运营工作台，融合意图识别、按需 RAG、主辅协同路由与质量评测闭环。</p>
                <div class="welcome-pills">
                  <span>细粒度意图识别</span>
                  <span>按意图门控 RAG</span>
                  <span>三层对话记忆</span>
                  <span>主辅 Agent 协同</span>
                  <span>动态 Skills 注入</span>
                  <span>LLM-as-Judge 评测</span>
                </div>
              </div>
              <template v-else>
                <article v-for="item in messages" :key="item.id" :class="['message', item.role, { 'message-error': item.error }]">
                  <span v-if="item.role === 'assistant'" class="message-avatar">N</span>
                  <div class="message-content">
                    <div class="message-meta">
                      <strong>{{ item.role === 'user' ? '你' : 'NexusOps' }}</strong>
                      <span v-if="item.error" class="error-label">请求失败</span>
                      <small v-else-if="item.role === 'assistant'">{{ item.primaryAgentRole || `${currentBackend.label} Agent` }}</small>
                    </div>
                    <div v-if="item.role === 'assistant' && !item.error && item.primaryAgentRole" class="role-badges">
                      <span class="role-badge primary">主处理 · {{ item.primaryAgentRole }}</span>
                      <span v-for="sup in item.supportingAgentRoles || []" :key="sup" class="role-badge supporting">辅助协同 · {{ sup }}</span>
                      <span v-if="item.knowledgeUsed" class="role-badge rag">RAG 知识库增强</span>
                      <span v-else-if="item.ragGated" class="role-badge gated">意图门控跳过 RAG</span>
                      <span v-if="item.escalated" class="role-badge escalated">运营升级通道</span>
                    </div>
                    <p>{{ item.content }}</p>
                    <div v-if="item.entityList?.length" class="entity-chips">
                      <span v-for="ent in item.entityList" :key="ent.key" class="entity-chip">
                        <b>{{ ent.label }}:</b> {{ ent.value }}
                      </span>
                    </div>
                    <details v-if="item.agentOutputs?.length > 1" class="collab-outputs">
                      <summary>
                        <AppIcon name="chevron" />
                        <span>多 Agent 协同分工明细</span>
                        <span class="count-tag">{{ item.agentOutputs.length }} 个角色</span>
                      </summary>
                      <div class="collab-grid">
                        <div v-for="(out, idx) in item.agentOutputs" :key="idx" class="collab-card" :class="out.role">
                          <div class="collab-card-head">
                            <span class="collab-tag">{{ out.label || (out.role === 'primary' ? '[主处理]' : '[辅助处理]') }}</span>
                            <strong>{{ out.agent_role }}</strong>
                            <small v-if="out.knowledge_used">RAG</small>
                          </div>
                          <p>{{ out.content }}</p>
                        </div>
                      </div>
                    </details>
                    <span v-if="item.meta && !item.error" class="agent-tag">
                      <AppIcon name="route" />
                      {{ item.meta }}
                    </span>
                    <details v-if="item.trace?.toolCalls?.length || item.trace?.toolsUsed?.length" class="message-trace">
                      <summary>
                        <AppIcon name="chevron" />
                        <span>工具调用</span>
                        <span class="count-tag">{{ item.trace.toolCalls?.length || 0 }}</span>
                      </summary>
                      <div v-for="(call, index) in item.trace.toolCalls" :key="`${item.id}-${index}`" class="trace-call-item">
                        <div class="trace-call-meta">
                          <strong>{{ call.tool_name || 'unknown_tool' }}</strong>
                          <span :class="call.success ? 'success' : 'danger'">{{ call.success ? '成功' : '失败' }}</span>
                        </div>
                        <pre>{{ formatJson(call.input || {}) }}</pre>
                      </div>
                      <p v-if="!item.trace.toolCalls?.length" class="muted">已调用：{{ item.trace.toolsUsed.join(' · ') }}</p>
                    </details>
                    <button
                      v-if="item.role === 'assistant' && !item.error"
                      class="icon-button copy-button"
                      @click="copyMessage(item.content)"
                      aria-label="复制回复"
                      title="复制回复"
                    >
                      <AppIcon name="copy" />
                    </button>
                  </div>
                </article>
                <div v-if="busy && pendingAction === 'chat' && !streaming" class="thinking" role="status">
                  <span class="message-avatar">N</span>
                  <span class="thinking-dots">
                    <i></i>
                    <i></i>
                    <i></i>
                  </span>
                  <span>正在协同调度 Agent 处理请求…</span>
                </div>
              </template>
            </div>
            <div class="composer-area">
              <form class="composer" @submit.prevent="performAction('chat', sendMessage)">
                <textarea
                  ref="composerInput"
                  v-model="draft"
                  rows="2"
                  aria-label="运营请求"
                  placeholder="输入客户或内部运营诉求（支持复合问题自动协同路由）…"
                  @keydown.meta.enter.prevent="performAction('chat', sendMessage)"
                  @keydown.ctrl.enter.prevent="performAction('chat', sendMessage)"
                >
                </textarea>
                <div class="composer-bottom">
                  <span class="routing-label">
                    <AppIcon name="route" />
                    意图门控 RAG · 多 Agent 协同路由
                  </span>
                  <div class="send-controls">
                    <span class="keyboard-hint">⌘ / Ctrl + Enter</span>
                    <button
                      class="send-button"
                      type="submit"
                      :disabled="busy || !draft.trim()"
                      :aria-label="busy && pendingAction === 'chat' ? '处理中' : '发送'"
                      :title="busy && pendingAction === 'chat' ? '处理中' : '发送'"
                    >
                      <AppIcon :name="busy && pendingAction === 'chat' ? 'refresh' : 'arrow'" :class="{ spinning: busy && pendingAction === 'chat' }" />
                    </button>
                  </div>
                </div>
              </form>
              <div v-if="!messages.length" class="prompt-grid">
                <button v-for="prompt in prompts" :key="prompt.label" @click="usePrompt(prompt.text)">
                  <AppIcon :name="prompt.icon" />
                  <span>
                    <strong>{{ prompt.label }}</strong>
                    <small>{{ prompt.desc }}</small>
                  </span>
                  <AppIcon class="prompt-arrow" name="northeast" />
                </button>
              </div>
              <p class="composer-note">NexusOps 企业智能运营协同中枢 · AI 生成内容请结合企业运营 SOP 核实。</p>
            </div>
          </section>
          <aside v-if="messages.length" class="inspector-desktop" aria-label="请求追踪与运行状态">
            <div class="inspector-heading">
              <AppIcon name="panel" />
              <h2>运行详情</h2>
            </div>
            <RequestInspector :last-response="lastResponse" :last-trace="lastTrace" :busy="busy && pendingAction === 'chat'" :monitor-data="monitorData" @refresh="loadMonitor" />
          </aside>
        </div>
      </section>
      <section v-else-if="activeView === 'knowledge'" class="page page-knowledge">
        <div class="page-heading">
          <div class="heading-copy">
            <span class="kicker">KNOWLEDGE OPERATIONS</span>
            <h1>知识库</h1>
            <p>管理业务知识，为每次回答提供依据。</p>
          </div>
          <div class="count-display">
            <strong>{{ knowledgeCount }}</strong>
            <span>知识片段</span>
          </div>
        </div>
        <div class="knowledge-layout">
          <section class="workspace-card search-workspace">
            <div class="card-heading">
              <div>
                <span class="kicker">RETRIEVAL</span>
                <h2>检索知识</h2>
              </div>
              <AppIcon name="search" />
            </div>
            <form class="search-line" @submit.prevent="performAction('search', searchKnowledge)">
              <input v-model="searchQuery" aria-label="检索问题" placeholder="例如：退款多久到账" />
              <button :disabled="busy || !searchQuery.trim()">
                <AppIcon name="search" />
                {{ busy && pendingAction === 'search' ? '检索中' : '搜索' }}
              </button>
            </form>
            <div v-if="searchResults.length" class="result-list">
              <article v-for="(item, index) in searchResults" :key="item.id || index" class="result-item">
                <span class="result-number">{{ String(index + 1).padStart(2, '0') }}</span>
                <div>
                  <div class="result-title">
                    <strong>{{ item.title || '未命名文档' }}</strong>
                    <small>相关度 {{ item.score ?? '—' }}</small>
                  </div>
                  <p>{{ item.content }}</p>
                </div>
              </article>
            </div>
            <div v-else class="workspace-empty">
              <AppIcon name="book" />
              <h3>{{ searched ? '暂未找到相关知识' : '搜索你的知识库' }}</h3>
              <p>{{ searched ? '尝试换一个问题，或添加更多知识文档。' : '输入客户问题，查看最相关的知识片段。' }}</p>
            </div>
          </section>
          <section class="workspace-card import-workspace">
            <div class="card-heading">
              <div>
                <span class="kicker">INGESTION</span>
                <h2>添加知识</h2>
              </div>
              <AppIcon name="document" />
            </div>
            <form @submit.prevent="performAction('import', submitKnowledge)">
              <label>
                <span>文档标题</span>
                <input v-model="docTitle" required placeholder="例如：退款补充政策" />
              </label>
              <label>
                <span>知识内容</span>
                <textarea v-model="docContent" required rows="7" placeholder="输入客服规范、产品说明或排障流程"></textarea>
              </label>
              <div class="side-actions">
                <button :disabled="busy || !docTitle.trim() || !docContent.trim()">
                  <AppIcon name="arrow" />
                  {{ busy && pendingAction === 'import' ? '添加中' : '添加文档' }}
                </button>
                <label class="upload-button" :class="{ disabled: busy }">
                  <AppIcon name="upload" />
                  上传文件
                  <input :disabled="busy" type="file" accept=".txt,.md,.json" @change="performAction('upload', handleUpload, $event)" />
                </label>
              </div>
              <p class="form-hint">支持 TXT、Markdown、JSON，最大 10 MB。</p>
            </form>
          </section>
        </div>
        <section class="workspace-card skills-workspace">
          <div class="card-heading">
            <div>
              <span class="kicker">LOADED SKILLS</span>
              <h2>已加载能力</h2>
            </div>
            <button class="text-button" :disabled="busy" @click="performAction('skills', reloadSkillSet)">
              <AppIcon name="refresh" />
              重新加载
            </button>
          </div>
          <div class="skill-table">
            <div v-for="skill in skillsData.skills" :key="skill.name" class="skill-item">
              <span class="skill-dot"></span>
              <strong>{{ skill.name }}</strong>
              <span>{{ skill.description || '业务规范能力' }}</span>
              <small>{{ skill.content_chars || 0 }} chars</small>
            </div>
            <p v-if="!skillsData.skills?.length" class="skills-empty">暂无已加载能力，连接服务后刷新查看。</p>
          </div>
        </section>
      </section>
      <section v-else class="page page-evaluation">
        <div class="page-heading">
          <div class="heading-copy">
            <span class="kicker">EVALUATION LAB</span>
            <h1>评测中心</h1>
            <p>检查意图识别、回复质量与回归结果。</p>
          </div>
          <button @click="performAction('evaluation', runEvaluation)" :disabled="busy">
            <AppIcon :name="busy && pendingAction === 'evaluation' ? 'refresh' : 'play'" :class="{ spinning: busy && pendingAction === 'evaluation' }" />
            {{ busy && pendingAction === 'evaluation' ? '评测运行中' : '运行评测' }}
          </button>
        </div>
        <div v-if="evalData" class="evaluation-content">
          <div class="evaluation-summary">
            <div class="score-hero">
              <span>PASS RATE · 通过率</span>
              <strong :class="{ 'no-score': evalData.valid_total === 0 }">{{ evalData.valid_total === 0 ? '无有效评分' : formatPercent(evalData.pass_rate) }}</strong>
              <small>{{ evalData.passed }} / {{ evalData.valid_total ?? evalData.total }} 有效用例通过</small>
            </div>
            <div>
              <span>通过用例</span>
              <strong>{{ evalData.passed }}</strong>
            </div>
            <div>
              <span>总数 / 评分失败</span>
              <strong>
                {{ evalData.total }}
                <small> / {{ evalData.evaluation_errors ?? 0 }}</small>
              </strong>
            </div>
            <div>
              <span>回归问题</span>
              <strong :class="evalData.regressions?.length ? 'danger' : 'success'">{{ evalData.regressions?.length || 0 }}</strong>
            </div>
          </div>
          <div class="evaluation-layout">
            <section class="workspace-card">
              <div class="card-heading">
                <div>
                  <span class="kicker">QUALITY SCORES</span>
                  <h2>平均评分</h2>
                </div>
              </div>
              <p v-if="!Object.keys(evalData.avg_scores || {}).length" class="muted">没有有效评分，请查看失败原因。</p>
              <div class="score-list">
                <div v-for="(value, key) in evalData.avg_scores" :key="key">
                  <span>{{ key }}</span>
                  <i>
                    <b :style="{ width: `${Math.max(0, Math.min(Number(value) * 100, 100))}%` }"></b>
                  </i>
                  <strong>{{ Number(value).toFixed(2) }}</strong>
                </div>
              </div>
            </section>
            <section class="workspace-card">
              <div class="card-heading">
                <div>
                  <span class="kicker">RECOMMENDATIONS</span>
                  <h2>优化建议</h2>
                </div>
              </div>
              <p v-if="evalData.regression_note" class="muted">{{ evalData.regression_note }}</p>
              <div v-if="evalData.recommendations?.length" class="recommendations">
                <p v-for="(item, index) in evalData.recommendations" :key="index">{{ item }}</p>
              </div>
              <p v-else class="muted">本次评测没有返回额外建议。</p>
              <div v-for="(result, index) in evalData.regressions || []" :key="index" class="evaluation-warning">
                <strong class="danger">回归问题</strong>
                <p>{{ typeof result === 'string' ? result : formatJson(result) }}</p>
              </div>
              <div v-for="result in (evalData.results || []).filter(item => item.metadata?.judge_failed)" :key="result.test_id" class="evaluation-warning">
                <strong class="danger">{{ result.test_id }}：评分失败</strong>
                <p>{{ result.metadata.judge_error || '模型未返回有效评分' }}</p>
                <small>{{ result.metadata.judge_attempts ?? '—' }} 次尝试</small>
              </div>
            </section>
          </div>
        </div>
        <div v-else class="evaluation-empty">
          <span class="empty-emblem">
            <AppIcon name="chart" />
          </span>
          <h2>{{ busy && pendingAction === 'evaluation' ? '正在检验每一份答案。' : '了解 Agent 的表现' }}</h2>
          <p>{{ busy && pendingAction === 'evaluation' ? '评测需要一些时间，结果返回后会显示在这里。' : '运行一次评测，了解 Agent 的表现与改进空间。' }}</p>
          <div class="evaluation-dimensions">
            <span>意图识别</span>
            <span>回复质量</span>
            <span>回归检测</span>
          </div>
        </div>
      </section>
    </main>
    <dialog ref="inspectorDialog" class="inspector-dialog" @click="closeOnBackdrop" aria-labelledby="inspector-title">
      <div class="drawer-heading">
        <div>
          <AppIcon name="panel" />
          <h2 id="inspector-title">运行详情</h2>
        </div>
        <button class="icon-button" aria-label="关闭运行详情" @click="inspectorDialog.close()">
          <AppIcon name="close" />
        </button>
      </div>
      <RequestInspector :last-response="lastResponse" :last-trace="lastTrace" :busy="busy && pendingAction === 'chat'" :monitor-data="monitorData" @refresh="loadMonitor" />
    </dialog>
    <dialog ref="connectionDialog" class="connection-dialog" @click="closeOnBackdrop" aria-labelledby="connection-title">
      <div class="dialog-heading">
        <div>
          <span class="kicker">CONNECTION</span>
          <h2 id="connection-title">连接配置</h2>
        </div>
        <button class="icon-button" aria-label="关闭连接配置" @click="connectionDialog.close()">
          <AppIcon name="close" />
        </button>
      </div>
      <p class="dialog-description">配置 {{ currentBackend.label }} 服务与当前会话。</p>
      <form @submit.prevent="saveConnection">
        <label>
          <span>服务地址</span>
          <input v-model="connectionDraft.endpoint" required placeholder="/api/python 或 http://localhost:8000" />
          <small>使用代理路径或完整的 HTTP / HTTPS 地址。</small>
        </label>
        <label>
          <span>用户 ID</span>
          <input v-model="connectionDraft.userId" placeholder="u1001" />
        </label>
        <label>
          <span>会话 ID</span>
          <input v-model="connectionDraft.conversationId" placeholder="留空以自动生成" />
        </label>
        <label v-if="settings.backend === 'python'">
          <span>API 访问 Token（启用鉴权时填写，仅本页保存）</span>
          <input v-model="connectionDraft.pythonToken" type="password" autocomplete="off" placeholder="不是模型 API Key" />
        </label>
        <div class="dialog-health">
          <i :class="healthOk ? 'online' : 'offline'"></i>
          <span>{{ healthOk ? '服务已连接' : healthLabel }}</span>
          <button type="button" class="text-button" @click="checkHealth">
            检查当前连接
            <AppIcon name="refresh" />
          </button>
        </div>
        <details v-if="statusText" class="connection-detail">
          <summary>查看连接详情</summary>
          <pre>{{ statusText }}</pre>
        </details>
        <div class="dialog-actions">
          <button type="button" class="quiet-button" @click="connectionDialog.close()">取消</button>
          <button type="submit">
            保存配置
            <AppIcon name="check" />
          </button>
        </div>
      </form>
    </dialog>
  </div>
</template>

<script setup>
import { computed, nextTick, onBeforeUnmount, onMounted, reactive, ref, watch } from 'vue'
import {
  addKnowledge,
  backendMeta,
  createInitialSettings,
  reloadSkills,
  requestChatStream,
  requestHealth,
  requestKnowledgeStats,
  requestMonitor,
  requestSearch,
  requestToolTrace,
  requestSkills,
  runEvaluation as requestEvaluation,
  saveSettings,
  uploadKnowledge
} from './lib/backends'

import AppIcon from './components/AppIcon.vue'
import RequestInspector from './components/RequestInspector.vue'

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
} from './lib/conversationStore'
import { createRequestState } from './lib/requestState'

const settings = reactive(createInitialSettings())
const requestState = createRequestState(settings)
const activeView = ref('chat')
const messages = ref([])
const conversations = ref([])
const activeSessionId = ref('')
const sessionDropdown = ref(null)
const draft = ref('')
const busy = ref(false)
const healthOk = ref(false)
const healthLabel = ref('未检查')
const statusText = ref('')
const knowledgeCount = ref('-')
const searchQuery = ref('退款多久能到账')
const searchResults = ref([])
const docTitle = ref('')
const docContent = ref('')
const messageList = ref(null)
const composerInput = ref(null)
const connectionDialog = ref(null)
const inspectorDialog = ref(null)
const connectionDraft = reactive({ endpoint: '', userId: '', conversationId: '', pythonToken: '' })
const pendingAction = ref('')
const searched = ref(false)
const views = [
  { id: 'chat', label: '协同工作台', icon: 'chat' },
  { id: 'knowledge', label: '企业知识库', icon: 'book' },
  { id: 'evaluation', label: '质量评测', icon: 'chart' }
]
const prompts = [
  { label: '复合协同排查', desc: '401 登录异常 + 重复扣款协同', icon: 'route', text: '登录一直 401，而且刚才还重复扣款了' },
  { label: '技术故障诊断', desc: '排查 401 / 500 错误码与接口异常', icon: 'sliders', text: '登录一直 401，页面总是报 500 错误，应该怎么排查？' },
  { label: '重复扣款与退款', desc: '核验重复扣款流水与退款时效', icon: 'document', text: '我被重复扣款了，订单号是 #12345，退款什么时候到账？' },
  { label: '发票抬头修改', desc: '开票进度查询与抬头红冲重开', icon: 'document', text: '帮我开发票，之前提交的发票抬头需要修改' },
  { label: '订单履约查询', desc: '查询订单状态与物流配送进度', icon: 'search', text: '我的订单 #12345 什么时候到？物流多久更新？' },
  { label: '运营升级通道', desc: '紧急投诉与高优人工接管', icon: 'alert', text: '这个问题太紧急了，我要投诉，帮我转人工处理' }
]
const currentView = computed(() => views.find(view => view.id === activeView.value))
const monitorData = ref({ agent_stats: {}, tool_stats: {}, active_alerts: [], suggestions: [] })
const skillsData = ref({ count: 0, skills: [], errors: [] })
const lastResponse = ref(null)
const lastTrace = ref(null)
const evalData = ref(null)
const toast = ref('')
let toastTimer
let messageSequence = 0

const currentBackend = computed(() => backendMeta(settings.backend, settings))
const currentScopeKey = computed(() => conversationScopeKey(settings, currentBackend.value.baseUrl))
const currentConversationTitle = computed(() => deriveConversationTitle(messages.value))
const docsUrl = computed(() => `${currentBackend.value.baseUrl}/docs`)
const userInitial = computed(() => (settings.userId || 'U').slice(0, 1).toUpperCase())

watch(() => settings.conversationId, persist)
onMounted(() => {
  restoreScopeConversations()
  refreshConsole()
})
onBeforeUnmount(() => {
  requestState.invalidate()
  clearTimeout(toastTimer)
})

function persist() { saveSettings(settings) }

function cloneState(value) {
  return value ? JSON.parse(JSON.stringify(value)) : null
}

function persistCurrentConversation() {
  if (!sanitizeMessages(messages.value).length) return
  if (!activeSessionId.value) {
    activeSessionId.value = settings.conversationId || `local-${Date.now()}`
  }
  conversations.value = upsertConversation(conversations.value, {
    id: activeSessionId.value,
    conversationId: settings.conversationId || '',
    messages: messages.value,
    lastResponse: lastResponse.value,
    lastTrace: lastTrace.value
  })
  if (settings.conversationId) {
    activeSessionId.value = settings.conversationId
  }
  saveConversations(currentScopeKey.value, conversations.value)
}

function restoreScopeConversations() {
  conversations.value = loadConversations(currentScopeKey.value)
  if (settings.conversationId) {
    const found = findConversation(conversations.value, settings.conversationId)
    if (found) {
      activeSessionId.value = found.id
      messages.value = cloneState(found.messages) || []
      lastResponse.value = cloneState(found.lastResponse)
      lastTrace.value = cloneState(found.lastTrace)
      return
    }
    activeSessionId.value = settings.conversationId
    messages.value = []
    lastResponse.value = null
    lastTrace.value = null
    return
  }
  activeSessionId.value = ''
  messages.value = []
  lastResponse.value = null
  lastTrace.value = null
}

function performAction(name, action, ...args) {
  if (busy.value) return
  pendingAction.value = name
  return action(...args)
}

function openConnection() {
  connectionDraft.pythonToken = settings.pythonToken
  connectionDraft.endpoint = currentBackend.value.baseUrl
  connectionDraft.userId = settings.userId
  connectionDraft.conversationId = settings.conversationId
  connectionDialog.value.showModal()
}

function closeOnBackdrop(event) {
  const dialog = event.currentTarget
  if (event.target !== dialog) return
  const rect = dialog.getBoundingClientRect()
  if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) dialog.close()
}

function saveConnection() {
  const endpoint = connectionDraft.endpoint.trim().replace(/\/+$/, '')
  if (!endpoint || !(endpoint.startsWith('/') || /^https?:\/\//i.test(endpoint))) {
    showToast('请输入代理路径或 HTTP / HTTPS 服务地址')
    return
  }
  const changed = connectionDraft.pythonToken !== settings.pythonToken || endpoint !== currentBackend.value.baseUrl || connectionDraft.userId.trim() !== settings.userId || connectionDraft.conversationId.trim() !== settings.conversationId
  if (changed) {
    if (sanitizeMessages(messages.value).length > 0) {
      persistCurrentConversation()
    }
    requestState.invalidate()
    busy.value = false
    streaming.value = false
    messages.value = []
    lastResponse.value = null
    lastTrace.value = null
    searchResults.value = []
    searched.value = false
    evalData.value = null
    monitorData.value = { agent_stats: {}, tool_stats: {}, active_alerts: [], suggestions: [] }
    skillsData.value = { count: 0, skills: [], errors: [] }
    knowledgeCount.value = '—'
    healthOk.value = false
    healthLabel.value = '未检查'
    statusText.value = ''
  }
  const identityChanged = connectionDraft.userId.trim() !== settings.userId || endpoint !== currentBackend.value.baseUrl
  settings.endpoints[settings.backend] = endpoint
  settings.pythonToken = connectionDraft.pythonToken.trim()
  settings.userId = connectionDraft.userId.trim()
  settings.conversationId = identityChanged && connectionDraft.conversationId.trim() === settings.conversationId ? '' : connectionDraft.conversationId.trim()
  persist()
  if (changed) {
    restoreScopeConversations()
  }
  connectionDialog.value.close()
  refreshConsole()
  showToast('连接配置已保存')
}

async function copyMessage(content) {
  try {
    await navigator.clipboard.writeText(content)
    showToast('回复已复制')
  } catch {
    showToast('复制失败，请手动选择回复文字')
  }
}

async function refreshConsole() {
  await Promise.allSettled([checkHealth(), loadStats(), loadMonitor(), loadSkills()])
}

async function checkHealth() {
  const request = requestState.begin('health')

  try {
    const data = await requestHealth(request.backend, request.settings)
    if (!request.isCurrent()) return
    healthOk.value = data.status === 'ok'
    healthLabel.value = data.status || 'ok'
    statusText.value = JSON.stringify(data, null, 2)
  } catch (error) {
    if (!request.isCurrent()) return
    // 健康检查只更新状态，保留用户选择的后端。
    healthOk.value = false
    healthLabel.value = '不可用'
    statusText.value = error.message
  }
}

async function loadStats() {
  const request = requestState.begin('stats')
  try {
    const data = await requestKnowledgeStats(request.backend, request.settings)
    if (!request.isCurrent()) return
    knowledgeCount.value = data.total_chunks ?? data.totalChunks ?? '-'
  } catch {
    if (request.isCurrent()) knowledgeCount.value = '-'
  }
}

async function loadMonitor() {
  const request = requestState.begin('monitor')
  try {
    const data = await requestMonitor(request.backend, request.settings)
    if (request.isCurrent()) monitorData.value = { ...data, loaded: true }
  } catch {
    if (request.isCurrent()) monitorData.value = { agent_stats: {}, tool_stats: {}, active_alerts: [], suggestions: [] }
  }
}

async function loadSkills() {
  const request = requestState.begin('skills')
  try {
    const data = await requestSkills(request.backend, request.settings)
    if (request.isCurrent()) skillsData.value = data
  } catch {
    if (request.isCurrent()) skillsData.value = { count: 0, skills: [], errors: [] }
  }
}

async function reloadSkillSet() {
  const request = requestState.begin('action')
  busy.value = true
  try {
    const data = await reloadSkills(request.backend, request.settings)
    if (!request.isCurrent()) return
    skillsData.value = data
    showToast('Skills 已重新加载')
  } catch (error) {
    if (!request.isCurrent()) return
    statusText.value = error.message
    showToast('Skills 加载失败')
  } finally { if (request.isCurrent()) busy.value = false }
}

const streaming = ref(false)

async function sendMessage() {
  const content = draft.value.trim()
  if (!content || busy.value) return
  messages.value.push({ id: createMessageId(), role: 'user', content })
  if (!activeSessionId.value) {
    activeSessionId.value = settings.conversationId || `local-${Date.now()}`
  }
  persistCurrentConversation()
  draft.value = ''
  lastResponse.value = null
  lastTrace.value = null
  nextTick(() => messageList.value?.scrollTo({ top: messageList.value.scrollHeight, behavior: 'smooth' }))
  const request = requestState.begin('action')
  busy.value = true
  let streamMsg = null // 流式过程中的助手消息（首个文本片段到达时才创建）
  const scrollToEnd = () => nextTick(() => messageList.value?.scrollTo({ top: messageList.value.scrollHeight }))
  try {
    const response = await requestChatStream(request.backend, request.settings, content, {
      onDelta: text => {
        if (!request.isCurrent()) return
        if (!streamMsg) {
          messages.value.push({ id: createMessageId(), role: 'assistant', content: '', meta: '' })
          streamMsg = messages.value[messages.value.length - 1]
          streaming.value = true
        }
        streamMsg.content += text
        scrollToEnd()
      },
      onReset: () => { // 工具调用前的铺垫文本或 Agent 降级重试：丢弃已显示的片段
        if (streamMsg) messages.value = messages.value.filter(item => item.id !== streamMsg.id)
        streamMsg = null
        streaming.value = false
      }
    })
    if (!request.isCurrent()) return
    if (response.conversationId && !settings.conversationId) {
      settings.conversationId = response.conversationId
      persist()
    }
    const trace = await loadToolTrace(response.requestId, request)
    if (!request.isCurrent()) return
    lastResponse.value = response
    lastTrace.value = trace
    const meta = [
      response.intent,
      response.primaryAgentRole || response.primaryAgent || response.agentType,
      response.supportingAgentRoles?.length ? `协同: ${response.supportingAgentRoles.join(' / ')}` : '',
      response.knowledgeUsed ? 'RAG' : response.ragGated ? '意图门控' : '',
      response.escalated ? '转人工' : ''
    ].filter(Boolean).join(' · ')
    const finalMessage = {
      role: 'assistant',
      content: response.response,
      meta,
      primaryAgentRole: response.primaryAgentRole,
      supportingAgentRoles: response.supportingAgentRoles || [],
      knowledgeUsed: response.knowledgeUsed,
      ragGated: response.ragGated,
      escalated: response.escalated,
      entityList: buildEntityList(response.entities),
      agentOutputs: response.agentOutputs || [],
      trace: lastTrace.value?.trace || null
    }
    if (streamMsg) Object.assign(streamMsg, finalMessage)
    else messages.value.push({ id: createMessageId(), ...finalMessage })
    persistCurrentConversation()
    await loadMonitor()
  } catch (error) {
    if (!request.isCurrent()) return
    if (streamMsg) messages.value = messages.value.filter(item => item.id !== streamMsg.id)
    messages.value.push({ id: createMessageId(), role: 'assistant', content: error.message, meta: '请求失败', error: true })
    persistCurrentConversation()
  } finally {
    streaming.value = false
    if (!request.isCurrent()) return
    busy.value = false
    await nextTick()
    messageList.value?.scrollTo({ top: messageList.value.scrollHeight, behavior: 'smooth' })
  }
}

function usePrompt(prompt) { draft.value = prompt; nextTick(() => composerInput.value?.focus()) }

function resetActiveConversationStage() {
  requestState.invalidate()
  busy.value = false
  streaming.value = false
  messages.value = []
  lastResponse.value = null
  lastTrace.value = null
  activeSessionId.value = ''
  settings.conversationId = ''
  persist()
}

function clearConversation() {
  const hadMessages = sanitizeMessages(messages.value).length > 0
  if (hadMessages) {
    persistCurrentConversation()
  }
  resetActiveConversationStage()
  if (sessionDropdown.value) sessionDropdown.value.open = false
  if (hadMessages) {
    showToast('已开启新会话，原对话已保存至历史会话')
  }
}

function selectConversation(sessionId) {
  if (sanitizeMessages(messages.value).length > 0) {
    persistCurrentConversation()
  }
  const target = findConversation(conversations.value, sessionId)
  if (!target) return
  requestState.invalidate()
  busy.value = false
  streaming.value = false
  activeView.value = 'chat'
  activeSessionId.value = target.id
  settings.conversationId = target.conversationId || ''
  messages.value = cloneState(target.messages) || []
  lastResponse.value = cloneState(target.lastResponse)
  lastTrace.value = cloneState(target.lastTrace)
  persist()
  if (sessionDropdown.value) sessionDropdown.value.open = false
  nextTick(() => messageList.value?.scrollTo({ top: messageList.value.scrollHeight }))
}

function deleteConversation(sessionId) {
  const isCurrent = activeSessionId.value === sessionId || (settings.conversationId && settings.conversationId === sessionId)
  conversations.value = removeConversation(conversations.value, sessionId)
  saveConversations(currentScopeKey.value, conversations.value)
  if (isCurrent) {
    resetActiveConversationStage()
  }
  showToast('历史会话已删除')
}

async function searchKnowledge() {
  if (!searchQuery.value.trim() || busy.value) return
  const request = requestState.begin('action')
  busy.value = true
  try {
    const data = await requestSearch(request.backend, request.settings, searchQuery.value, 5)
    if (!request.isCurrent()) return
    searchResults.value = data.results || []
    searched.value = true
    showToast(`检索完成，返回 ${searchResults.value.length} 条结果`)
  } catch (error) {
    if (!request.isCurrent()) return
    statusText.value = error.message
    showToast('检索失败，请检查连接')
  } finally { if (request.isCurrent()) busy.value = false }
}

async function submitKnowledge() {
  if (!docTitle.value.trim() || !docContent.value.trim() || busy.value) return
  const request = requestState.begin('action')
  busy.value = true
  try {
    const data = await addKnowledge(request.backend, request.settings, [{ title: docTitle.value.trim(), content: docContent.value.trim() }])
    if (!request.isCurrent()) return
    statusText.value = JSON.stringify(data, null, 2)
    await loadStats()
    if (!request.isCurrent()) return
    showToast('文档已添加')
  } catch (error) {
    if (!request.isCurrent()) return
    statusText.value = error.message
    showToast('文档导入失败')
  } finally { if (request.isCurrent()) busy.value = false }
}

async function handleUpload(event) {
  const file = event.target.files?.[0]
  event.target.value = ''
  if (!file || busy.value) return
  if (file.size > 10 * 1024 * 1024) { showToast('文件不能超过 10 MB'); return }
  const request = requestState.begin('action')
  busy.value = true
  try {
    const data = await uploadKnowledge(request.backend, request.settings, file)
    if (!request.isCurrent()) return
    statusText.value = JSON.stringify(data, null, 2)
    await loadStats()
    if (!request.isCurrent()) return
    showToast(`${file.name} 导入成功`)
  } catch (error) {
    if (!request.isCurrent()) return
    statusText.value = error.message
    showToast('文件导入失败')
  } finally { if (request.isCurrent()) busy.value = false }
}

async function runEvaluation() {
  const request = requestState.begin('action')
  busy.value = true
  try {
    const data = await requestEvaluation(request.backend, request.settings, null, {
      isCurrent: request.isCurrent,
      onProgress: job => {
        if (request.isCurrent()) statusText.value = `评测任务 ${job.job_id}：${job.status === 'queued' ? '排队中' : '运行中'}，已完成 ${job.completed}/${job.total} 组`
      }
    })
    if (!request.isCurrent()) return
    evalData.value = data
    showToast(data.status === 'failed' ? '评测执行失败，请查看结果' : data.status === 'partial' ? '评测部分完成，请查看失败原因' : '评测完成')
  } catch (error) {
    if (!request.isCurrent()) return
    statusText.value = error.message
    showToast('评测运行失败')
  } finally { if (request.isCurrent()) busy.value = false }
}

async function loadToolTrace(requestId, request = requestState.begin('trace')) {
  try {
    return await requestToolTrace(request.backend, request.settings, requestId)
  } catch {
    return null
  }
}

function formatPercent(value) {
  const number = Number(value || 0)
  return `${(number <= 1 ? number * 100 : number).toFixed(1)}%`
}

function formatJson(value) {
  try {
    return JSON.stringify(value ?? {}, null, 2)
  } catch {
    return String(value ?? '')
  }
}

function buildEntityList(entities) {
  if (!entities || typeof entities !== 'object') return []
  const labelMap = { order_id: '订单号', amount: '金额', error_code: '错误码', date: '日期' }
  return Object.entries(entities)
    .filter(([, val]) => val !== null && val !== undefined && (!Array.isArray(val) || val.length > 0))
    .map(([key, val]) => ({
      key,
      label: labelMap[key] || key,
      value: Array.isArray(val) ? val.join(', ') : String(val)
    }))
}

function createMessageId() {
  messageSequence += 1
  return `message-${Date.now()}-${messageSequence}`
}

function showToast(message) {
  toast.value = message
  clearTimeout(toastTimer)
  toastTimer = setTimeout(() => { toast.value = '' }, 2600)
}
</script>
