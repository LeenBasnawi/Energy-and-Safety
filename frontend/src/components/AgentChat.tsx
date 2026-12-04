/**
 * AgentChat.tsx
 * =============
 * AI Incident Analyst Chat panel.
 *
 * Advisory-only supplementary interaction surface for the
 * energy_safety_incident_agent. No autonomous operational actions.
 *
 * Features:
 *   - Scrollable message area with auto-scroll to latest message
 *   - Visually distinct user vs assistant bubbles
 *   - Textarea input — Enter sends, Shift+Enter inserts newline
 *   - Three starter prompt chips
 *   - Loading state ("Agent is thinking…")
 *   - Inline error display
 *   - New Chat button — clears messages, threadId, and error
 *   - Safe text rendering (white-space: pre-wrap, no dangerouslySetInnerHTML)
 *   - Send and input disabled while request is in-flight
 *
 * Safety:
 *   - No controls labelled Approve / Execute / Shutdown / Isolate /
 *     Change Setpoint / Authorize
 *   - Permanent safety note always visible
 */

import { useEffect, useRef, useState, type KeyboardEvent } from 'react'
import { useChat } from '../hooks/useChat'

// ---------------------------------------------------------------------------
// Starter prompts
// ---------------------------------------------------------------------------

const STARTER_PROMPTS = [
  'What does MEDIUM risk mean?',
  'How many P-TPT samples are required?',
  'What is the approved shutdown procedure?',
] as const

// ---------------------------------------------------------------------------
// AgentChat
// ---------------------------------------------------------------------------

export function AgentChat() {
  const { messages, loading, error, send, reset } = useChat()
  const [inputValue, setInputValue] = useState('')
  const messagesEndRef = useRef<HTMLDivElement>(null)
  const textareaRef = useRef<HTMLTextAreaElement>(null)

  // Auto-scroll to latest message
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, loading])

  function handleSend() {
    const text = inputValue.trim()
    if (!text || loading) return
    setInputValue('')
    send(text)
  }

  function handleKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      handleSend()
    }
  }

  function handleStarterPrompt(prompt: string) {
    if (loading) return
    setInputValue('')
    send(prompt)
  }

  function handleNewChat() {
    reset()
    setInputValue('')
    textareaRef.current?.focus()
  }

  const isEmpty = messages.length === 0

  return (
    <section
      aria-label="AI Incident Analyst Chat"
      style={{
        flex: '1 1 100%',
        backgroundColor: '#ffffff',
        border: '1px solid #e5e7eb',
        borderRadius: '8px',
        padding: '20px',
        display: 'flex',
        flexDirection: 'column',
        gap: '12px',
      }}
    >
      {/* ── Section header ── */}
      <div
        style={{
          display: 'flex',
          alignItems: 'flex-start',
          justifyContent: 'space-between',
          gap: '12px',
          flexWrap: 'wrap',
        }}
      >
        <div>
          <h2
            style={{
              margin: 0,
              fontSize: '0.95rem',
              fontWeight: 700,
              color: '#1f2328',
            }}
          >
            AI Incident Analyst Chat
          </h2>
          <p
            style={{
              margin: '4px 0 0 0',
              fontSize: '0.8rem',
              color: '#57606a',
            }}
          >
            Ask the agent about model results, risk classifications, sensor
            requirements, and project guidance.
          </p>
        </div>

        {/* New Chat button */}
        <button
          onClick={handleNewChat}
          disabled={loading}
          style={{
            flexShrink: 0,
            padding: '5px 12px',
            fontSize: '0.78rem',
            fontWeight: 500,
            border: '1px solid #e5e7eb',
            borderRadius: '6px',
            backgroundColor: '#f7f8fa',
            color: '#57606a',
            cursor: loading ? 'not-allowed' : 'pointer',
            opacity: loading ? 0.5 : 1,
          }}
        >
          New Chat
        </button>
      </div>

      {/* ── Permanent safety note ── */}
      <div
        style={{
          fontSize: '0.75rem',
          color: '#57606a',
          backgroundColor: '#f7f8fa',
          border: '1px solid #e5e7eb',
          borderRadius: '6px',
          padding: '6px 10px',
        }}
      >
        ⚠ Decision-support only. No autonomous operational actions are executed.
      </div>

      {/* ── Message area ── */}
      <div
        style={{
          minHeight: '220px',
          maxHeight: '400px',
          overflowY: 'auto',
          display: 'flex',
          flexDirection: 'column',
          gap: '10px',
          padding: '4px 0',
        }}
      >
        {isEmpty && !loading && (
          <p
            style={{
              margin: 0,
              fontSize: '0.82rem',
              color: '#a0aab4',
              textAlign: 'center',
              paddingTop: '48px',
            }}
          >
            No messages yet. Use a starter prompt or type a question below.
          </p>
        )}

        {messages.map((msg, i) => (
          <div
            key={i}
            style={{
              display: 'flex',
              justifyContent: msg.role === 'user' ? 'flex-end' : 'flex-start',
            }}
          >
            <div
              style={{
                maxWidth: '82%',
                padding: '10px 14px',
                borderRadius: msg.role === 'user' ? '12px 12px 2px 12px' : '12px 12px 12px 2px',
                backgroundColor: msg.role === 'user' ? '#3b82d4' : '#f7f8fa',
                color: msg.role === 'user' ? '#ffffff' : '#1f2328',
                border: msg.role === 'assistant' ? '1px solid #e5e7eb' : 'none',
                fontSize: '0.85rem',
                lineHeight: '1.55',
                whiteSpace: 'pre-wrap',
                wordBreak: 'break-word',
              }}
            >
              {msg.content}
            </div>
          </div>
        ))}

        {/* Loading indicator */}
        {loading && (
          <div style={{ display: 'flex', justifyContent: 'flex-start' }}>
            <div
              style={{
                padding: '10px 14px',
                borderRadius: '12px 12px 12px 2px',
                backgroundColor: '#f7f8fa',
                border: '1px solid #e5e7eb',
                fontSize: '0.82rem',
                color: '#57606a',
                fontStyle: 'italic',
              }}
            >
              Agent is thinking…
            </div>
          </div>
        )}

        {/* Scroll anchor */}
        <div ref={messagesEndRef} />
      </div>

      {/* ── Inline error ── */}
      {error && (
        <div
          role="alert"
          style={{
            fontSize: '0.78rem',
            color: '#cf222e',
            backgroundColor: '#fff8f8',
            border: '1px solid #ffcdd2',
            borderRadius: '6px',
            padding: '6px 10px',
          }}
        >
          {error}
        </div>
      )}

      {/* ── Starter prompt chips ── */}
      {isEmpty && (
        <div
          style={{
            display: 'flex',
            gap: '8px',
            flexWrap: 'wrap',
          }}
        >
          {STARTER_PROMPTS.map((prompt) => (
            <button
              key={prompt}
              onClick={() => handleStarterPrompt(prompt)}
              disabled={loading}
              style={{
                padding: '5px 11px',
                fontSize: '0.78rem',
                border: '1px solid #d0d7de',
                borderRadius: '20px',
                backgroundColor: '#ffffff',
                color: '#57606a',
                cursor: loading ? 'not-allowed' : 'pointer',
                opacity: loading ? 0.5 : 1,
                transition: 'background-color 0.1s',
              }}
            >
              {prompt}
            </button>
          ))}
        </div>
      )}

      {/* ── Input row ── */}
      <div
        style={{
          display: 'flex',
          gap: '8px',
          alignItems: 'flex-end',
        }}
      >
        <textarea
          ref={textareaRef}
          value={inputValue}
          onChange={(e) => setInputValue(e.target.value)}
          onKeyDown={handleKeyDown}
          disabled={loading}
          rows={2}
          placeholder="Ask a question… (Enter to send, Shift+Enter for newline)"
          style={{
            flex: 1,
            resize: 'vertical',
            padding: '8px 10px',
            fontSize: '0.85rem',
            border: '1px solid #d0d7de',
            borderRadius: '6px',
            fontFamily: 'inherit',
            lineHeight: '1.4',
            color: '#1f2328',
            backgroundColor: loading ? '#f7f8fa' : '#ffffff',
            outline: 'none',
            minHeight: '44px',
          }}
        />
        <button
          onClick={handleSend}
          disabled={loading || !inputValue.trim()}
          style={{
            padding: '8px 16px',
            fontSize: '0.85rem',
            fontWeight: 600,
            border: 'none',
            borderRadius: '6px',
            backgroundColor:
              loading || !inputValue.trim() ? '#d0d7de' : '#3b82d4',
            color: '#ffffff',
            cursor:
              loading || !inputValue.trim() ? 'not-allowed' : 'pointer',
            height: '44px',
            flexShrink: 0,
            transition: 'background-color 0.15s',
          }}
        >
          Send
        </button>
      </div>
    </section>
  )
}
