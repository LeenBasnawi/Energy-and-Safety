import { Icon } from './Icon'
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
    const log = messagesEndRef.current
    if (log) log.scrollTop = log.scrollHeight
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

  return <section className="card chat" aria-label="AI Incident Analyst Chat">
    <div className="chat-top">
      <div className="bar">
        <h2><Icon name="spark" />AI Incident Analyst Chat</h2>
        <button className="quiet" onClick={handleNewChat} disabled={loading}><Icon name="plus" size={15} />New Chat</button>
      </div>
      <p className="sub">Ask about model results, risk classifications, sensor requirements, and project guidance.</p>
    </div>
    <div className="chat-body">
      {isEmpty ? <>
        <div className="welcome">
          <div className="spark"><Icon name="spark" size={32} /></div>
          <h3>How can I help?</h3>
          <p>Choose a question or write your own.</p>
        </div>
        <div className="prompts">
          <small>Suggested questions</small>
          {STARTER_PROMPTS.map(prompt => <button key={prompt} onClick={() => handleStarterPrompt(prompt)} disabled={loading}>
            {prompt}<Icon name="arrow" size={16} />
          </button>)}
        </div>
      </> : <div role="log" ref={messagesEndRef} className="messages">
        {messages.map((msg, i) => <div className={msg.role} key={i}>{msg.content}</div>)}
        {loading && <p>Waiting for analyst…</p>}
      </div>}
      {error && <p role="alert">{error}</p>}
      <div className="composer">
        <textarea ref={textareaRef} aria-label="Message the analyst" placeholder="Ask the analyst…" rows={2}
          value={inputValue} onChange={e => setInputValue(e.target.value)} onKeyDown={handleKeyDown} disabled={loading} />
        <div className="bar"><small>Shift + Enter for a new line</small>
          <button className="primary" onClick={handleSend} disabled={loading || !inputValue.trim()}>
            Send<Icon name="send" size={16} />
          </button>
        </div>
      </div>
    </div>
    <div className="notice"><Icon name="shield" size={18} />Decision-support only. No autonomous operational actions are executed.</div>
  </section>
}
