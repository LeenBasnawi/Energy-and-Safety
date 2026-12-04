/**
 * useChat.ts
 * ==========
 * React hook for the AI Incident Analyst Chat panel.
 *
 * Manages:
 *   - messages        — ordered conversation history (user + assistant)
 *   - threadId        — backend conversation continuity token
 *   - loading         — true while a request is in-flight
 *   - error           — inline error string, null when clear
 *
 * Rules:
 *   - First message sends thread_id: null; backend returns a new threadId.
 *   - Follow-up messages send the stored threadId for conversation continuity.
 *   - Errors preserve existing conversation and threadId.
 *   - Concurrent sends are blocked while loading is true.
 */

import { useCallback, useState } from 'react'
import { sendChatMessage } from '../api/client'

export type ChatMessage = {
  role: 'user' | 'assistant'
  content: string
}

export type UseChatReturn = {
  messages: ChatMessage[]
  loading: boolean
  error: string | null
  send: (text: string) => Promise<void>
  reset: () => void
}

export function useChat(): UseChatReturn {
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [threadId, setThreadId] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const send = useCallback(
    async (text: string) => {
      const trimmed = text.trim()
      if (!trimmed || loading) return

      // Append the user message immediately for responsiveness
      const userMsg: ChatMessage = { role: 'user', content: trimmed }
      setMessages((prev) => [...prev, userMsg])
      setLoading(true)
      setError(null)

      try {
        const response = await sendChatMessage({
          message: trimmed,
          thread_id: threadId,
        })

        const assistantMsg: ChatMessage = {
          role: 'assistant',
          content: response.message,
        }
        setMessages((prev) => [...prev, assistantMsg])

        // Persist thread ID for conversation continuity
        if (response.thread_id) {
          setThreadId(response.thread_id)
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Request failed'
        setError(msg)
        // Preserve conversation and threadId — do not roll back user message
      } finally {
        setLoading(false)
      }
    },
    [loading, threadId],
  )

  /** Clear messages, threadId, and error — starts a fresh backend thread. */
  const reset = useCallback(() => {
    setMessages([])
    setThreadId(null)
    setError(null)
  }, [])

  return { messages, loading, error, send, reset }
}
