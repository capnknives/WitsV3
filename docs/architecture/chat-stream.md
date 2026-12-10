---
title: "Chat stream: the events of /api/chat"
created: "2026-12-09"
last_updated: "2026-12-10"
status: "active"
---

# Chat stream: the events of `/api/chat`

This is the trace contract of UI package U3: every event the server sends for one chat
turn, what it carries, and who may see it. The page (`web/static/app.js`) and any other
client should rely on nothing that is not listed here.

`POST /api/chat` answers with Server-Sent Events. Each event is

```
event: <name>
data: <one JSON object>
```

## The three SSE events

| Event | When | Data |
|---|---|---|
| `session` | First, once | `session_id`, `role` (`owner`, `guest`, ...), `display_name` (guests; else null) |
| `stream` | Zero or more, in order | One payload, see below |
| `done` | Last, once | `final` (the reply as saved; for a guest, after the content check and redaction). Sometimes `owner_action` (`restart` or `shutdown`) or `content_blocked: true` |

A stopped turn (the client closes the connection) gets no `done`. The server saves
"Stopped before finishing." as the reply.

## `stream` payloads

Every payload has `type`, `content` (text) and `source` (the agent that sent it). Some
have `metadata` (an object). An `error` payload also has `user_error` and may have
`error_details`.

All `content` and `metadata` text can come from a model or a tool. A client must put it
in the page as text only (`textContent`), never as HTML.

| `type` | Sent by | `content` | `metadata` | Saved with the reply |
|---|---|---|---|---|
| `thinking` | Any agent | A progress or reasoning line | Sometimes | No |
| `action` | Legacy router path | What is about to run | Sometimes `tool_name` | Yes, in the turn's trace |
| `tool_call` | Native loop: one per tool that ran. Legacy path: tool progress | `Called <tool>` or a progress line | Native loop: `tool_name`, `ok` (true or false). Progress: `tool_name`, `progress_phase` | Yes, in the turn's trace |
| `observation` | Both paths | What a tool returned, or why a call was blocked | Sometimes | Yes, in the turn's trace |
| `trace` | Native loop | One plain sentence, e.g. `Refused a call to write_file` | `tool_name` ("" for a call written as text or a cut-off reply), `outcome` (`"rejected"` or `"capped"`), `reason` (the message the model was sent; `reply_token_cap` for a cut-off reply) | No |
| `token` | Native loop, owner turns only | The next piece of the reply being written | None | No |
| `draft_clear` | Native loop, owner turns only | Empty | None | No |
| `result` | Both paths | The reply | Sometimes | Yes: it is the reply |
| `error` | Both paths | A plain error message | Sometimes | Yes: it is the reply |

Other types in `core/schemas.py` (`clarification`, `warning`, `debug`, `goal_defined`,
`memory_search`) are passed through unchanged if an agent sends them; the page ignores
them.

### `trace`: calls that were refused

A call the native loop refuses before it runs sends no `tool_call` event, because
nothing ran. It sends one `trace` event instead. Two things refuse a call:

- the route (`agents/tool_tiers.py`): for example `use_tool` naming a tool that must be
  called directly;
- the turn guard (`core/tool_call_guard.py`): an unknown tool, arguments that fail the
  schema, a repeated identical call, or a tool call written as `<tool_call>` text.

A call that ran, whether it succeeded or failed, is a `tool_call` event with `ok`. A
call stopped by the write rules is an `observation` saying why. A guard `stop` ends
the turn with an `error` or `result`. None of these sends a `trace` event.

### `trace`: a reply that reached the length limit

Every model call of the native loop is sent `conversation.reply_token_cap` (default
4096) as Ollama's `num_predict`, so a model that never stops writing ends at the limit
and not at the request timeout. Thinking tokens count toward it. `0` sends no limit. When
Ollama reports that a reply was cut off there (`done_reason: "length"`), the loop sends
one `trace` event with `outcome: "capped"` (`agents/native_reply_cap.py`), and then:

- a reply with text is the turn's `result`, cut off where it ended;
- a reply with tool calls goes on as usual;
- a reply with no text and no tool call (the whole allowance went on thinking) ends the
  turn with an `error` that says so. The model is not asked again.

`trace` events are live only for now: they are not saved with the reply, so they are
not shown again after a reload.

### `token` and `draft_clear`: the reply as it is written

Set by `conversation.stream_tokens` (default true). The rules, in
`agents/native_token_stream.py`:

1. Tokens are sent only when the turn's role is exactly `owner`, there is no guest
   profile, and the model interface accepts `on_token`. A guest's reply is checked and
   redacted as a whole in `web/server.py`, so a guest never gets raw tokens. The server
   also drops `token` and `draft_clear` for any turn that is not the owner's.
2. `token` events are extra. The `result` event is unchanged and still carries the
   whole reply. A client that ignores `token` and `draft_clear` loses nothing.
3. A `token` is only ever a draft. It becomes the answer when a `result` follows with no
   `draft_clear` in between; the client then replaces the draft with the result.
4. `draft_clear` means: drop the draft text shown so far. It is sent when text was
   shown for a model call and that text is not the answer:
   - the reply also carried tool calls;
   - the reply was a tool call written as text;
   - the reply was sent back to the model for another round;
   - the model call was retried (the new attempt starts from nothing).
5. Text that could be a tool call written as text is held back: nothing from a `<`
   onward is sent until it is clear that it is not the start of `<tool_call>`, and once
   `<tool_call>` appears nothing more of that model call is sent.
6. An `error` also ends a draft. The client removes it and shows the error.
7. Thinking that Ollama reports apart from the reply (`message.thinking`) is never sent as tokens.
8. When the turn is stopped, the model call is cancelled. The page keeps the partial
   draft, marked as cut off; it is not saved.

`token` and `draft_clear` are never added to the saved reply, the turn's saved trace or
the guest audit log.

## Who sees what

| | Owner | Guest or any other role |
|---|---|---|
| `token`, `draft_clear` | Yes (native loop) | Never |
| `trace` | Yes (native loop) | Not sent today: guests use the legacy path |
| `metadata` | All of it, when it can be written as JSON | Only `progress_phase` |
| Everything else | Yes | Yes |

Metadata that cannot be written as JSON is dropped and the event is still sent
(`web/stream_payload.py`).

## Not built yet

The chat redesign that draws this trace (chat anatomy, U3's second half) waits on U1
and U2. Approval cards wait on U5. Until then the page shows `token` text as a plain
draft bubble (`web/static/chat-stream.js`) and `trace` events as a line in the turn's
activity line (`web/static/chat-activity.js`).
