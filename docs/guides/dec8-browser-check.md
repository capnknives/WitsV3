# Browser check: stop button and the activity line (C7a)

A hand check for what PR #115 added to the chat page. About five minutes. It needs WITS
running with the model; nothing here is measured by `scripts/pc/run_dec8_checks.ps1`.

Start WITS from the folder you want to check (it must be at `main` from December 8 or
later), then open the chat page:

```powershell
.venv\Scripts\python.exe run_web.py --front-door native
```

`--front-door native` runs the chat on the native tool loop, where C7a lives. Since
December 8, 2026 `config.yaml` says `native` too, so the option is only needed on an older
checkout or a `config.local.yaml` that sets `legacy`. The startup lines show
"Front door: native".

Open `http://localhost:8000` and sign in as the owner. If the page looks unchanged, reload
once with Ctrl+F5: the browser may still hold the old `app.js`.

Write down pass or fail for each line, and what you saw for any fail.

## Stop button

| # | Do this | Expect |
|---|---------|--------|
| 1 | Look at the send button before typing | An arrow; hovering shows "Send" |
| 2 | Send "write me a detailed 800 word guide to looking after a sourdough starter" | While WITS works, the same button is a square; hovering shows "Stop" |
| 3 | Click Stop a few seconds in | The "WITS is working" line goes away, a small "Stopped." note appears, the button is an arrow again and the text box has the cursor |
| 4 | Send "hello" straight after | A normal reply. Nothing from the stopped turn shows up later |
| 5 | Reload the page and open the same conversation | The stopped turn shows your message with the reply "Stopped before finishing." |
| 6 | Send another long request; while it runs, type a few words and press Enter | Nothing happens: Enter does not stop the turn and your words stay in the box |
| 7 | Now click Stop | The turn stops and the words you typed are still in the box |

## One activity line per turn

| # | Do this | Expect |
|---|---------|--------|
| 8 | Send "hi" | A reply with no activity line at all |
| 9 | Send "what is 23 times 19, and what is today's date?" | One collapsed line above the reply, such as "Used 2 tools: calculator, datetime". Not one chip per tool call |
| 10 | Click that line | It opens: a chip for each call, and a "… output" card for each result that opens on its own |
| 11 | Send "search the web for how to look after a sourdough starter and give me the short version" | Again exactly one line for the turn, however many calls were made. A tool called twice is named once, with the number of calls in brackets |
| 12 | Scroll back up | Each earlier turn still has its own single line; lines from different turns have not merged |

A grey "thinking…" block, where the model shows one, is separate from the activity line and
is expected.

## On the phone (optional)

Repeat 2, 3 and 9 from the phone over Tailscale. The Stop button should be easy to hit with
a thumb and the activity line should not push the page sideways.

## What to report

The numbers that failed and what you saw, or "all 12 pass". A screenshot of any fail helps.
Token-by-token streaming and approval cards are not part of this check; they wait for the
UI packages (U3 and U5).
