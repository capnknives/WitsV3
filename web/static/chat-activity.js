/* WitsV3 Web UI: one collapsed activity line per chat turn (plan C7a).
 *
 * A turn's tool chips and tool output cards go inside a single <details>
 * element whose <summary> is one plain line, e.g. "Used 2 tools: read_file,
 * web_search". All model and tool text is set with textContent only.
 */
"use strict";

(function (global) {
  const CHIP_MAX_CHARS = 120;
  const SUMMARY_MAX_NAMES = 6;

  function makeNode(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function plural(count, word) {
    return `${count} ${word}${count === 1 ? "" : "s"}`;
  }

  /** Tool name from an event's text: "Called read_file" or "calculator(2+2)"; else null. */
  function toolNameFrom(text) {
    const value = String(text || "").trim();
    const called = /^Called ([\w.:-]+)$/.exec(value);
    if (called) return called[1];
    const invoked = /^([A-Za-z_][\w.:-]*)\(/.exec(value);
    return invoked ? invoked[1] : null;
  }

  /** The one-line summary for a turn's counts: named tool calls and other steps. */
  function summaryText(state) {
    const names = state.names.slice(0, SUMMARY_MAX_NAMES).join(", ");
    const extra = state.names.length - SUMMARY_MAX_NAMES;
    const more = extra > 0 ? `, +${extra} more` : "";
    const other = state.otherSteps;
    if (!state.calls) return other ? `Did ${plural(other, "step")}` : "Tool output";
    const calls = state.calls === state.names.length ? "" : ` (${plural(state.calls, "call")})`;
    const tail = other ? `, and ${plural(other, "other step")}` : "";
    return `Used ${plural(state.names.length, "tool")}${calls}: ${names}${more}${tail}`;
  }

  function recordStep(state, text) {
    const name = toolNameFrom(text);
    if (!name) {
      state.otherSteps += 1;
      return;
    }
    state.calls += 1;
    if (!state.names.includes(name)) state.names.push(name);
  }

  function toolChip(text) {
    return makeNode("div", "tool-chip", `🔧 ${String(text || "").slice(0, CHIP_MAX_CHARS)}`);
  }

  function observationCard(text, source) {
    const card = makeNode("details", "tool-output");
    card.appendChild(makeNode("summary", null, `🧾 ${source ? `${source} output` : "Tool output"}`));
    card.appendChild(makeNode("div", "tool-output-text", text || ""));
    return card;
  }

  /**
   * Activity line for one turn. Nothing is added to chatEl until the first
   * tool event, so turns without tools show no line.
   * options.onChange runs after every change (the app passes its scroll helper).
   */
  function createActivityLine(chatEl, options) {
    const onChange = (options && options.onChange) || function () {};
    const state = { calls: 0, names: [], otherSteps: 0 };
    let summaryEl = null;
    let bodyEl = null;

    function ensureElement() {
      if (bodyEl) return;
      const details = makeNode("details", "turn-activity");
      summaryEl = makeNode("summary", "turn-activity-summary");
      bodyEl = makeNode("div", "turn-activity-body");
      details.appendChild(summaryEl);
      details.appendChild(bodyEl);
      chatEl.appendChild(details);
    }

    function append(node) {
      ensureElement();
      bodyEl.appendChild(node);
      summaryEl.textContent = summaryText(state);
      onChange();
    }

    return {
      addTool(text) {
        recordStep(state, text);
        append(toolChip(text));
      },
      addObservation(text, source) {
        append(observationCard(text, source));
      },
      /** A plain line for something that ran no tool, e.g. a refused call (trace events). */
      addNote(text) {
        state.otherSteps += 1;
        append(makeNode("div", "tool-chip tool-note", String(text || "").slice(0, CHIP_MAX_CHARS)));
      },
    };
  }

  global.WitsActivity = { createActivityLine, toolNameFrom, summaryText };
})(window);
