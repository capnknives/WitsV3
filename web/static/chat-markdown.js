/* WitsV3 Web UI: the little markdown that chat replies are shown with.
 *
 * Handled: **bold**, `inline code` and ``` fenced code. Everything else stays
 * as written (the bubble keeps line breaks with white-space: pre-wrap).
 * Model text is split into tokens and every token is set with textContent
 * only; no markup from a reply is ever parsed as HTML.
 */
"use strict";

(function (global) {
  // Reason: a fence is taken first so ** and ` inside code are left alone.
  const FENCE = /```[^\n`]*\n([\s\S]*?)(?:\n```|```|$)/g;
  // Reason: bold stays on one line and needs a non-space at both ends, so
  // "2 ** 3" and a stray ** are not swallowed.
  const INLINE = /`([^`\n]+)`|\*\*(?=\S)([^\n]*?\S)\*\*/g;

  function push(tokens, kind, text) {
    if (text) tokens.push({ kind, text });
  }

  function inlineTokens(text, tokens) {
    let last = 0;
    INLINE.lastIndex = 0;
    for (let m = INLINE.exec(text); m; m = INLINE.exec(text)) {
      push(tokens, "text", text.slice(last, m.index));
      if (m[1] !== undefined) push(tokens, "code", m[1]);
      else push(tokens, "bold", m[2]);
      last = m.index + m[0].length;
    }
    push(tokens, "text", text.slice(last));
  }

  /** Split a reply into {kind, text} tokens; kind is text, bold, code or block. */
  function tokenize(text) {
    const value = String(text === undefined || text === null ? "" : text);
    const tokens = [];
    let last = 0;
    FENCE.lastIndex = 0;
    for (let m = FENCE.exec(value); m; m = FENCE.exec(value)) {
      inlineTokens(value.slice(last, m.index), tokens);
      push(tokens, "block", m[1]);
      last = m.index + m[0].length;
    }
    inlineTokens(value.slice(last), tokens);
    return tokens;
  }

  function tokenNode(token) {
    if (token.kind === "text") return document.createTextNode(token.text);
    const tag = token.kind === "bold" ? "strong" : token.kind === "block" ? "pre" : "code";
    const node = document.createElement(tag);
    if (token.kind === "block") node.className = "md-block";
    node.textContent = token.text;
    return node;
  }

  /** Replace node's children with the rendered reply. */
  function renderInto(node, text) {
    node.textContent = "";
    for (const token of tokenize(text)) node.appendChild(tokenNode(token));
    return node;
  }

  global.WitsMarkdown = { renderInto, tokenize };
})(window);
