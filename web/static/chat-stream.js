/* WitsV3 Web UI: the live draft of a reply while its tokens stream (plan C7, U3).
 *
 * The draft is plain text set with textContent only. It is never the saved
 * reply: the "result" event replaces it, and the caller draws that result
 * (with WitsMarkdown) as before. Events are listed in
 * docs/architecture/chat-stream.md.
 */
"use strict";

(function (global) {
  /**
   * Draft for one turn. Nothing is added to chatEl until the first text
   * arrives, so turns that do not stream show no draft.
   * options.onChange runs after every change (the app passes its scroll helper).
   */
  function createDraft(chatEl, options) {
    const onChange = (options && options.onChange) || function () {};
    let node = null;
    let text = "";

    function remove() {
      if (node) node.remove();
      node = null;
      text = "";
    }

    return {
      /** Add streamed text; creates the draft element on the first call. */
      append(delta) {
        const value = String(delta || "");
        if (!value) return;
        if (!node) {
          node = document.createElement("div");
          node.className = "msg assistant draft";
          chatEl.appendChild(node);
        }
        text += value;
        node.textContent = text;
        onChange();
      },
      /** The server dropped this text (a tool round, a retry): take it off the page. */
      clear() {
        remove();
        onChange();
      },
      /** The reply or an error is about to be drawn: the draft goes away. */
      finish() {
        remove();
      },
      /** The turn was stopped: keep what was written, marked as cut off. */
      stop() {
        if (node) node.classList.add("cut-off");
        node = null;
        text = "";
      },
      /** True while draft text is on the page. */
      hasText() {
        return Boolean(node);
      },
    };
  }

  global.WitsStream = { createDraft };
})(window);
