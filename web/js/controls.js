// What the two control classes mean for the transcript.
//
// The classifier has 26 outputs: the letters, plus `space` and `del`. Both are
// useful on purpose and both are dangerous by accident. Measured on this
// project's owner, the delete shape sits close to ordinary letters, and one
// mistaken `del` silently removes a character the user already spelled. The
// app has Space and Delete buttons, so a committed `del` is blocked here and
// only the button can delete. `space` is still allowed: a stray space is
// recoverable, and hand-space is useful while fingerspelling.
//
// Kept free of the DOM so scripts/test_gate.mjs can hold both directions still.

export function controlAction(label) {
  if (label === "space") return "space";
  if (label === "del") return "blocked";
  return "letter";
}

/**
 * The transcript after a committed class.
 *
 * @param {string[]} tokens current characters
 * @param {string} label committed class
 * @returns {string[]} a new array; the input is never mutated
 */
export function applyCommit(tokens, label) {
  const action = controlAction(label);
  if (action === "space") return [...tokens, " "];
  if (action === "blocked") return [...tokens];
  return [...tokens, ...label];
}
