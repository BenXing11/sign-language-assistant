// Behavioural test for the letter gate. No browser needed:
//     node scripts/test_gate.mjs
//
// These are the ways a fingerspelling app becomes unusable, and each one has a
// test: letters typed on a glancing frame, letters typed twice, the same letter
// impossible to type twice on purpose, a low-confidence guess leaking into the
// text, and a control class (delete) that must never act on its own.

import { createGate, DEFAULTS } from "../web/js/gate.js";
import { applyCommit, controlAction } from "../web/js/controls.js";

let failures = 0;

function check(name, actual, expected) {
  const ok = JSON.stringify(actual) === JSON.stringify(expected);
  if (!ok) {
    failures += 1;
    console.log(`FAIL ${name}\n  expected ${JSON.stringify(expected)}\n  actual   ${JSON.stringify(actual)}`);
  } else {
    console.log(`ok   ${name}`);
  }
}

/* 1. A steady letter is typed once, on the frame the hold completes. */
{
  const gate = createGate();
  const results = [];
  for (let i = 0; i < DEFAULTS.holdFrames + 2; i += 1) {
    results.push(gate.frame("A", 0.9, i * 33).committed);
  }
  check("steady A commits exactly once", results.filter(Boolean), ["A"]);
  check("A commits on the hold threshold", results.indexOf("A"), DEFAULTS.holdFrames - 1);
}

/* 2. Holding the shape afterwards does not repeat it. */
{
  const gate = createGate();
  for (let i = 0; i < DEFAULTS.holdFrames; i += 1) gate.frame("A", 0.9, i * 33);
  let repeats = 0;
  for (let i = 0; i < 60; i += 1) {
    if (gate.frame("A", 0.9, 1000 + i * 33).committed) repeats += 1;
  }
  check("held A does not repeat", repeats, 0);
}

/* 3. Moving to another letter releases the lock. */
{
  const gate = createGate();
  for (let i = 0; i < DEFAULTS.holdFrames; i += 1) gate.frame("A", 0.9, i * 33);
  const next = [];
  for (let i = 0; i < DEFAULTS.holdFrames + 1; i += 1) {
    next.push(gate.frame("B", 0.9, 500 + i * 33).committed);
  }
  check("A then B types both", next.filter(Boolean), ["B"]);
}

/* 4. A glancing hand (few frames) types nothing. */
{
  const gate = createGate();
  const quickly = [];
  for (let i = 0; i < DEFAULTS.holdFrames - 1; i += 1) {
    quickly.push(gate.frame("C", 0.9, i * 33).committed);
  }
  check("a hand passing through types nothing", quickly.filter(Boolean), []);
}

/* 5. Low confidence never types, however long it is held. */
{
  const gate = createGate();
  const unsure = [];
  for (let i = 0; i < 40; i += 1) {
    unsure.push(gate.frame("D", DEFAULTS.confidence - 0.01, i * 33).committed);
  }
  check("low confidence types nothing", unsure.filter(Boolean), []);
}

/* 6. Flickering between two letters never commits either. */
{
  const gate = createGate();
  const flicker = [];
  for (let i = 0; i < 40; i += 1) {
    flicker.push(gate.frame(i % 2 ? "E" : "F", 0.9, i * 33).committed);
  }
  check("flickering between letters types nothing", flicker.filter(Boolean), []);
}

/* 7. Same letter twice on purpose: hand leaves, then comes back. */
{
  const gate = createGate();
  for (let i = 0; i < DEFAULTS.holdFrames; i += 1) gate.frame("L", 0.9, i * 33);
  gate.idle(DEFAULTS.holdFrames * 33 + DEFAULTS.releaseMs + 1);
  const again = [];
  for (let i = 0; i < DEFAULTS.holdFrames; i += 1) {
    again.push(gate.frame("L", 0.9, 2000 + i * 33).committed);
  }
  check("leaving and returning types L twice", again.filter(Boolean), ["L"]);
}

/* 8. A brief dropout shorter than the release window does not unlock. */
{
  const gate = createGate();
  for (let i = 0; i < DEFAULTS.holdFrames; i += 1) gate.frame("L", 0.9, i * 33);
  const unlocked = gate.idle(DEFAULTS.holdFrames * 33 + DEFAULTS.releaseMs - 50);
  check("short dropout does not unlock", unlocked, false);
}

/* 9. The control classes. The gate may report `del`, but the transcript must
 *    not act on it: a delete it did not mean destroys text the user spelled.
 *    Space stays allowed, so hand-space still works while fingerspelling. */
{
  const gate = createGate();
  let committed = null;
  for (let i = 0; i < DEFAULTS.holdFrames; i += 1) {
    const outcome = gate.frame("del", 0.9, i * 33);
    if (outcome.committed) committed = outcome.committed;
  }
  check("the gate still reports the delete shape", committed, "del");
  check("delete is blocked", controlAction("del"), "blocked");
  check("space is allowed", controlAction("space"), "space");
  check("a letter is a letter", controlAction("Q"), "letter");

  check("delete cannot remove a character", applyCommit(["A", "B"], "del"), ["A", "B"]);
  check("space appends one space", applyCommit(["A"], "space"), ["A", " "]);
  check("a letter appends itself", applyCommit(["A"], "K"), ["A", "K"]);
  check("applyCommit does not mutate its input", (() => {
    const tokens = ["A"];
    applyCommit(tokens, "del");
    return tokens;
  })(), ["A"]);
}

console.log(failures ? `\n${failures} check(s) failed.` : "\nAll gate checks passed.");
process.exit(failures ? 1 : 0);
