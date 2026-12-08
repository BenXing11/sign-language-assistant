// Decides when a stream of per-frame predictions becomes a typed letter.
//
// Kept free of the DOM and of the camera so it can be tested directly
// (scripts/test_gate.mjs). Everything that can go wrong in the app - a letter
// typed twice because a hand was held still, a letter typed mid-transition,
// a low-confidence guess leaking into the transcript - is decided here.

export const DEFAULTS = {
  holdFrames: 6, // about 200 ms at 30 fps
  confidence: 0.62, // below this, never type
  releaseMs: 260, // hand gone this long means "ready for the next letter"
};

export function createGate(options = {}) {
  const { holdFrames, confidence, releaseMs } = { ...DEFAULTS, ...options };

  let candidate = null;
  let hold = 0;
  let locked = false;
  let lockedLabel = null;
  let lastHandAt = -Infinity;

  const reset = () => {
    candidate = null;
    hold = 0;
  };

  return {
    /**
     * Feed one frame's prediction.
     * @returns {{committed: string|null, state: string, remaining?: number}}
     */
    frame(label, probability, now) {
      lastHandAt = now;

      if (locked && label !== lockedLabel) locked = false;

      if (probability < confidence) {
        reset();
        return { committed: null, state: "unsure" };
      }

      if (locked) return { committed: null, state: "locked" };

      if (label === candidate) hold += 1;
      else {
        candidate = label;
        hold = 1;
      }

      if (hold >= holdFrames) {
        locked = true;
        lockedLabel = label;
        reset();
        return { committed: label, state: "committed" };
      }

      return { committed: null, state: "holding", remaining: holdFrames - hold };
    },

    /**
     * Call on frames with no hand. Returns true when the gate has just become
     * ready again, so the caller knows to redraw the hint.
     */
    idle(now) {
      if (now - lastHandAt <= releaseMs) return false;
      const changed = locked || candidate !== null;
      locked = false;
      lockedLabel = null;
      reset();
      return changed;
    },

    get locked() {
      return locked;
    },
  };
}
