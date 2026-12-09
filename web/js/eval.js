// Renders /api/eval. Deliberately dumb: it formats numbers and never computes
// a score of its own, so a figure on this page can always be traced to a file.

const root = document.getElementById("eval-root");

/** Tiny DOM helper so the structure below stays readable. */
function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else node.setAttribute(key, value);
  }
  for (const child of children) {
    if (child == null) continue;
    node.append(child.nodeType ? child : document.createTextNode(child));
  }
  return node;
}

function percent(value) {
  if (value == null) return "—";
  return `${(value * 100).toFixed(1)}%`;
}

function figure(value) {
  return value == null ? "—" : Number(value).toLocaleString("en-GB");
}

function card(title, eyebrow, ...body) {
  return el(
    "section",
    { class: "panel eval-card", "aria-labelledby": `card-${eyebrow}` },
    el("p", { class: "eyebrow", id: `card-${eyebrow}` }, title),
    ...body,
  );
}

function empty(message) {
  return el("p", { class: "empty-note" }, message);
}

// ------------------------------------------------------------- dataset result

function lettersCard(report) {
  if (!report) {
    return card(
      "Dataset hold-out",
      "letters",
      empty(
        "No training report yet. Run scripts/extract_letters.py and scripts/train_letters.py, " +
          "then reload this page.",
      ),
    );
  }

  const accuracy = report.accuracy ?? {};
  const split = report.split ?? {};

  const stats = el(
    "dl",
    { class: "stats stats--four" },
    stat("Train", percent(accuracy.train)),
    stat("Validation", percent(accuracy.val)),
    stat("Hold-out", percent(accuracy.test)),
    stat("Hold-out, mirrored", percent(accuracy.test_mirrored_left_hand)),
  );

  const head = el(
    "div",
    { class: "metric" },
    el("span", { class: "metric__value" }, percent(accuracy.test)),
    el(
      "span",
      { class: "metric__label" },
      `correct on ${figure(split.test)} held-out samples from the same signer`,
    ),
  );

  // Per-class accuracy, weakest first so the honest part reads first.
  const classes = report.classes ?? [];
  const perClass = report.per_class ?? {};
  const ordered = [...classes].sort(
    (a, b) => (perClass[a]?.accuracy ?? 0) - (perClass[b]?.accuracy ?? 0),
  );

  const classList = el(
    "div",
    { class: "classgrid" },
    ...ordered.map((label) => {
      const entry = perClass[label] ?? {};
      const value = entry.accuracy ?? 0;
      return el(
        "div",
        { class: "classrow" },
        el("span", { class: "classrow__label" }, label),
        el(
          "span",
          { class: "classrow__bar" },
          el("span", {
            class: "classrow__fill",
            style: `width:${Math.max(2, value * 100).toFixed(1)}%`,
          }),
        ),
        el("span", { class: "classrow__value" }, percent(entry.accuracy)),
      );
    }),
  );

  const confusions = (report.top_confusions ?? []).slice(0, 8);
  const confusionList = confusions.length
    ? el(
        "ul",
        { class: "confusions" },
        ...confusions.map((item) =>
          el(
            "li",
            {},
            el("b", {}, item.truth),
            " read as ",
            el("b", {}, item.predicted_as),
            el("span", { class: "confusions__count" }, `× ${item.count}`),
          ),
        ),
      )
    : el("p", { class: "empty-note" }, "No misclassifications on the hold-out.");

  return widen(
    card(
      "Dataset hold-out",
      "letters",
      head,
      stats,
      el(
        "p",
        { class: "caveat" },
        report.caveat ??
          "This measures the dataset, not your hand. The webcam result is reported separately.",
      ),
      el("h2", { class: "sub-title" }, "Per letter, weakest first"),
      classList,
      el("h2", { class: "sub-title" }, "Most frequent mistakes"),
      confusionList,
      el(
        "details",
        { class: "details" },
        el("summary", {}, "Full confusion matrix"),
        el("img", {
          class: "confusion-image",
          src: "/eval/confusion.png",
          alt: "Confusion matrix of the letters model on the held-out split",
          loading: "lazy",
        }),
      ),
      el(
        "p",
        { class: "footnote" },
        `${figure(report.samples)} samples · ${classes.length} classes · normalizer ${report.normalizer} · ` +
          `split ${figure(split.train)} train / ${figure(split.val)} val / ${figure(split.test)} test`,
      ),
    ),
  );
}

/** A card that takes the full grid width - used for the main result. */
function widen(node) {
  node.classList.add("eval-card--wide");
  return node;
}

function stat(label, value) {
  return el("div", { class: "stat" }, el("dt", {}, label), el("dd", {}, value));
}

// -------------------------------------------------------------- webcam result

function webcamCard(report) {
  if (!report) {
    return card(
      "Your webcam",
      "webcam",
      el("h2", { class: "sub-title" }, "Not measured yet"),
      el(
        "p",
        { class: "body" },
        "This is the number that decides whether the app is usable: the same classifier, " +
          "reading the project owner's hand through a laptop camera in a real room. Record " +
          "samples on the Record page, export the JSON, and run " +
          "scripts/evaluate_webcam.py; the result appears here.",
      ),
    );
  }

  const coverage = report.coverage ?? {};
  const stats = el(
    "dl",
    { class: "stats stats--four" },
    stat("Samples", figure(report.samples)),
    stat(
      "Letters covered",
      `${figure(coverage.letters_recorded)} / ${figure(coverage.letters_total)}`,
    ),
    stat("Mean confidence", report.confidence?.mean?.toFixed?.(3) ?? "—"),
    stat(
      `Below ${report.confidence?.threshold ?? 0.5}`,
      figure(report.confidence?.below_threshold),
    ),
  );

  const perClass = report.per_class ?? {};
  const ordered = Object.keys(perClass).sort(
    (a, b) => (perClass[a]?.accuracy ?? 0) - (perClass[b]?.accuracy ?? 0),
  );

  const classList = el(
    "div",
    { class: "classgrid" },
    ...ordered.map((label) => {
      const entry = perClass[label] ?? {};
      const value = entry.accuracy ?? 0;
      return el(
        "div",
        { class: "classrow" },
        el("span", { class: "classrow__label" }, label),
        el(
          "span",
          { class: "classrow__bar" },
          el("span", {
            class: "classrow__fill",
            style: `width:${Math.max(2, value * 100).toFixed(1)}%`,
          }),
        ),
        el("span", { class: "classrow__value" }, percent(entry.accuracy)),
      );
    }),
  );

  const missing = coverage.missing ?? [];
  const confusions = (report.confusions ?? []).slice(0, 6);

  return card(
    "Your webcam",
    "webcam",
    el(
      "div",
      { class: "metric" },
      el("span", { class: "metric__value" }, percent(report.accuracy?.overall)),
      el("span", { class: "metric__label" }, "correct on your own recordings"),
    ),
    stats,
    el("p", { class: "caveat" }, report.caveat ?? ""),
    missing.length
      ? el("p", { class: "body" }, `Not recorded yet: ${missing.join(", ")}.`)
      : null,
    el("h2", { class: "sub-title" }, "Per letter on your camera"),
    classList,
    confusions.length
      ? el("h2", { class: "sub-title" }, "What it got wrong")
      : null,
    confusions.length
      ? el(
          "ul",
          { class: "confusions" },
          ...confusions.map((item) =>
            el(
              "li",
              {},
              el("b", {}, item.truth),
              " read as ",
              el("b", {}, item.predicted_as),
              el("span", { class: "confusions__count" }, `× ${item.count}`),
            ),
          ),
        )
      : null,
    el(
      "p",
      { class: "footnote" },
      `measured ${report.measured_at ?? "unknown"} · ${(report.files ?? []).length} export file(s) · ` +
        `model ${report.model?.name ?? "?"} v${report.model?.version ?? "?"}`,
    ),
  );
}

// --------------------------------------------------------- personal calibration

function personalCard(report) {
  if (!report) {
    return card(
      "Your calibrated hand",
      "calibration",
      el("h2", { class: "sub-title" }, "Not measured yet"),
      el(
        "p",
        { class: "body" },
        "Calibration finds the letters this classifier reads wrong on this signer's hand and " +
          "corrects only those. To know whether it works, record one session on the Calibrate page, " +
          "keep a second session apart as the test set, then run scripts/evaluate_personal.py. The " +
          "result appears here next to the two numbers above, never merged with them.",
      ),
    );
  }

  const accuracy = report.accuracy ?? {};
  const calibration = report.calibration ?? {};
  const test = report.test ?? {};
  const typed = report.typed ?? null;
  const perClass = report.per_class ?? {};
  const ordered = Object.keys(perClass).sort(
    (a, b) => (perClass[a]?.personal_accuracy ?? 0) - (perClass[b]?.personal_accuracy ?? 0),
  );

  const rows = el(
    "div",
    { class: "classgrid classgrid--pair" },
    ...ordered.map((label) => {
      const entry = perClass[label] ?? {};
      const value = entry.personal_accuracy ?? 0;
      return el(
        "div",
        { class: "classrow classrow--pair" },
        el("span", { class: "classrow__label" }, label),
        el(
          "span",
          { class: "classrow__bar" },
          el("span", {
            class: "classrow__fill",
            style: `width:${Math.max(2, value * 100).toFixed(1)}%`,
          }),
        ),
        el(
          "span",
          { class: "classrow__value" },
          `${percent(entry.base_accuracy)} → ${percent(entry.personal_accuracy)}`,
        ),
      );
    }),
  );

  const corrections = report.corrections ?? {};
  const fallback = report.fallback ?? null;
  const confusions = (report.confusions ?? []).slice(0, 6);
  const sweep = report.gate_sweep ?? [];
  const correctionEntries = Object.entries(corrections);

  const correctionList = correctionEntries.length
    ? el(
        "ul",
        { class: "confusions" },
        ...correctionEntries.map(([wrong, targets]) =>
          el(
            "li",
            {},
            el("b", {}, targets.join(" and ")),
            ` read as `,
            el("b", {}, wrong),
            el("span", { class: "confusions__count" }, "corrected"),
          ),
        ),
      )
    : el(
        "p",
        { class: "body" },
        "The shipped model already reads every calibrated letter correctly on this hand, so the " +
          "layer has nothing to change.",
      );

  const fallbackRow = fallback
    ? el(
        "div",
        {},
        el("h2", { class: "sub-title" }, "A different signer, with this layer on"),
        el(
          "dl",
          { class: "stats stats--four" },
          stat("Hold-out frames", figure(fallback.frames)),
          stat("Before", percent(fallback.base)),
          stat("After", percent(fallback.personal)),
          stat("Predictions changed", figure(fallback.changed)),
        ),
        fallback.changed
          ? el(
              "p",
              { class: "warning" },
              "This layer changed another signer's hands. A personal layer must never do that.",
            )
          : el(
              "p",
              { class: "caveat" },
              "The layer is fitted on one person's hand. It leaves the dataset signer's hold-out " +
                "frames exactly as the shipped model read them, which is the test that it cannot " +
                "manufacture a correction out of nothing.",
            ),
      )
    : null;

  return widen(
    card(
      "Your calibrated hand",
      "calibration",
      el(
        "div",
        { class: "metric" },
        el("span", { class: "metric__value" }, percent(accuracy.personal)),
        el(
          "span",
          { class: "metric__label" },
          `correct after calibration, from ${percent(accuracy.base)} before it`,
        ),
      ),
      el(
        "dl",
        { class: "stats stats--four" },
        stat("Holds learned from", figure(calibration.holds)),
        stat("Letters calibrated", figure((calibration.letters ?? []).length)),
        stat("Holds tested", figure(test.holds)),
        stat("Fixed / broken", `${figure(accuracy.fixed)} / ${figure(accuracy.broken)}`),
      ),
      typed
        ? el(
            "h2",
            { class: "sub-title" },
            "What the app would actually type",
          )
        : null,
      typed
        ? el(
            "p",
            { class: "body" },
            "The table below scores the average of each hold. The app types from the live " +
              `stream, so this replays that rule: ${typed.rule}. ` +
              (typed.holds_too_short
                ? `${figure(typed.holds_too_short)} hold(s) here are too short to ever type. `
                : "") +
              "A hold can be right on average and still never produce a letter.",
          )
        : null,
      typed
        ? el(
            "dl",
            { class: "stats stats--four" },
            stat(
              "Typed before",
              `${figure(typed.base.correct)} / ${figure(typed.holds)}`,
            ),
            stat(
              "Typed after",
              `${figure(typed.personal.correct)} / ${figure(typed.holds)}`,
            ),
            stat(
              "Wrong letter before / after",
              `${figure(typed.base.wrong)} / ${figure(typed.personal.wrong)}`,
            ),
            stat(
              "Nothing typed before / after",
              `${figure(typed.base.nothing)} / ${figure(typed.personal.nothing)}`,
            ),
          )
        : null,
      accuracy.leaky
        ? el(
            "p",
            { class: "warning" },
            "Calibration and test came from the same recording, so this number measures " +
              "memorisation. Keep one session out and run it again.",
          )
        : null,
      el("p", { class: "caveat" }, report.caveat ?? ""),
      el("h2", { class: "sub-title" }, "What calibration corrects"),
      correctionList,
      el("h2", { class: "sub-title" }, "Per letter, before and after"),
      rows,
      confusions.length ? el("h2", { class: "sub-title" }, "What it still gets wrong") : null,
      confusions.length
        ? el(
            "ul",
            { class: "confusions" },
            ...confusions.map((item) =>
              el(
                "li",
                {},
                el("b", {}, item.truth),
                " read as ",
                el("b", {}, item.predicted_as),
                el("span", { class: "confusions__count" }, `× ${item.count}`),
              ),
            ),
          )
        : null,
      sweep.length > 1 ? el("h2", { class: "sub-title" }, "Is the gate a knife-edge?") : null,
      sweep.length > 1
        ? el(
            "p",
            { class: "body" },
            "The same fitted layer, scored at nearby gate values, on this hand and on the " +
              "dataset signer. A tuned constant would collapse either side of the shipped value, " +
              "or start rewriting the other signer close to it.",
          )
        : null,
      sweep.length > 1
        ? el(
            "ul",
            { class: "confusions" },
            ...sweep.map((item) =>
              el(
                "li",
                {},
                el("b", {}, `${Number(item.gate).toFixed(2)}×`),
                ` ${percent(item.personal)}`,
                el(
                  "span",
                  { class: "confusions__count" },
                  `${figure(item.fixed)} fixed · ${figure(item.broken)} broken · ` +
                    `${item.other_signer_changed == null ? "—" : figure(item.other_signer_changed)} ` +
                    `other signer` +
                    (Number(item.gate) === Number(report.layer?.gate) ? " · shipped" : ""),
                ),
              ),
            ),
          )
        : null,
      fallbackRow,
      el(
        "p",
        { class: "footnote" },
        `measured ${report.measured_at ?? "unknown"} · calibration ${(calibration.files ?? []).length} file(s) · ` +
          `test ${(test.files ?? []).length} file(s) · layer ${report.layer?.version ?? "?"} · ` +
          `fit gate ${report.layer?.gate ?? "?"}`,
      ),
    ),
  );
}

// --------------------------------------------------------------- word signs

function wordsCard(report, status, extraction) {
  if (!report) {
    return card(
      "Word signs",
      "words",
      el("h2", { class: "sub-title" }, "Not trained"),
      el("p", { class: "body" }, status?.reason ?? "No word-sign report has been written yet."),
      el(
        "p",
        { class: "body" },
        "The app still works without them: it fingerspells letter by letter, which is the agreed " +
          "fallback. Word signs are an addition, never a replacement.",
      ),
    );
  }

  const split = report.split ?? {};
  const accuracy = report.accuracy ?? {};
  const perSign = report.per_sign ?? {};
  const ordered = [...(report.signs ?? [])].sort(
    (a, b) => (perSign[a]?.accuracy ?? 0) - (perSign[b]?.accuracy ?? 0),
  );

  const classList = el(
    "div",
    { class: "classgrid" },
    ...ordered.map((label) => {
      const entry = perSign[label] ?? {};
      const value = entry.accuracy ?? 0;
      return el(
        "div",
        { class: "classrow" },
        el("span", { class: "classrow__label" }, label),
        el(
          "span",
          { class: "classrow__bar" },
          el("span", {
            class: "classrow__fill",
            style: `width:${Math.max(2, value * 100).toFixed(1)}%`,
          }),
        ),
        el("span", { class: "classrow__value" }, percent(entry.accuracy)),
      );
    }),
  );

  const confusions = (report.top_confusions ?? []).slice(0, 6);
  const twoHanded = Object.entries(extraction?.per_sign ?? {})
    .filter(([, value]) => (value.mean_left_motion_share ?? 0) > 0.35)
    .map(([sign]) => sign);

  return widen(
    card(
      "Word signs",
      "words",
      el(
        "div",
        { class: "metric" },
        el("span", { class: "metric__value" }, percent(accuracy.test)),
        el("span", { class: "metric__label" }, "correct on signers the model never saw"),
      ),
    el(
      "dl",
      { class: "stats stats--four" },
      stat("Sequences", figure(report.sequences)),
      stat("Held-out signers", figure((split.held_out_participants ?? []).length)),
      stat("Test", percent(accuracy.test)),
      stat("Chance", percent(accuracy.chance)),
    ),
    el("p", { class: "caveat" }, report.caveat ?? ""),
    el("h2", { class: "sub-title" }, "Per sign, weakest first"),
    classList,
    confusions.length ? el("h2", { class: "sub-title" }, "Most frequent mistakes") : null,
    confusions.length
      ? el(
          "ul",
          { class: "confusions" },
          ...confusions.map((item) =>
            el(
              "li",
              {},
              el("b", {}, item.truth),
              " read as ",
              el("b", {}, item.predicted_as),
              el("span", { class: "confusions__count" }, `× ${item.count}`),
            ),
          ),
        )
      : null,
    twoHanded.length
      ? el(
          "p",
          { class: "body" },
          `Two-handed in the data: ${twoHanded.join(", ")}. The app watches one hand, so these ` +
            "signs are only partly visible to it and score accordingly.",
        )
      : null,
    el(
      "p",
      { class: "footnote" },
      `${split.method} · train ${figure(split.train)} / val ${figure(split.val)} / ` +
        `test ${figure(split.test)} sequences · normalizer ${report.normalizer}`,
    ),
    ),
  );
}

// ------------------------------------------------------------ extraction count

function extractionCard(extraction) {
  if (!extraction) return null;
  const rows = Object.entries(extraction.per_class ?? {});
  if (!rows.length) return null;

  const attempted = extraction.total + rows.reduce((sum, [, v]) => sum + (v.dropped ?? 0), 0);
  const kept = extraction.total;

  return card(
    "Images behind those numbers",
    "extract",
    el(
      "p",
      { class: "body" },
      `${figure(kept)} of ${figure(attempted)} images produced a usable hand ` +
        `(${percent(kept / attempted)}). The rest were dropped, not guessed: no hand found. ` +
        `${(extraction.skipped_classes ?? []).join(" and ")} were left out because they need motion.`,
    ),
    el(
      "p",
      { class: "footnote" },
      `${rows.length} classes · ${extraction.landmarker} · normalizer ${extraction.normalizer}`,
    ),
  );
}

// ------------------------------------------------------------------ render

try {
  const response = await fetch("/api/eval");
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  const data = await response.json();

  const cards = [
    lettersCard(data.letters),
    wordsCard(data.words, data.words_status, data.words_extraction),
    webcamCard(data.webcam),
    personalCard(data.personal),
    extractionCard(data.letters_extraction),
  ].filter(Boolean);

  root.replaceChildren(...cards);

  if (!data.letters) {
    const note = el(
      "p",
      { class: "warning" },
      "No trained model on this deployment yet, so the sections below show what is still missing.",
    );
    note.className = "warning warning--wide";
    root.prepend(note);
  }
} catch (error) {
  root.replaceChildren(
    el("p", { class: "warning" }, `Could not load the evaluation reports: ${error.message}`),
  );
}
