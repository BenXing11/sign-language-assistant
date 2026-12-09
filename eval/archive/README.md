# Retired measurements

These two reports are kept for the record, not as evidence about the app.

The first webcam sessions were recorded with **incorrect handshapes**. The
classifier was reading the hand that was actually shown, so the errors measured
the signing, not the model. A personal correction layer was then fitted to those
wrong shapes, which taught it the wrong shapes as well.

Withdrawn figures, from that take:

- 72 holds, all 24 static letters: **66.7% (48/72)** hold-averaged.
- A layer fitted on a second mis-signed take: **79.2% (57/72)**, 9 fixed,
  0 broken.
- Replaying the live typing gate: **43/72 → 51/72** typed correctly, with wrong
  letters falling 17 → 8 and "nothing typed" rising 12 → 13.

The recordings are in `data/archive/old-handshapes/` (gitignored). The code and
tests that produced these reports still exist; only the numbers are withdrawn.
A clean baseline recorded with correct one-handed ASL has since replaced them:
the shipped model scores 63.9% across 144 correct-sign holds, and calibration
moves 69.4% to 73.6% on a blind take. `/eval` reads the current reports from
`eval/`, not from this folder.
