# lidvictus-rep-detect

Counts push-up reps in a clip and writes a marker list that
`import_rep_markers.jsx` drops onto the **REPS** layer in After Effects.

- Detector: `~/PycharmProjects/lidvictus-rep-detect/detect_reps.py`
- Importer + all video/AE files: `/Users/eujin/Desktop/LIDVICTUS/`

---

## Setup

Already done, but to rebuild from scratch:

```bash
cd ~/PycharmProjects/lidvictus-rep-detect
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python "mediapipe==0.10.21" opencv-python numpy
```

> **Python version matters.** MediaPipe 1.x removed the `mediapipe.solutions`
> API this script uses, and there are no MediaPipe wheels for Python 3.14 (your
> system default). The venv pins Python 3.12 + MediaPipe 0.10.21. Run the
> script with `.venv/bin/python`, not a bare `python3`.

## Run it

```bash
cd ~/PycharmProjects/lidvictus-rep-detect
.venv/bin/python detect_reps.py "/Users/eujin/Desktop/LIDVICTUS/IG014_CUT.mp4"
```

Writes `/Users/eujin/Desktop/LIDVICTUS/IG014_CUT_rep_markers.txt`:

```
1	7.000
2	7.933
3	8.767
```

Tab separated, rep number then seconds to 3 decimals, numbered from 1. Times
are snapped to the nearest frame at `--fps` (default 30, matching your comps).

Add `--debug` to print every gap between reps and render
`IG014_CUT_rep_debug.mp4` — the clip with the tracked height drawn on the body
and a scrolling graph underneath, one orange dot per detected rep. **Watch
that before importing.** Real reps look like an even wave with exactly one dot
per trough; a false positive is an obvious extra dot on a bump.

Tracking runs at roughly real-time (a 2-minute clip takes ~2 minutes), and
`--debug` roughly doubles that because it re-reads the video to render.

---

## How it decides what a rep is

1. MediaPipe Pose runs on every frame; it takes the **average height of the
   two shoulders**, falling back to the **nose** when the shoulders aren't
   confidently visible.
2. That height is already 0–1 of frame height. Short tracking dropouts are
   interpolated; dropouts longer than a second are marked dead so they can't
   invent motion.
3. A 5-frame moving average removes jitter.
4. The size of one rep is **measured from your footage**, not hardcoded, so
   camera distance can change between clips.
5. A rep bottom is a local maximum in y (screen y grows downward). It's found
   with a **hysteresis state machine**, not a peak finder: the body has to
   travel a real fraction of a rep's worth of distance from the top before the
   detector will accept that you're at the bottom, and the same again on the
   way up. A wobble smaller than that can't flip the state, so it can't
   double-count.
6. A minimum gap between reps is enforced as a second guard.

### Why calibration measures *oscillation*, not spread

This is the one thing worth understanding, because it's what broke on the
first real clip.

`IG014_CUT.mp4` opens with the athlete **standing up**, then lowering into
position. That one move drops the shoulders about **0.30** of the frame
height. An actual push-up only moves them about **0.07**.

If you calibrate by measuring how far the signal ranges overall, you measure
0.30, set the threshold at 40% of that (0.12), and then **every single rep
falls under the threshold — you detect zero reps.** That is exactly what
happened before this was fixed.

So instead of the overall spread, calibration measures **how far the body
travels within a ~2-second window** (about one rep), at every frame, and takes
the **median** across all the moving frames. Getting into position contributes
a handful of windows; the reps contribute hundreds, so the median lands on the
rep and ignores the setup. On this clip that gives 0.089 instead of 0.32, and
it finds all 140 reps.

The same logic protects the end of a clip (standing back up) and any
mid-clip repositioning.

---

## Tuning knobs

### The two you'll actually reach for

| Problem | Knob | Direction |
|---|---|---|
| **It missed reps** (fewer markers than reps) | `--travel-frac` | **Lower it** — try `0.3`, then `0.25` |
| **It double-counted** (extra markers, dots on bumps) | `--travel-frac` | **Raise it** — try `0.5`, then `0.6` |

`--travel-frac` (default `0.4`) is how much of one rep's worth of movement the
body must travel before the detector changes its mind about whether you're at
the top or the bottom.

- **Lower** = more sensitive. Catches shallow/partial reps as you tire. Too low
  and a shrug or a bounce registers as a rep.
- **Higher** = stricter. Only full-depth reps count. Too high and your last
  tired half-reps get dropped.

If raising `--travel-frac` doesn't kill a double count, the second guard is:

**`--min-gap`** (default `0.45` seconds) — the closest two reps are allowed to
be. Raise it to `0.6` if you're getting pairs of markers a few frames apart.
Don't raise it above your actual fastest cadence: on `IG014_CUT` the tightest
real gap is 0.73s, so anything above ~0.7 would start eating real reps. Run
`--debug` and read the `min` in the gaps line to find your floor.

### The rest

**`--smooth`** (default `5` frames) — jitter removal. Raise to `7`–`9` if the
graph looks fuzzy and you're getting noise-driven double counts. Too high
smears shallow reps away entirely.

**`--calib-seconds`** (default `0` = use the whole clip) — how many seconds of
*moving* footage are used to size a rep. Whole-clip is the default because a
short opening window can still catch the tail of the get-into-position move,
which inflates the measured rep size and then silently drops your shallower
reps. Set an actual value (e.g. `10`) only if a clip's rep depth changes so
much later on that you'd rather calibrate off the opening.

**`--max-rep-seconds`** (default `5`) — how long the body may sit at the bottom
*without getting any deeper* before the detector gives up and decides it was a
hold or a reposition, not a rep. It also bounds how far back the "top"
reference can look, which is what stops a slow sag over a 30-second rest from
accumulating into a phantom rep. Lower it to `3` if you get phantom reps during
rests; raise it if you do genuinely slow negatives.

The timer runs from the last time the bottom *deepened*, not from when the
descent started — that matters, because getting into position at the head of a
clip is one continuous 5-second descent, and timing from the start of it aborts
partway through and throws away your first real rep.

**`--min-range`** (default `0.03`) — the smallest believable rep size, as a
fraction of frame height. Safety catch: if a clip has no push-ups in it at all,
this stops the detector from calibrating against camera jitter and reporting
hundreds of reps. If it refuses a clip where the athlete is genuinely framed
very small, lower it.

**`--vis-threshold`** (default `0.5`) — how confident MediaPipe must be about
the shoulders before the nose is used instead. The `--debug` overlay prints
`SHOULDERS` / `NOSE` / `NO TRACK` per frame so you can see which is in play.

**`--model-complexity`** (default `1`) — `0` is ~2× faster and sloppier, `2` is
slower and more accurate. Try `2` if tracking is poor in bad light.

**`--fps`** (default `30`) — comp frame rate to snap marker times to. Your
comps are 30fps, so leave it.

**`--out`** — override the output path.

---

## Sanity check on a known clip

`IG014_CUT.mp4` (1080×1920, 29.97fps, 129s):

```
3870 frames @ 29.970 fps, pose found on 3870 (100.0%)
calibrated rep range: 0.0716 -> state-change threshold 0.0287
detected 142 reps
gaps: min 0.733  max 1.067  mean 0.848  median 0.833
```

**142 is the verified true count.** First rep 6.000s (the first one comes right
out of getting into position), last 125.600s (just before he stands up ~126s).

The count is stable at 142 for `--travel-frac` anywhere from 0.25 to 0.40,
which is the signature of locking onto genuine periodic motion rather than
noise. If you change a knob and the count swings wildly, the detector is
chasing noise and something upstream (framing, lighting, tracking) is the real
problem.

### Reading the gaps for missed reps

The `--debug` gap list is the fastest way to audit a count without watching
anything. A gap around **2x the median is one missed rep**. On this clip the
first pass showed `max 1.533` against a `median 0.833` — 1.84x, one rep gone,
at 51.9s. After fixing it the max fell to 1.067 (1.28x), which is just his
cadence slowing as he tires. A max gap under ~1.4x median means you are
probably not missing anything.

---

## Then, in After Effects

1. Open the comp. Make sure it has a layer named exactly `REPS`.
2. `File > Scripts > Run Script File…` → `/Users/eujin/Desktop/LIDVICTUS/import_rep_markers.jsx`
3. Pick the `_rep_markers.txt` file.
4. It confirms before clearing existing markers, then adds one marker per rep
   with the rep number as the comment, and reports the count.
