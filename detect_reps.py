#!/usr/bin/env python3
"""
Push-up rep detector -> After Effects marker list.

Tracks the vertical position of the shoulders through a clip with MediaPipe
Pose, and reports the timestamp of the bottom of every push-up.

Usage:
    python3 detect_reps.py <video_path> [--out PATH] [--fps 30] [--debug]

See README.md for what each tuning knob does.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections import deque

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

# MediaPipe prints a wall of TF/glog noise on import; quiet it before loading.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import mediapipe as mp  # noqa: E402

DEFAULT_OUT_DIR = "/Users/eujin/Desktop/LIDVICTUS"

# MediaPipe Pose landmark indices.
L_SHOULDER = 11
R_SHOULDER = 12
NOSE = 0


# --------------------------------------------------------------------------
# Stage 1 - pose tracking
# --------------------------------------------------------------------------

def display_rotation(video_path):
    """Degrees the container says to rotate by on playback, or 0.

    Phone clips are stored landscape with a display matrix; ffmpeg applies it
    and OpenCV does not, so a portrait clip arrives here lying on its side.
    That is fatal rather than cosmetic: the push-up then travels along x while
    this whole script watches y, and it detects a third of the real reps.
    """
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream_side_data=rotation",
             "-of", "default=nw=1:nk=1", video_path],
            capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return 0
    try:
        return int(float(out.split()[0])) % 360 if out else 0
    except (ValueError, IndexError):
        return 0


def upright(frame, rotation):
    if rotation == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if rotation == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if rotation == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    return frame


def track_vertical_signal(video_path, vis_threshold=0.5, model_complexity=1,
                          progress=True):
    """Run Pose over every frame and return the raw vertical body signal.

    Returns (y_raw, source, video_fps, frame_count, frame_size) where:
      y_raw  : float array, one entry per frame, normalised 0-1 of frame
               height. NaN where no usable landmark was found.
      source : uint8 array, per frame: 0 = no track, 1 = shoulders, 2 = nose.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit(f"error: could not open video: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    if not video_fps or not np.isfinite(video_fps) or video_fps <= 0:
        print("warning: could not read fps from video, assuming 30.0",
              file=sys.stderr)
        video_fps = 30.0
    n_declared = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    rotation = display_rotation(video_path)
    if rotation in (90, 270):
        width, height = height, width
    if rotation:
        print(f"  rotating frames {rotation} deg to match playback")

    y_raw = []
    source = []

    pose = mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=model_complexity,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    try:
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = upright(frame, rotation)
            result = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            val, src = np.nan, 0

            if result.pose_landmarks:
                lm = result.pose_landmarks.landmark
                ls, rs, nose = lm[L_SHOULDER], lm[R_SHOULDER], lm[NOSE]
                shoulder_vis = (ls.visibility + rs.visibility) / 2.0

                if shoulder_vis >= vis_threshold:
                    # MediaPipe y is already normalised to frame height.
                    val, src = (ls.y + rs.y) / 2.0, 1
                elif nose.visibility >= vis_threshold:
                    val, src = nose.y, 2
                elif shoulder_vis > 0:
                    # Nothing is confident; take shoulders anyway rather than
                    # dropping the frame, but flag it as a weak track.
                    val, src = (ls.y + rs.y) / 2.0, 1

            y_raw.append(val)
            source.append(src)

            idx += 1
            if progress and n_declared > 0 and idx % 100 == 0:
                pct = 100.0 * idx / n_declared
                print(f"\r  tracking {idx}/{n_declared} frames ({pct:.0f}%)",
                      end="", file=sys.stderr, flush=True)
    finally:
        pose.close()
        cap.release()

    if progress:
        print(f"\r  tracking {idx}/{max(idx, n_declared)} frames (100%)",
              file=sys.stderr, flush=True)

    y_raw = np.clip(np.asarray(y_raw, dtype=float), 0.0, 1.0)
    return y_raw, np.asarray(source, dtype=np.uint8), video_fps, len(y_raw), (width, height)


# --------------------------------------------------------------------------
# Stage 2 - cleanup and smoothing
# --------------------------------------------------------------------------

def fill_gaps(y_raw, video_fps, max_interp_seconds=1.0):
    """Interpolate short tracking dropouts; mark long ones as invalid.

    Returns (y_filled, valid) - y_filled has no NaNs (long gaps are held at
    the last known value); valid is False across long gaps so the rep state
    machine can ignore them entirely.
    """
    n = len(y_raw)
    valid = ~np.isnan(y_raw)
    y = y_raw.copy()

    if not valid.any():
        raise SystemExit("error: no pose detected anywhere in this clip.")

    idx = np.arange(n)
    y = np.interp(idx, idx[valid], y_raw[valid])

    # Any run of missing frames longer than max_interp_seconds is a real
    # dropout, not jitter - the interpolated values there are fiction.
    max_gap = max(1, int(round(max_interp_seconds * video_fps)))
    ok = valid.copy()
    start = None
    for i in range(n + 1):
        missing = i < n and not valid[i]
        if missing and start is None:
            start = i
        elif not missing and start is not None:
            if i - start <= max_gap:
                ok[start:i] = True  # short gap: trust the interpolation
            start = None

    return y, ok


def moving_average(y, window):
    """Centred moving average, edge-padded so length is preserved."""
    window = max(1, int(window))
    if window == 1:
        return y.copy()
    pad = window // 2
    padded = np.pad(y, (pad, window - 1 - pad), mode="edge")
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(padded, kernel, mode="valid")


# --------------------------------------------------------------------------
# Stage 3 - calibration
# --------------------------------------------------------------------------

def rolling_ptp(y, win):
    """Peak-to-peak travel of the signal in a window centred on each frame."""
    win = max(3, int(win))
    pad = win // 2
    padded = np.pad(y, (pad, win - 1 - pad), mode="edge")
    sw = sliding_window_view(padded, win)
    return sw.max(axis=1) - sw.min(axis=1)


def calibrate_range(y, valid, video_fps, calib_seconds=10.0,
                    activity_seconds=2.0, activity_frac=0.35,
                    min_range=0.03):
    """Estimate the up-down travel of ONE rep, in fractions of frame height.

    The estimator is the MEDIAN rolling peak-to-peak over moving footage, not
    the spread of the raw signal. That distinction matters a lot in practice:
    a real clip usually opens with the athlete standing up and lowering
    themselves into position, and that one-off transition is several times
    bigger than a push-up. Measuring raw spread lets that single move set the
    threshold and every rep then falls under it. Rolling peak-to-peak asks
    "how far does the body travel in a ~1-rep window", and taking the median
    across hundreds of rep windows makes the handful of transition windows
    irrelevant.

    calib_seconds limits the estimate to the first N seconds of moving
    footage; 0 (the default) uses the whole clip. Whole-clip is the better
    default: a short opening window can still be contaminated by the tail of
    the get-into-position move, which inflates the measured rep size and then
    silently drops the shallower reps.
    """
    n = len(y)
    win = max(3, int(round(activity_seconds * video_fps)))
    ptp = rolling_ptp(y, win)

    global_span = float(np.percentile(ptp[valid], 95)) if valid.any() else 0.0
    if global_span < min_range:
        raise SystemExit(
            f"error: the tracked body only moves {global_span:.4f} of the frame "
            f"height across this clip, below the --min-range floor of "
            f"{min_range:.4f}. That is camera/landmark jitter, not push-ups - "
            f"refusing to calibrate against noise. If the athlete really is "
            f"framed this small, lower --min-range.")

    # "Moving" is judged against the TYPICAL window, not global_span. The 95th
    # percentile is a rep only while non-rep movement stays under 5% of the
    # clip; a session with several walk-offs (IG059: four) puts stand-ups and
    # walking up there, the cut then excludes the shallower sets, and the
    # threshold lands above half his reps (99 counted of ~212).
    moving = valid & (ptp >= min_range)
    typical = float(np.median(ptp[moving])) if moving.any() else global_span
    active = moving & (ptp >= activity_frac * typical)
    if not active.any():
        active = valid.copy()

    active_idx = np.flatnonzero(active)
    if calib_seconds and calib_seconds > 0:
        want = max(int(round(calib_seconds * video_fps)), win)
        active_idx = active_idx[:want]

    rng = float(np.median(ptp[active_idx])) if active_idx.size else global_span

    if rng < min_range:
        rng = max(min(global_span, rng if rng > 0 else global_span), min_range)

    return rng, active_idx


# --------------------------------------------------------------------------
# Stage 4 - rep detection
# --------------------------------------------------------------------------

def detect_reps(y, valid, video_fps, travel_frac=0.4, calib_range=None,
                min_gap_seconds=0.45, max_rep_seconds=5.0):
    """Hysteresis state machine over the smoothed vertical signal.

    Screen y grows downward, so the bottom of a push-up is a local MAXIMUM.

    The signal must travel `travel_frac` of the calibrated rep range between
    the top state and the bottom state before a rep is registered, so small
    wobbles cannot flip the state and cannot double-count.

    Returns (rep_frames, skipped_close) - frame indices of each rep bottom,
    and how many candidates the minimum-gap guard rejected.
    """
    threshold = travel_frac * calib_range
    min_gap_frames = min_gap_seconds * video_fps
    drift_win = max(1, int(round(max_rep_seconds * video_fps)))

    rep_frames = []
    skipped_close = 0

    state = "up"
    # Monotonic deque of (index, value) giving the sliding-window minimum of y
    # while we are in the "up" state. The window bounds how far back the "top"
    # anchor can reach, so slow drift during a rest can never accumulate into
    # a phantom rep.
    top_window = deque()
    bottom_val = -np.inf
    bottom_idx = -1
    state_start = 0
    deepened_at = 0

    for i in range(len(y)):
        if not valid[i]:
            # Long tracking dropout: abandon any rep in progress and re-anchor
            # once the track comes back.
            state = "up"
            top_window.clear()
            state_start = i
            continue

        v = y[i]

        if state == "up":
            while top_window and top_window[-1][1] >= v:
                top_window.pop()
            top_window.append((i, v))
            lo = max(state_start, i - drift_win)
            while top_window and top_window[0][0] < lo:
                top_window.popleft()

            top_val = top_window[0][1]
            if v - top_val >= threshold:
                state = "down"
                bottom_val, bottom_idx = v, i
                state_start = i
                deepened_at = i
                top_window.clear()

        else:  # state == "down"
            if v > bottom_val:
                bottom_val, bottom_idx = v, i
                deepened_at = i

            if bottom_val - v >= threshold:
                # Confirmed ascent - the rep is real. Timestamp it at the
                # deepest frame, not at the frame that confirmed it.
                if rep_frames and (bottom_idx - rep_frames[-1]) < min_gap_frames:
                    skipped_close += 1
                else:
                    rep_frames.append(bottom_idx)
                state = "up"
                state_start = i
                top_window.clear()
                top_window.append((i, v))
            elif (i - deepened_at) > drift_win:
                # Stuck at the bottom without getting any deeper and without
                # rising - that is a hold or a position change, not a rep.
                #
                # The timer runs from the last time the bottom DEEPENED, not
                # from when we entered "down". Getting into position at the
                # head of a clip is one long continuous descent lasting
                # several seconds; timing from state entry aborts partway
                # through it and throws away the first real rep bottom that
                # follows. Timing from the last deepening lets a slow descent
                # run to its true bottom, while a genuine stall still aborts.
                state = "up"
                state_start = i
                top_window.clear()
                top_window.append((i, v))

    return rep_frames, skipped_close


# --------------------------------------------------------------------------
# Stage 5 - output
# --------------------------------------------------------------------------

def snap_times(rep_frames, video_fps, out_fps):
    """Frame index -> real seconds -> snapped to the nearest output frame."""
    return [round(round((f / video_fps) * out_fps) / out_fps, 6)
            for f in rep_frames]


def write_markers(path, times):
    with open(path, "w") as fh:
        for n, t in enumerate(times, start=1):
            fh.write(f"{n}\t{t:.3f}\n")


def write_debug_video(video_path, out_path, y, valid, rep_frames, video_fps,
                      source, max_dim=720, window_seconds=8.0):
    """Annotated mp4 for eyeballing false positives before importing.

    The graph scrolls with the playhead rather than showing the whole clip at
    once - across a 140-rep set a full-timeline plot collapses into a solid
    wall of marker lines and you cannot judge anything from it. A moving
    window keeps individual reps legible, and a thin strip above it shows
    where you are in the clip overall.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("warning: could not reopen video for debug render", file=sys.stderr)
        return None

    rotation = display_rotation(video_path)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if rotation in (90, 270):
        src_w, src_h = src_h, src_w
    scale = min(1.0, max_dim / max(src_w, src_h))
    w, h = int(src_w * scale), int(src_h * scale)
    w -= w % 2
    h -= h % 2

    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                             video_fps, (w, h))
    if not writer.isOpened():
        cap.release()
        print("warning: could not open debug video writer", file=sys.stderr)
        return None

    n = len(y)
    strip_h = 14
    graph_h = max(90, int(h * 0.26))
    panel_h = graph_h + strip_h
    panel_top = h - panel_h
    graph_top = panel_top + strip_h

    # Scale the graph to the band the reps actually live in, padded, rather
    # than to the whole-clip min/max. Standing up at the head of a clip is far
    # outside the rep band and would otherwise squash every rep into a sliver.
    # Values outside the band are clamped into the panel.
    vy = y[valid] if valid.any() else y
    p10, p90 = float(np.percentile(vy, 10)), float(np.percentile(vy, 90))
    pad = max((p90 - p10) * 0.4, 1e-3)
    lo, hi = p10 - pad, p90 + pad
    span = max(hi - lo, 1e-6)
    half = max(1, int(round(window_seconds * video_fps / 2)))

    rep_arr = np.asarray(rep_frames, dtype=int)
    rep_set = set(rep_frames)

    GREEN = (90, 220, 90)
    ORANGE = (60, 160, 255)
    GREY = (120, 120, 120)

    def gy(v):
        # Screen-space orientation preserved: deeper (bigger y) draws lower.
        frac = min(max((v - lo) / span, 0.0), 1.0)
        return int(graph_top + 8 + frac * (graph_h - 16))

    # Static full-clip strip: rep density at a glance.
    strip = np.full((strip_h, w, 3), 40, dtype=np.uint8)
    for f in rep_frames:
        x = int(round(f / max(n - 1, 1) * (w - 1)))
        cv2.line(strip, (x, 2), (x, strip_h - 3), ORANGE, 1)

    idx = 0
    while idx < n:
        ok, frame = cap.read()
        if not ok:
            break
        frame = upright(frame, rotation)
        if scale < 1.0:
            frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)

        # Tracked landmark height on the body.
        if valid[idx]:
            colour = GREEN if source[idx] == 1 else ORANGE
            py = int(np.clip(y[idx], 0, 1) * (h - 1))
            cv2.line(frame, (0, py), (w, py), colour, 1)
            cv2.circle(frame, (w // 2, py), 6, colour, -1)

        # ---- scrolling graph panel ----
        panel = np.full((panel_h, w, 3), 26, dtype=np.uint8)
        panel[0:strip_h] = strip
        px = int(round(idx / max(n - 1, 1) * (w - 1)))
        cv2.line(panel, (px, 0), (px, strip_h), (255, 255, 255), 1)

        a0, b0 = idx - half, idx + half
        def wx(i):
            return int(round((i - a0) / max(b0 - a0, 1) * (w - 1)))

        lo_i, hi_i = max(0, a0), min(n - 1, b0)
        pts = [[wx(i), gy(y[i]) - panel_top] for i in range(lo_i, hi_i + 1)]
        if len(pts) > 1:
            cv2.polylines(panel, [np.array(pts, np.int32)], False,
                          GREEN, 1, cv2.LINE_AA)

        for i in range(lo_i, hi_i + 1):
            if not valid[i]:
                cv2.line(panel, (wx(i), strip_h), (wx(i), panel_h), (60, 60, 110), 1)

        if rep_arr.size:
            sel = rep_arr[(rep_arr >= lo_i) & (rep_arr <= hi_i)]
            for f in sel:
                k = int(np.searchsorted(rep_arr, f)) + 1
                x = wx(f)
                cv2.line(panel, (x, strip_h), (x, panel_h), (40, 90, 150), 1)
                cv2.circle(panel, (x, gy(y[f]) - panel_top), 4, ORANGE, -1)
                cv2.putText(panel, str(k), (max(0, x - 6), strip_h + 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, ORANGE, 1, cv2.LINE_AA)

        # Playhead down the centre of the scrolling window.
        cv2.line(panel, (w // 2, strip_h), (w // 2, panel_h), (255, 255, 255), 1)
        cv2.putText(panel, f"-{window_seconds/2:.0f}s", (4, panel_h - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, GREY, 1, cv2.LINE_AA)
        cv2.putText(panel, f"+{window_seconds/2:.0f}s", (w - 34, panel_h - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, GREY, 1, cv2.LINE_AA)

        frame[panel_top:h, 0:w] = panel

        done = int(np.searchsorted(rep_arr, idx, side="right")) if rep_arr.size else 0
        label = "SHOULDERS" if source[idx] == 1 else (
            "NOSE" if source[idx] == 2 else "NO TRACK")
        cv2.putText(frame, f"reps: {done}   t={idx / video_fps:6.2f}s   {label}",
                    (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, f"reps: {done}   t={idx / video_fps:6.2f}s   {label}",
                    (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)
        if idx in rep_set:
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), ORANGE, 6)

        writer.write(frame)
        idx += 1

    writer.release()
    cap.release()
    return out_path


# --------------------------------------------------------------------------

def resolve_video(name):
    """Accept a bare clip name and find it in the LIDVICTUS folder.

    The cut clips always live in DEFAULT_OUT_DIR as IG0NN_CUT.mp4, so
    `reps IG024` should be enough - no path, no suffix, any case.
    """
    p = os.path.abspath(os.path.expanduser(name))
    if os.path.isfile(p):
        return p

    stem = os.path.splitext(os.path.basename(name))[0]
    wanted = []
    for cand in (stem, f"{stem}_CUT"):
        for ext in (".mp4", ".mov"):
            wanted.append((cand + ext).lower())

    try:
        have = os.listdir(DEFAULT_OUT_DIR)
    except OSError:
        have = []
    by_lower = {f.lower(): f for f in have}
    for w in wanted:
        if w in by_lower:
            return os.path.join(DEFAULT_OUT_DIR, by_lower[w])

    # last resort: any clip in the folder whose name starts with the stem
    hits = sorted(f for f in have
                  if f.lower().startswith(stem.lower())
                  and f.lower().endswith((".mp4", ".mov")))
    if len(hits) == 1:
        return os.path.join(DEFAULT_OUT_DIR, hits[0])
    if len(hits) > 1:
        raise SystemExit("error: %r matches several clips: %s"
                         % (name, ", ".join(hits)))

    raise SystemExit(f"error: no clip named {name!r} here or in {DEFAULT_OUT_DIR}")


def resolve_video(arg):
    """Accept a bare clip name and find it in the LIDVICTUS folder.

    "IG024", "IG024_CUT", "IG024_CUT.MP4" and a full path all resolve to
    /Users/eujin/Desktop/LIDVICTUS/IG024_CUT.mp4 (match is case-insensitive,
    since the Finder name and what gets typed rarely agree on case).
    """
    direct = os.path.abspath(os.path.expanduser(arg))
    if os.path.isfile(direct):
        return direct
    if os.sep in arg:
        return None

    stem, ext = os.path.splitext(arg)
    wanted = [arg]
    if not ext:
        wanted += [arg + e for e in (".mp4", ".mov")]
    if not stem.upper().endswith("_CUT"):
        wanted += [stem + "_CUT" + e for e in ((ext,) if ext else (".mp4", ".mov"))]

    try:
        entries = os.listdir(DEFAULT_OUT_DIR)
    except OSError:
        return None
    lower = {e.lower(): e for e in entries}
    for name in wanted:
        hit = lower.get(name.lower())
        if hit:
            return os.path.join(DEFAULT_OUT_DIR, hit)
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Detect push-up reps and emit an After Effects marker list.")
    ap.add_argument("video", help="clip name or path; a bare name like "
                    "'IG024' is looked up in " + DEFAULT_OUT_DIR)
    ap.add_argument("--out", default=None,
                    help=f"output .txt path (default: {DEFAULT_OUT_DIR}/"
                         "<name>_rep_markers.txt)")
    ap.add_argument("--fps", type=float, default=30.0,
                    help="comp fps to snap marker times to (default 30)")
    ap.add_argument("--debug", action="store_true",
                    help="print rep gaps and render an annotated mp4")

    ap.add_argument("--travel-frac", type=float, default=0.4,
                    help="fraction of the calibrated rep range the body must "
                         "travel to change state (default 0.4). Raise to stop "
                         "double counts, lower to catch shallow reps.")
    ap.add_argument("--min-gap", type=float, default=0.45,
                    help="minimum seconds between reps (default 0.45)")
    ap.add_argument("--smooth", type=int, default=5,
                    help="moving-average window in frames (default 5)")
    ap.add_argument("--calib-seconds", type=float, default=0.0,
                    help="seconds of moving footage used to auto-calibrate "
                         "the rep range. Default 0 = use the whole clip, "
                         "which measures the rep size most accurately. Set a "
                         "value (e.g. 10) only to calibrate off the opening "
                         "of a clip whose rep depth changes a lot later on.")
    ap.add_argument("--max-rep-seconds", type=float, default=5.0,
                    help="longest plausible single rep (default 5). Also "
                         "bounds how far back the 'top' anchor can reach, "
                         "which is what keeps slow drift during a rest from "
                         "registering as a rep.")
    ap.add_argument("--min-range", type=float, default=0.03,
                    help="smallest believable rep travel, as a fraction of "
                         "frame height (default 0.03). Guards against a clip "
                         "with no reps in it calibrating against jitter and "
                         "inventing hundreds of them.")
    ap.add_argument("--vis-threshold", type=float, default=0.5,
                    help="landmark visibility below which shoulders are "
                         "distrusted and the nose is used (default 0.5)")
    ap.add_argument("--model-complexity", type=int, default=1, choices=[0, 1, 2],
                    help="MediaPipe Pose model: 0 fast, 1 default, 2 accurate")

    args = ap.parse_args(argv)

    video = resolve_video(args.video)

    base = os.path.splitext(os.path.basename(video))[0]
    out_path = args.out or os.path.join(DEFAULT_OUT_DIR, f"{base}_rep_markers.txt")
    out_path = os.path.abspath(os.path.expanduser(out_path))
    out_dir = os.path.dirname(out_path)
    if out_dir and not os.path.isdir(out_dir):
        raise SystemExit(f"error: output directory does not exist: {out_dir}")

    print(f"reading {video}")
    y_raw, source, video_fps, n_frames, size = track_vertical_signal(
        video, vis_threshold=args.vis_threshold,
        model_complexity=args.model_complexity)

    if n_frames == 0:
        raise SystemExit("error: video contained no readable frames.")

    tracked = int((source > 0).sum())
    print(f"  {n_frames} frames @ {video_fps:.3f} fps, "
          f"{size[0]}x{size[1]}, pose found on {tracked} "
          f"({100.0 * tracked / n_frames:.1f}%)")

    y_filled, valid = fill_gaps(y_raw, video_fps)
    y = moving_average(y_filled, args.smooth)

    calib_range, active_idx = calibrate_range(
        y, valid, video_fps, calib_seconds=args.calib_seconds,
        min_range=args.min_range)
    print(f"  calibrated rep range: {calib_range:.4f} of frame height "
          f"-> state-change threshold {args.travel_frac * calib_range:.4f}")

    rep_frames, skipped = detect_reps(
        y, valid, video_fps,
        travel_frac=args.travel_frac,
        calib_range=calib_range,
        min_gap_seconds=args.min_gap,
        max_rep_seconds=args.max_rep_seconds)

    times = snap_times(rep_frames, video_fps, args.fps)
    write_markers(out_path, times)

    print(f"detected {len(times)} reps -> {out_path}")

    if args.debug:
        print(f"\n--- debug ---")
        print(f"total reps: {len(times)}")
        if skipped:
            print(f"candidates rejected by the {args.min_gap}s "
                  f"minimum-gap guard: {skipped}")
        if len(times) >= 2:
            gaps = np.diff(times)
            print(f"gaps between reps (s): "
                  f"min {gaps.min():.3f}  max {gaps.max():.3f}  "
                  f"mean {gaps.mean():.3f}  median {np.median(gaps):.3f}")
            for i, (t, g) in enumerate(zip(times[1:], gaps), start=2):
                flag = ""
                if g < args.min_gap * 1.3:
                    flag = "   <- suspiciously tight, check for a double count"
                elif g > 4 * np.median(gaps):
                    flag = "   <- long gap, probably a rest between sets"
                print(f"  rep {i:3d} @ {t:8.3f}s   gap {g:6.3f}s{flag}")
        elif times:
            print(f"  rep   1 @ {times[0]:8.3f}s")

        dbg_path = os.path.join(out_dir, f"{base}_rep_debug.mp4")
        print(f"\nrendering annotated video -> {dbg_path}")
        written = write_debug_video(video, dbg_path, y, valid, rep_frames,
                                    video_fps, source)
        if written:
            print(f"wrote {written}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
