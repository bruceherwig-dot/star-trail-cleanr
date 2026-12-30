"""make_share_clip.py — builds the post-run "share" outputs from a finished clean.

After Star Trail CleanR finishes a run, the user can ask for one or more keepsake
images/clips made from their frames. This one file produces ALL THREE of them.
It has no GUI: the app launches it as a separate process (one per requested
output) after a run, and it can also be run by hand from the command line.

THE THREE OUTPUTS
-----------------
1. STAR TRAIL  (make_star_trail, `--star-trail`)
   A full-resolution "quick and dirty" star trail: lighten-stack the CLEANED
   frames (trails already removed) into one JPG. Just the brightest pixel per
   location -- fast, not a comet-mode/gap-filled StarStaX stack. -> cleaned_star_trail.jpg

2. BEFORE/AFTER VIDEO  (make_share_clip, default mode)
   A short looping MP4 that wipes between the BEFORE (originals, trails visible)
   and the CLEANED (trails removed) so viewers see exactly what was removed.
   Details under that function.

3. RED TRAIL MAP  (make_red_trail_map, `--red-map`)  [dev-only in the app]
   The before-stack with every DETECTED trail painted solid red -- a visual of
   what the detector found. -> red_trail_map.jpg

THE SHARED IDEA (why all three look the way they do)
----------------------------------------------------
- "Lighten / maximum stack": for each pixel, keep the brightest value seen across
  the sequence. Stars sweep into arcs (a star trail); a removed trail leaves no
  bright streak. This one operation underlies all three outputs.
- "Before" = stack of the ORIGINAL frames (trails IN). "After"/"cleaned" = stack
  of the CLEANED frames (trails OUT). The words are used that precise way
  throughout this file.
- The first 3 and last 3 frames are always skipped (usually test shots) -- see
  _list_frames.
- NO SILENT DROPS: if a frame can't be read it is counted and reported LOUDLY at
  the end, because a short stack means short trails and a misleading result.

HOW TO RUN BY HAND
------------------
    python3 make_share_clip.py --star-trail --cleaned "<cleaned folder>" [--out <file.jpg>]
    python3 make_share_clip.py --original "<frames folder>" [--cleaned <dir>] [--out <file.mp4>]
    python3 make_share_clip.py --red-map --original "<frames folder>" [--out <file.jpg>]

cleaned_dir defaults to <original_dir>/cleaned. Each output's default filename is
noted in its function.

FILE LAYOUT (top to bottom)
---------------------------
  - Shared helpers: canvas sizing, frame listing, the two stack functions.
  - Video-only helpers: fonts, text box, slider grip, wipe timing, the encoder.
  - The three outputs: make_share_clip / make_red_trail_map / make_star_trail.
  - Command-line entry point.

The previous crossfade-boomerang version of the video is archived at
archive/make_share_clip_crossfade_2026_06_13.py.
"""
import os
import threading
import sys
import time
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Source runs need this folder on the import path to find modules/. NEVER in the
# frozen app (see timelapse_maker.py: putting the bundle folder first makes
# `import cv2` resolve through the collected cv2/ directory and trips OpenCV's
# recursion guard on macOS bundles).
if not getattr(sys, "frozen", False):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modules.io_safe import robust_imread, robust_imwrite  # noqa: E402
# robust_imWRITE, not cv2.imwrite: cv2 cannot write to a path containing
# non-ASCII characters on Windows. A user with Scandinavian letters in his
# folder name could not export a star trail at all (2026-08-23).
from modules.frame_list import (natural_key, IMAGE_EXTS, dedupe_frames,  # noqa: E402
                                is_image_name, apply_trim, MIN_FRAMES_SHOWN)

TAGLINE = "Remove the Trails. Keep the Stars."
URL = "www.StarTrailCleanR.com"
SKIP_FIRST = 3        # drop the first N frames (test shots) from the sequence
SKIP_LAST = 3         # drop the last N frames (test shots) from the sequence
FPS = 30
BOX_FRAC = 0.13       # bottom BLACK text box height, as a fraction of canvas height

# Wipe timing (seconds). Total = 10.0s loop.
MOVE_RIGHT_S = 1.5    # center -> right edge (reveals the full BEFORE)
HOLD_BEFORE_S = 2.0   # hold on the full before
MOVE_LEFT_S = 3.0     # right edge -> left edge (reveals the full CLEANED)
HOLD_AFTER_S = 2.0    # hold on the full cleaned
MOVE_CENTER_S = 1.5   # left edge -> center (loops back to the start)

_FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "fonts")


# Facebook compresses 4K more aggressively than 1080p; the 1x canvas (1350x1080
# or 1080x1350) is the sweet spot for their re-encode pipeline.
SCALE = 1


# ════════════════════════════════════════════════════════════════════════════
# SHARED HELPERS — canvas sizing, frame listing, and the two stack functions.
# (_canvas_size / _fill_canvas are video-only sizing; _list_frames and the two
#  _stack functions are the workhorses behind every output.)
# ════════════════════════════════════════════════════════════════════════════

def _canvas_size(w, h):
    """4:5 ratio in the orientation matching the source photo, rendered at SCALE x.
    Dimensions stay even (required by the H.264 yuv420p encode)."""
    bw, bh = (1350, 1080) if w >= h else (1080, 1350)
    return (bw * SCALE, bh * SCALE)   # (canvas_w, canvas_h)


def _fill_canvas(img, cw, ch):
    """Scale + center-crop so the image fully covers the canvas (no bars)."""
    h, w = img.shape[:2]
    scale = max(cw / w, ch / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    x0, y0 = (nw - cw) // 2, (nh - ch) // 2
    return r[y0:y0 + ch, x0:x0 + cw]


_NEWER_BY_S = 2.0   # a twin must be at least this many seconds newer to override the TIFF-wins rule


def _drop_older_twins(folder, names):
    """When one shot exists as two non-RAW files (a TIFF and a JPEG), keep only the NEWER one.

    A cleaned folder can hold last month's TIFFs next to today's JPEGs of the same shots. The
    TIFF-wins rule below would stack the old, uncleaned-by-today's-rules TIFFs and the Star Trail
    window would show trails the latest clean already removed (Joshua Tree 80 sec, 2026-11-04).
    The newest copy is the one the latest clean wrote. Copies written within a couple of seconds
    of each other (one run writing both formats) are left for the normal rule. Nothing is deleted
    or modified; the older file is only left out of the stack."""
    from modules.frame_list import RAW_EXTS
    by_stem = {}
    for n in names:
        stem, ext = os.path.splitext(n)
        if ext.lower() not in RAW_EXTS:
            by_stem.setdefault(stem, []).append(n)
    drop = set()
    for stem, group in by_stem.items():
        if len(group) < 2:
            continue
        try:
            mt = {n: os.path.getmtime(os.path.join(folder, n)) for n in group}
        except OSError:
            continue
        newest = max(mt.values())
        keepers = [n for n in group if newest - mt[n] < _NEWER_BY_S]
        drop.update(n for n in group if n not in keepers)
    return [n for n in names if n not in drop]


def _list_frames(folder, keep=None):
    """Sorted image frames in `folder`, ONE PER SHOT, dropping the first/last few
    test shots (SKIP_FIRST / SKIP_LAST), in true capture order via natural_key.

    `keep`: an optional test, given each file's full path, for which files count
    at all. IT IS APPLIED BEFORE anything else, and the order matters. The
    end-of-run stacker uses it to consider only the frames THIS run wrote, and if
    that test ran after the one-per-shot pick instead of before it, a run writing
    JPEGs into a folder holding last week's TIFFs would produce no star trail:
    the TIFF copy of every shot wins the pick, is then rejected as stale, and the
    fresh JPEGs were never in the running (proven, 2026-08-30). Filtering first
    means the pick happens among the files that actually qualify. The 3-and-3
    test-shot skip lands on those too, which is what it should count.

    ONE PER SHOT is the important part. A folder can easily hold the same shot
    twice under different extensions:

      * an ORIGINALS folder shot as RAW+JPG has a twin for every frame;
      * a CLEANED folder cleaned once as JPG and again as TIFF keeps both, since
        the two runs write different filenames (2026-08-30).

    Stacking both copies of a shot is wrong in three separate ways. The shot
    counts double, so the 3-and-3 test-shot skip cuts real photos instead of test
    shots. Comet mode fades each shot twice. And worst of all, the twins can be
    different DEPTHS -- an 8-bit JPEG beside a 16-bit TIFF -- which used to
    corrupt the stack silently before _match_depth was added below.

    dedupe_frames is the same shot-picking rule the engine already applies to
    input folders, so the trail is built from the same shots the run cleaned.
    prefer_raw=False because this is for STACKING, not cleaning: a TIFF or JPEG
    holds the same picture as its RAW twin and reads far faster, so RAW is used
    only when it is the sole copy of a shot. Between a TIFF and a JPEG the TIFF
    wins -- same picture, more of it kept."""
    fs = dedupe_frames(
        _drop_older_twins(folder,
                          [f for f in os.listdir(folder)
                           if is_image_name(f) and os.path.isfile(os.path.join(folder, f))
                           and (keep is None or keep(os.path.join(folder, f)))]),
        prefer_raw=False,
    )
    end = len(fs) - SKIP_LAST                       # drop the trailing test shots
    return fs[SKIP_FIRST:end] if end > SKIP_FIRST else fs[SKIP_FIRST:]


def _apply_trim(names, trim_start=0, trim_end=0):
    """Frame Range trim for an already-listed (3-and-3 skipped) shot list. The
    shared rule lives in modules.frame_list.apply_trim; the automatic skip counts
    as `hidden` there, because the person is never told about it."""
    return apply_trim(names, trim_start, trim_end, hidden=SKIP_FIRST + SKIP_LAST)


def _list_frames_matched(original_dir, cleaned_dir):
    """Frames in `original_dir` matched, shot for shot, to the cleaned build.

    A star trail built from originals should compare against the cleaned one:
    same shots, same order, same first/last test-shot skip. Listing the original
    folder directly can't promise that -- it may hold RAW+JPG twins of every
    shot (both would stack, and comet mode would fade each shot twice) and
    stray frames the run skipped. So the shot list comes from the CLEANED
    folder (with the 3+3 skip already applied) and each shot is matched back to
    an original file by name stem. When a shot has both a RAW and a non-RAW
    twin, the non-RAW copy is used: same image, far faster to read for a stack.

    Unmatched shots are reported loudly (no silent drops). Returns [] when
    NOTHING matches, so callers can refuse rather than quietly stack the wrong
    frames.
    """
    from modules.frame_list import RAW_EXTS
    by_stem = {}
    exts = tuple(IMAGE_EXTS)
    for f in os.listdir(original_dir):
        stem, ext = os.path.splitext(f)
        if (ext.lower() not in exts or not is_image_name(f)
                or not os.path.isfile(os.path.join(original_dir, f))):
            continue
        by_stem.setdefault(stem, []).append(f)
    names, unmatched = [], []
    for cleaned_name in _list_frames(cleaned_dir):
        stem = os.path.splitext(cleaned_name)[0]
        cands = by_stem.get(stem, [])
        if not cands:
            unmatched.append(cleaned_name)
            continue
        nonraw = [c for c in cands
                  if os.path.splitext(c)[1].lower() not in RAW_EXTS]
        names.append(sorted(nonraw or cands)[0])
    print(f"  original frames matched to the cleaned shots: {len(names)} "
          f"(same shots, same {SKIP_FIRST}+{SKIP_LAST} test-shot skip)", flush=True)
    if unmatched:
        print("  " + "!" * 60, flush=True)
        print(f"  WARNING: {len(unmatched)} cleaned shot(s) have no original "
              f"file in {original_dir} -- the original stack will be missing "
              f"them.", flush=True)
        print(f"    unmatched: {', '.join(unmatched[:20])}"
              + (f" ... (+{len(unmatched) - 20} more)" if len(unmatched) > 20 else ""),
              flush=True)
        print("  " + "!" * 60, flush=True)
    return names


def _stack(dirpath, names, cw, ch, label):
    """Lighten/maximum stack of `names` in `dirpath`, each filled to the canvas.
    Resizing to the small canvas BEFORE stacking keeps 900+ frames fast/light.

    No silent drops: any frame that is missing or unreadable is collected and
    reported LOUDLY at the end (an incomplete stack means shorter star trails,
    which silently breaks a before/after comparison)."""
    acc = None
    used = 0
    missing, unreadable = [], []
    for i, n in enumerate(names):
        p = os.path.join(dirpath, n)
        if not os.path.exists(p):
            missing.append(n)
            continue
        im = robust_imread(p, cv2.IMREAD_COLOR)
        if im is None:
            unreadable.append(n)
            continue
        c = _fill_canvas(im, cw, ch)
        acc = c if acc is None else np.maximum(acc, c)
        used += 1
        if i % 50 == 0:
            print(f"  {label}: {i + 1}/{len(names)}", flush=True)
    print(f"  {label}: stacked {used} of {len(names)} frames", flush=True)
    dropped = missing + unreadable
    _LEFT_OUT.update(dropped)
    if dropped:
        print("  " + "!" * 60, flush=True)
        print(f"  WARNING [{label}]: {len(dropped)} frame(s) NOT stacked "
              f"({len(missing)} missing, {len(unreadable)} unreadable) -- the "
              f"stack is INCOMPLETE.", flush=True)
        print(f"    skipped: {', '.join(dropped[:20])}"
              + (f" ... (+{len(dropped) - 20} more)" if len(dropped) > 20 else ""),
              flush=True)
        print("  " + "!" * 60, flush=True)
    return acc


# ── The star trail's file format follows the CLEANED FRAMES ──────────────────
# Asked for by Jon Bertsch, 2026-08-27: "maybe save the star trail output as a
# TIFF rather than a jpg to avoid data loss."
#
# The rule Bruce settled on is simple and needs no new setting: whatever you
# chose for your cleaned frames is what the star trail is saved as. A JPEG clean
# gets a JPEG trail; a 16-bit TIFF clean gets a 16-bit TIFF trail.
#
# WRITING A TIFF IS ONLY HALF OF IT, and the other half is the point. The frames
# have to be READ at their real depth too -- forcing them to 8-bit first and then
# saving a 16-bit file would be a bigger file holding exactly the same
# information, which is worse than the JPEG because it looks like the feature
# while delivering none of it.
#
# Measured 2026-08-27 on a 44MP frame: keeping the full depth is FASTER than
# converting it down (44ms a frame against 69ms), because the conversion costs
# more than stacking the bigger numbers. The only real cost is memory -- the
# running stack goes from 133 MB to 266 MB -- and it falls only on people who
# chose 16-bit, since reading a JPEG at "full depth" still gives 8 bits.
STAR_TRAIL_EXTS = (".jpg", ".tif")


def star_trail_ext(output_format):
    """The file extension a star trail should use for a given cleaned-frame
    format. Anything unrecognised falls back to .jpg, which is what every
    version before 2.93 always wrote."""
    return ".tif" if str(output_format or "").lower().startswith("tif") else ".jpg"


def write_star_trail(out_path, stack):
    """Save a finished star trail, choosing the writer from the file extension
    and the data's own depth.

    16-bit RGB has no first-class PIL mode, so it goes through tifffile, exactly
    as the cleaned-frame writer does in astro_clean_v5. 8-bit of either kind goes
    through the normal writer. Returns True on success."""
    ext = os.path.splitext(out_path)[1].lower()
    if ext in (".tif", ".tiff") and stack.dtype == np.uint16:
        import tifffile
        tifffile.imwrite(out_path, cv2.cvtColor(stack, cv2.COLOR_BGR2RGB),
                         photometric="rgb")
        return os.path.isfile(out_path)
    if ext in (".tif", ".tiff"):
        return robust_imwrite(out_path, stack)
    if stack.dtype != np.uint8:
        # A JPEG cannot hold more than 8 bits, and asking it to simply fails --
        # no file, no star trail, no explanation. Better a real 8-bit trail than
        # none, so bring the depth down the same way the cleaned-frame writer
        # does (divide by 256) and say so. Callers should not reach here:
        # cleaned_star_ext gives a .tif whenever a 16-bit stack is possible.
        print("  NOTE: the stacked star trail is deeper than 8-bit but is being "
              "saved as a JPEG, which cannot hold that. Saving it as 8-bit.",
              flush=True)
        stack = (stack // 256).astype(np.uint8)
    return robust_imwrite(out_path, stack, [cv2.IMWRITE_JPEG_QUALITY, 95])


def drop_stale_twin(out_path):
    """Delete the same star trail saved in the OTHER format, if one is there.

    The two automatic trails are meant to be THIS run's result, and before this
    change a re-clean simply overwrote them. Once the extension follows the
    format, a JPEG trail and a TIFF trail have different names, so nothing gets
    replaced and the older one would sit there for good -- looking current while
    coming from a different clean. Bruce's call, 2026-08-27: delete the twin, so
    there is still exactly one.

    Only ever removes a file with the same name and a DIFFERENT star-trail
    extension; it cannot touch anything else."""
    stem, ext = os.path.splitext(out_path)
    for other in STAR_TRAIL_EXTS:
        if other == ext.lower():
            continue
        twin = stem + other
        if os.path.isfile(twin):
            try:
                os.remove(twin)
                print(f"  replaced the previous {other} star trail", flush=True)
            except OSError:
                pass


def _to_bgr(im):
    """Drop a transparency channel if the frame has one, leaving plain BGR.

    Reading at full depth (IMREAD_UNCHANGED, needed to keep 16-bit frames 16-bit)
    also keeps an alpha channel that the old 8-bit read used to discard. A
    Photoshop-exported TIFF or a PNG can carry one, and a 4-channel frame among
    3-channel ones would be resized to match by shape and stack as nonsense.
    Nothing downstream has any use for transparency in a star trail."""
    if im is not None and im.ndim == 3 and im.shape[2] == 4:
        return im[:, :, :3]
    return im


def _match_depth(im, acc):
    """Bring one incoming frame and the running accumulator to a COMMON depth,
    returning (im, acc). Either one may come back rebuilt; neither loses data.

    WHY THIS EXISTS. Lighten-max compares raw numbers, and 8-bit and 16-bit
    frames do not share a scale: mid-grey is 128 in one and 32768 in the other.
    Mixing them does not raise an error, it produces a wrong picture in silence.
    Both ways round are bad. Feed a 16-bit frame into an 8-bit accumulator and
    numpy truncates it -- 40000 lands as 64, so a bright star reads as near
    black. Feed an 8-bit frame into a 16-bit accumulator and it can never win a
    single pixel, because 255 is below anything the 16-bit frames hold, so that
    photo contributes nothing to the trail at all.

    This normally cannot happen -- a run writes one format, and _list_frames now
    keeps one file per shot. It became reachable on 2026-08-30, when the star
    trail started following the cleaned frames' format: a folder cleaned as JPEG
    and then re-cleaned as TIFF holds both, and a run still in progress holds a
    part-finished mix of the two even after deduplication.

    THE SHALLOW SIDE IS ALWAYS THE ONE THAT MOVES. Whichever is deeper sets the
    depth and the other is scaled up to meet it, so no brightness is ever thrown
    away. 257 is the correct multiplier rather than 256: it maps 255 exactly onto
    65535, so white stays white instead of landing 255 short of it. This is the
    same convention the cleaning engine itself uses (_to_dtype in astro_clean_v5:
    *257 going up, >>8 coming down), and the two must not drift apart -- a frame
    cleaned by the engine and a frame promoted here have to land on one scale."""
    if im.dtype == acc.dtype:
        return im, acc
    if acc.dtype == np.uint8 and im.dtype == np.uint16:
        return im, (acc.astype(np.uint16) * 257)
    if acc.dtype == np.uint16 and im.dtype == np.uint8:
        return (im.astype(np.uint16) * 257), acc
    # Anything else (a float or signed frame) -- match the accumulator rather
    # than guess at a scale, so the stack still completes.
    return im.astype(acc.dtype), acc


def _stack_fullres(dirpath, names, label):
    """Lighten/maximum stack of `names` at FULL native resolution (no canvas
    resize). Only one frame plus the running accumulator are held in memory at a
    time (np.maximum writes back into the accumulator), so even hundreds of
    full-size frames stay light. Same no-silent-drop accounting as _stack(): any
    missing/unreadable frame is reported LOUDLY at the end. A frame whose size
    differs from the first is resized to match (a complete stack with one resized
    frame beats a silently shorter trail)."""
    acc = None
    used = 0
    missing, unreadable, resized, redepth = [], [], [], []
    for i, n in enumerate(names):
        p = os.path.join(dirpath, n)
        if not os.path.exists(p):
            missing.append(n)
            continue
        # FULL DEPTH on purpose: this stack becomes the star trail people take
        # into an editor, so a 16-bit clean must stay 16-bit all the way through.
        # A JPEG or 8-bit TIFF still comes back as 8 bits, so nothing changes for
        # those users. (The VIDEO canvas stack below stays 8-bit -- an encoder
        # cannot use more, and it would only cost time.)
        im = _to_bgr(robust_imread(p, cv2.IMREAD_UNCHANGED))
        if im is None:
            unreadable.append(n)
            continue
        if acc is None:
            acc = im.copy()
        else:
            if im.shape != acc.shape:
                im = cv2.resize(im, (acc.shape[1], acc.shape[0]), interpolation=cv2.INTER_AREA)
                resized.append(n)
            if im.dtype != acc.dtype:
                im, acc = _match_depth(im, acc)      # never mix 8-bit with 16-bit
                redepth.append(n)
            np.maximum(acc, im, out=acc)
        used += 1
        if i % 50 == 0:
            print(f"  {label}: {i + 1}/{len(names)}", flush=True)
    print(f"  {label}: stacked {used} of {len(names)} frames", flush=True)
    dropped = missing + unreadable
    _LEFT_OUT.update(dropped)
    if dropped:
        print("  " + "!" * 60, flush=True)
        print(f"  WARNING [{label}]: {len(dropped)} frame(s) NOT stacked "
              f"({len(missing)} missing, {len(unreadable)} unreadable) -- the "
              f"stack is INCOMPLETE.", flush=True)
        print(f"    skipped: {', '.join(dropped[:20])}"
              + (f" ... (+{len(dropped) - 20} more)" if len(dropped) > 20 else ""),
              flush=True)
        print("  " + "!" * 60, flush=True)
    if resized:
        print(f"  NOTE [{label}]: {len(resized)} frame(s) had a different size and "
              f"were resized to match the first frame.", flush=True)
    if redepth:
        print(f"  NOTE [{label}]: {len(redepth)} frame(s) were a different bit depth "
              f"than the rest (an 8-bit and a 16-bit clean of the same shots in one "
              f"folder). They were brought to the deeper of the two so none of them "
              f"was lost from the stack.", flush=True)
    return acc


class IncrementalStack:
    """A lighten/maximum stacker fed ONE frame at a time, so a star-trail or
    before/after stack can be built DURING a run instead of in a second full pass
    over every frame afterward (the slow tail the user waits on today).

    It is the exact same math as _stack / _stack_fullres -- np.maximum into a
    running accumulator -- just spread across many feed() calls, with the same
    no-silent-drop accounting. Lighten-max is order-independent, so the result is
    bit-identical to stacking the same frames all at once (proved in
    tests/test_incremental_stack.py).

    canvas=(cw, ch): resize each frame to the video canvas before stacking (matches
    _stack, used for the before/after video). canvas=None: keep full native
    resolution (matches _stack_fullres, used for the star trail), including resizing
    a stray odd-sized frame to match the first one."""

    def __init__(self, label, canvas=None):
        self.label = label
        self.canvas = canvas
        self.acc = None
        self.used = 0
        self.missing = []
        self.unreadable = []
        self.resized = []
        self.redepth = []

    def feed_path(self, path):
        """Stack one frame by path. A missing or unreadable frame is RECORDED (not
        raised) so report() can warn loudly at the end, exactly like the batch stackers."""
        name = os.path.basename(path)
        if not os.path.exists(path):
            self.missing.append(name)
            return
        # canvas=None means this is the full-res star trail stack, which keeps the
        # frames' real depth; a canvas means the video, which stays 8-bit.
        im = robust_imread(path, cv2.IMREAD_COLOR if self.canvas is not None
                           else cv2.IMREAD_UNCHANGED)
        if im is None:
            self.unreadable.append(name)
            return
        self.feed_image(_to_bgr(im), name)

    def feed_image(self, im, name=""):
        """Stack one already-decoded upright BGR frame -- lets a caller fold in a
        frame it already holds in memory (zero extra disk read)."""
        if self.canvas is not None:
            cw, ch = self.canvas
            c = _fill_canvas(im, cw, ch)
            self.acc = c if self.acc is None else np.maximum(self.acc, c)
        else:
            if self.acc is None:
                self.acc = im.copy()
            else:
                if im.shape != self.acc.shape:
                    im = cv2.resize(im, (self.acc.shape[1], self.acc.shape[0]),
                                    interpolation=cv2.INTER_AREA)
                    if name:
                        self.resized.append(name)
                if im.dtype != self.acc.dtype:
                    # Never mix 8-bit with 16-bit -- see _match_depth. Silent
                    # corruption otherwise, not an error.
                    im, self.acc = _match_depth(im, self.acc)
                    if name:
                        self.redepth.append(name)
                np.maximum(self.acc, im, out=self.acc)
        self.used += 1

    def report(self):
        """Print the same LOUD no-silent-drop summary the batch stackers print."""
        print(f"  {self.label}: stacked {self.used} frames", flush=True)
        dropped = self.missing + self.unreadable
        _LEFT_OUT.update(dropped)
        if dropped:
            print("  " + "!" * 60, flush=True)
            print(f"  WARNING [{self.label}]: {len(dropped)} frame(s) NOT stacked "
                  f"({len(self.missing)} missing, {len(self.unreadable)} unreadable) -- "
                  f"the stack is INCOMPLETE.", flush=True)
            print(f"    skipped: {', '.join(dropped[:20])}"
                  + (f" ... (+{len(dropped) - 20} more)" if len(dropped) > 20 else ""),
                  flush=True)
            print("  " + "!" * 60, flush=True)
        if self.resized:
            print(f"  NOTE [{self.label}]: {len(self.resized)} frame(s) had a different "
                  f"size and were resized to match the first frame.", flush=True)
        if self.redepth:
            print(f"  NOTE [{self.label}]: {len(self.redepth)} frame(s) were a different "
                  f"bit depth than the rest (an 8-bit and a 16-bit clean of the same "
                  f"shots in one folder). They were brought to the deeper of the two so "
                  f"none of them was lost from the stack.", flush=True)

    def result(self):
        """The finished stacked image, or None if nothing was fed yet. BGR, 8-bit
        for the video canvas; BGR at the frames' own depth for the star trail."""
        return self.acc


# ════════════════════════════════════════════════════════════════════════════
# VIDEO-ONLY HELPERS — everything below is used solely by the before/after wipe
# video: text fonts, the bottom branding box, the slider grip, the per-frame
# divider positions for the loop, and the H.264 encoder. The star trail and red
# map do not touch any of these.
# ════════════════════════════════════════════════════════════════════════════

def _font(size, bold=False):
    """Load the Inter font (bold or regular) at `size` from assets/fonts, with a
    Helvetica then PIL-default fallback if the bundled font isn't found."""
    f = os.path.join(_FONT_DIR, f"Inter-{'Bold' if bold else 'Regular'}.ttf")
    if os.path.exists(f):
        return ImageFont.truetype(f, size)
    try:
        return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)
    except Exception:
        return ImageFont.load_default()


def _compose(image_region, cw, ch, box_h):
    """Put the stacked image in the TOP of a cw x ch canvas and a SOLID BLACK
    box across the bottom holding the tagline + URL. The text lives in its own
    box BELOW the photo, never over it, so foreground content (trees, gear,
    horizon) is never covered no matter what the shot contains."""
    full = np.zeros((ch, cw, 3), np.uint8)        # black everywhere first
    full[:ch - box_h] = image_region              # photo on top; bottom stays black

    pil = Image.fromarray(cv2.cvtColor(full, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    tag_f = _font(int(box_h * 0.30), bold=True)
    url_f = _font(int(box_h * 0.23), bold=False)

    def center(text, font, y, fill):
        bb = d.textbbox((0, 0), text, font=font)
        d.text(((cw - (bb[2] - bb[0])) // 2, y), text, font=font, fill=fill)

    y0 = ch - box_h
    center(TAGLINE, tag_f, y0 + int(box_h * 0.20), (255, 255, 255))
    center(URL, url_f, y0 + int(box_h * 0.58), (122, 184, 255))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def _draw_handle(img, cx, cy, r):
    """Draw the round comparison-slider grip on the divider: a white disc with
    gray < > chevrons, like the before/after sliders on the web. Drawn straight
    onto the image so it clips to a half disc (one arrow showing) when the line
    reaches a frame edge, matching the reference screenshots."""
    cv2.circle(img, (cx, cy), r, (255, 255, 255), -1, cv2.LINE_AA)         # white disc
    cv2.circle(img, (cx, cy), r, (120, 120, 120), max(1, int(r * 0.05)),
               cv2.LINE_AA)                                                # soft border
    g = (90, 90, 90)
    th = max(2, int(r * 0.11))
    off = int(r * 0.34)        # how far each chevron sits from center
    aw = int(r * 0.20)         # chevron arm horizontal reach
    ah = int(r * 0.30)         # chevron arm vertical reach
    lx = cx - off              # left chevron  <  (apex on the left)
    cv2.line(img, (lx + aw, cy - ah), (lx - aw, cy), g, th, cv2.LINE_AA)
    cv2.line(img, (lx - aw, cy), (lx + aw, cy + ah), g, th, cv2.LINE_AA)
    rx = cx + off              # right chevron  >  (apex on the right)
    cv2.line(img, (rx - aw, cy - ah), (rx + aw, cy), g, th, cv2.LINE_AA)
    cv2.line(img, (rx + aw, cy), (rx - aw, cy + ah), g, th, cv2.LINE_AA)


def _wipe_positions(cw):
    """The divider column X for every frame of the 10-second loop, in order.
    Move phases interpolate at a steady speed and END exactly on the target so
    the following hold continues from there; the loop is seamless because the
    return-to-center ends where the next move-right begins."""
    center = cw // 2

    def ramp(x0, x1, secs):
        n = max(1, int(round(secs * FPS)))
        return [int(round(x0 + (x1 - x0) * (k + 1) / n)) for k in range(n)]

    def hold(x, secs):
        return [x] * max(1, int(round(secs * FPS)))

    xs = ramp(center, cw, MOVE_RIGHT_S)     # center -> right edge (full before)
    xs += hold(cw, HOLD_BEFORE_S)
    xs += ramp(cw, 0, MOVE_LEFT_S)          # right edge -> left edge (full cleaned)
    xs += hold(0, HOLD_AFTER_S)
    xs += ramp(0, center, MOVE_CENTER_S)    # left edge -> center (loops)
    return xs


def _open_writer(path, cw, ch):
    """Return a frame writer that takes BGR frames. Uses CBR 15 Mbps H.264 with
    dark-scene adaptive quantization (aq-mode=3) and fine grain injection — the
    evidence-backed combination for surviving Facebook's mandatory re-encode of
    near-black star-field content. Falls back to the OpenCV writer if the bundled
    ffmpeg isn't installed."""
    try:
        import imageio_ffmpeg  # noqa: F401  (ensures the bundled ffmpeg is present)
        import imageio
        w = imageio.get_writer(
            path, format="FFMPEG", mode="I", fps=FPS, codec="libx264",
            macro_block_size=None,
            ffmpeg_params=[
                "-b:v", "15M", "-maxrate", "15M", "-bufsize", "30M",
                "-preset", "medium",
                "-pix_fmt", "yuv420p", "-profile:v", "high",
                "-x264-params", "aq-mode=3",
                "-vf", "noise=alls=6:allf=u",
            ])

        class _W:
            backend = "imageio/libx264 CBR-15M aq-mode=3 +grain"

            def write(self, bgr):
                w.append_data(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

            def close(self):
                w.close()
        return _W()
    except Exception as e:
        print(f"  (bundled ffmpeg unavailable: {e}; using OpenCV writer)", flush=True)
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"avc1"), FPS, (cw, ch))
        if not vw.isOpened():
            vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (cw, ch))

        class _W:
            backend = "opencv (low bitrate fallback)"

            def write(self, bgr):
                vw.write(bgr)

            def close(self):
                vw.release()
        return _W()


# ════════════════════════════════════════════════════════════════════════════
# THE THREE OUTPUTS — one public function each. All three lighten-stack frames
# (see "THE SHARED IDEA" at the top); they differ only in WHICH frames they stack
# and how they present the result.
# ════════════════════════════════════════════════════════════════════════════

def make_share_clip(original_dir, cleaned_dir=None, out_path=None,
                    before=None, after=None):
    """OUTPUT 2 — the before/after wipe VIDEO (this is the default CLI mode).

    `before`/`after`: optional pre-built canvas stacks (photo-region size, BGR) from
    the in-run incremental stacker. When both are passed, the two frame folders are
    NOT re-read or re-stacked -- the expensive second pass is skipped and we go
    straight to the wipe encode. When they're None (the plain CLI path) the folders
    are stacked here exactly as before.

    Builds two lighten-stacks at video resolution -- BEFORE (original frames,
    trails in) and AFTER (cleaned frames, trails out) -- then writes an MP4 where
    a white divider line with a round slider grip sweeps across the frame: left of
    the line shows the before, right shows the cleaned. The line starts centered,
    slides right (reveals full before), holds, slides left (reveals full cleaned),
    holds, returns to center, and loops seamlessly. A 10-second loop:
        center -> right edge    1.5s   (reveals full BEFORE)
        hold                    2.0s
        right edge -> left edge 3.0s   (reveals full CLEANED)
        hold                    2.0s
        left edge -> center     1.5s   (loops)
    A black branding box along the bottom carries the tagline + website and the
    wipe never touches it. Canvas is 4:5 matched to the photo orientation (1350x1080
    landscape / 1080x1350 portrait) so it fills a social post with minimal crop.
    The before and after folders are stacked from their OWN file lists paired by
    sequence position (not by filename), so a zero-padded cleaned export can't
    silently drop frames. Output defaults to <original_dir>/share_clip.mp4.
    """
    if cleaned_dir is None:
        cleaned_dir = os.path.join(original_dir, "cleaned")

    names = _list_frames(original_dir)
    if not names:
        raise SystemExit("no frames left after skipping the first 3 and last 3")

    first = robust_imread(os.path.join(original_dir, names[0]), cv2.IMREAD_COLOR)
    if first is None:
        raise SystemExit("could not read first frame")
    cw, ch = _canvas_size(first.shape[1], first.shape[0])
    box_h = int(ch * BOX_FRAC)
    img_h = ch - box_h                                          # photo region height

    if before is not None and after is not None:
        # Pre-built canvas stacks from the in-run incremental stacker -- skip the
        # whole second read pass over every frame and go straight to the encode.
        print(f"{len(names)} frames, canvas {cw}x{ch} (using pre-built in-run stacks)")
    else:
        # Stack each folder from its OWN file list, paired by sequence position, not
        # by matching filenames: a cleaned export may zero-pad early names (001.jpg)
        # while the originals don't (1.jpg), and name-matching would silently drop
        # every mismatch from the cleaned stack (shorter trails on one side).
        if not os.path.isdir(cleaned_dir):
            raise SystemExit(f"cleaned folder not found: {cleaned_dir}")
        clean_names = _list_frames(cleaned_dir)
        if not clean_names:
            raise SystemExit(f"no cleaned frames found in {cleaned_dir}")
        if len(clean_names) != len(names):
            print(f"  NOTE: {len(names)} before frames vs {len(clean_names)} cleaned "
                  f"frames; stacking each folder's full set.", flush=True)
        print(f"{len(names)} frames (first {SKIP_FIRST} and last {SKIP_LAST} skipped), "
              f"canvas {cw}x{ch}")
        before = _stack(original_dir, names, cw, img_h, "before")       # originals: trails in
        after = _stack(cleaned_dir, clean_names, cw, img_h, "after")    # cleaned: trails out
        if before is None or after is None:
            raise SystemExit(f"stacking failed (cleaned dir = {cleaned_dir})")

    # Base canvas with the black text box rendered once; each frame overwrites
    # only the photo region above it.
    base = _compose(np.zeros((img_h, cw, 3), np.uint8), cw, ch, box_h)
    r = max(20, int(cw * 0.035))      # grip radius scales with the canvas
    cy = img_h // 2                   # grip centered vertically in the photo
    lw = max(2, int(cw * 0.0035))     # divider line half-width

    if out_path is None:
        out_path = os.path.join(original_dir, "STC_share_video.mp4")
    writer = _open_writer(out_path, cw, ch)
    print(f"  encoder: {writer.backend}", flush=True)

    positions = _wipe_positions(cw)
    for x in positions:
        wiped = after.copy()                  # right of the line = cleaned
        if x > 0:
            wiped[:, :x] = before[:, :x]      # left of the line = before
        lo = max(0, x - lw)
        hi = min(cw, x + lw + 1)
        wiped[:, lo:hi] = (255, 255, 255)     # the white divider line
        _draw_handle(wiped, x, cy, r)         # the round grip with < > chevrons
        frame = base.copy()
        frame[:img_h] = wiped
        writer.write(frame)
    writer.close()

    total = len(positions)
    print(f"wrote {out_path}  ({total} frames, {total / FPS:.0f}s wipe loop: "
          f"{MOVE_RIGHT_S:.1f}s right / {HOLD_BEFORE_S:.0f}s / {MOVE_LEFT_S:.0f}s left / "
          f"{HOLD_AFTER_S:.0f}s / {MOVE_CENTER_S:.1f}s center)")
    return out_path


def _all_frames(folder):
    """Every shot in `folder` (one file per shot), with NO test-shot skip: saved frames are
    everything the person has, unlike the stack, which skips the first and last 3."""
    return dedupe_frames(
        _drop_older_twins(folder, [f for f in os.listdir(folder)
                                   if is_image_name(f)
                                   and os.path.isfile(os.path.join(folder, f))]),
        prefer_raw=False)


def _frames_already_in(folder):
    """True when `folder` already holds image files (so saving into it would mix or replace)."""
    try:
        return any(is_image_name(f) and os.path.isfile(os.path.join(folder, f))
                   for f in os.listdir(folder))
    except OSError:
        return False


def frames_in_range(folder, trim_start=0, trim_end=0):
    """The frames the Frame Range slider shows as "Using N of M": every frame in `folder`
    (no test-shot skip, the slider's total counts them) with `trim_start` cut off the front
    and `trim_end` off the back. None when no range is set (use every frame as before) or
    when the range would leave fewer than MIN_FRAMES_SHOWN. Saved frames and the growing
    trail use this, so "Using 132 of 446" saves 132, not 446 (Bruce, 2026-12-17)."""
    ts, te = max(0, int(trim_start or 0)), max(0, int(trim_end or 0))
    if not ts and not te:
        return None
    allf = _all_frames(folder)
    kept = allf[ts:len(allf) - te] if te else allf[ts:]
    return kept if len(kept) >= MIN_FRAMES_SHOWN else None


def save_plain_frames(src_dir, out_dir, names=None):
    """Copy every frame of `src_dir` (or just `names`, the Frame Range) into `out_dir`
    unchanged (Save frames to a folder, with Gap Fill off). Never touches `src_dir`.
    Returns how many were copied."""
    import shutil
    names = list(names) if names is not None else _all_frames(src_dir)
    os.makedirs(out_dir, exist_ok=True)
    done = 0
    for i, nm in enumerate(names):
        try:
            shutil.copy2(os.path.join(src_dir, nm), os.path.join(out_dir, nm))
            done += 1
        except OSError:
            pass
        print(f"  Saving frames: {i + 1}/{len(names)}", flush=True)
    print(f"  Saving frames: saved {done} frames to {out_dir}", flush=True)
    return done


def save_accumulation(frames_dir, out_dir, jpeg_quality=95, comet_tail=0.0, taper=0.0,
                      thicken_px=0, brightness_stops=0.0, fg=None, names=None):
    """Save the growing trail: picture N is the star trail made from frames 1 to N, one file
    per frame (like StarStax saving each step). Same names and file type as the frames. It
    follows the look picked on the Star Trail tab, so the pictures are a time-lapse of the
    finished trail being drawn:
      * plain: frames 1 to N lighten-stacked;
      * Comet (`comet_tail`, a fraction of the whole run, as for the finished trail): the same
        running fade, so picture N is the comet after N frames, tail behind a bright head;
      * Fading Ends (`taper`, a fraction of the run): only the START fades in. The end is still
        growing, so it cannot fade out yet (the last picture therefore has no end fade);
      * Thickening and Brightness are applied to every picture, as to the finished trail.
    Trail Smoothing and hot-pixel removal are NOT applied (smoothing builds in-between frames
    and cannot be done one step at a time; see the Star Trail tab's note).
    Reads the frames one at a time and never changes them. Returns how many pictures were
    written."""
    names = _all_frames(frames_dir) if names is None else [
        x for x in names if os.path.isfile(os.path.join(frames_dir, x))]
    os.makedirs(out_dir, exist_ok=True)
    n = len(names)
    fade = None
    if comet_tail and float(comet_tail) > 0 and not (taper and float(taper) > 0):
        fade = 0.04 ** (1.0 / max(1, int(round(float(comet_tail) * n))))
    ramp = taper_ramp_frames(n, taper) if (taper and float(taper) > 0) else 0
    acc = None
    top = None
    done = 0
    for i, nm in enumerate(names):
        im = _to_bgr(robust_imread(os.path.join(frames_dir, nm), cv2.IMREAD_UNCHANGED))
        if im is None:
            continue
        if top is None:       # the first readable frame sets the pictures' depth
            top = 65535.0 if im.dtype == np.uint16 else 255.0
        f = _fold_depth(im, top)
        if ramp > 0 and i < ramp:         # start fade only: weights by frames in from the start
            f *= taper_weight(i, 10 ** 9, ramp) ** (1.0 / TAPER_GAMMA)
        if acc is None:
            acc = f
        else:
            if f.shape != acc.shape:
                f = cv2.resize(f, (acc.shape[1], acc.shape[0]), interpolation=cv2.INTER_AREA)
            if fade is not None:
                acc *= fade
            np.maximum(acc, f, out=acc)
        pic = np.clip(acc, 0, top).astype(np.uint16 if top > 255 else np.uint8)
        if thicken_px and int(thicken_px) > 0:
            pic = _thicken(pic, thicken_px, fg)
        if brightness_stops and float(brightness_stops) != 0.0:
            pic = apply_brightness(pic, brightness_stops)
        ext = os.path.splitext(nm)[1].lower()
        if ext in (".jpg", ".jpeg") and pic.dtype == np.uint16:
            pic = (pic >> 8).astype(np.uint8)
        params = [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)] if ext in (".jpg", ".jpeg") else None
        if robust_imwrite(os.path.join(out_dir, nm), pic, params):
            done += 1
        print(f"  Growing trail: {i + 1}/{len(names)}", flush=True)
    print(f"  Growing trail: saved {done} pictures to {out_dir}", flush=True)
    return done


def look_is_active(comet_tail=0.0, taper=0.0, smooth_px=0, brightness_stops=0.0):
    """True when the Star Trail tab's look changes the individual frames (Comet, Fading Ends,
    Trail Smoothing or Brightness), so saved frames must have it built in."""
    return bool((comet_tail and float(comet_tail) > 0) or (taper and float(taper) > 0)
                or (smooth_px and int(smooth_px) > 0)
                or (brightness_stops and float(brightness_stops) != 0.0))


def bake_frames(src_dir, names, out_dir, comet_tail=0.0, taper=0.0, smooth_px=0,
                brightness_stops=0.0, fg=None, reverse=False, jpeg_quality=95):
    """Save each frame with the chosen look built in, so that stacking the saved frames with a
    plain lighten (in StarStaX, Photoshop, anything) gives the finished star trail.
    The look of the finished trail is a lighten-max of the frames, so each part can be put into
    the single frame that makes it:
      * Fading Ends: frame j is dimmed by its distance from the nearest end (taper_weight);
      * Comet: frame j is dimmed by fade ** (frames after it), so older positions are dimmer
        (the same running fade as the comet stack); `reverse` flips which end is the tail;
      * Trail Smoothing: the frame is softened, the ground put back sharp from `fg`;
      * Brightness: the midtone curve, which keeps the order of brightness and so gives the same
        trail whether it is applied to each frame or to the stack.
    Thickening is a property of long finished trails, not single frames, so it is not applied
    here. Reads each frame once and never changes it. Returns how many were saved."""
    names = list(names)
    n = len(names)
    os.makedirs(out_dir, exist_ok=True)
    taper_on = bool(taper) and float(taper) > 0
    ramp = taper_ramp_frames(n, taper) if taper_on else 0
    fade = None
    if not taper_on and comet_tail and float(comet_tail) > 0:
        fade = 0.04 ** (1.0 / max(1, int(round(float(comet_tail) * n))))
    radius = int(smooth_px or 0)
    done = 0
    for i, nm in enumerate(names):
        im = _to_bgr(robust_imread(os.path.join(src_dir, nm), cv2.IMREAD_UNCHANGED))
        if im is None:
            continue
        top = 65535.0 if im.dtype == np.uint16 else 255.0
        dtype = im.dtype
        f = im.astype(np.float32)
        if radius > 0:
            eff = smooth_radius_for_width(min(radius, SMOOTH_MAX_RADIUS), im.shape[1],
                                          SMOOTH_REFERENCE_WIDTH)
            sm = smooth_frame(im, eff)
            if fg is not None:
                g = fg if fg.shape[:2] == f.shape[:2] else cv2.resize(
                    fg, (f.shape[1], f.shape[0]), interpolation=cv2.INTER_NEAREST)
                sm = np.where((g > 127)[..., None], f, sm)
            f = sm.astype(np.float32)
        if ramp > 0:
            w = taper_weight(i, n, ramp)
            if w < 1.0:
                f *= w ** (1.0 / TAPER_GAMMA)
        elif fade is not None:
            after = i if reverse else (n - 1 - i)
            f *= fade ** after
        pic = np.clip(f, 0, top).astype(dtype)
        if brightness_stops and float(brightness_stops) != 0.0:
            pic = apply_brightness(pic, brightness_stops)
        ext = os.path.splitext(nm)[1].lower()
        params = [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)] if ext in (".jpg", ".jpeg") else None
        if robust_imwrite(os.path.join(out_dir, nm), pic, params):
            done += 1
        print(f"  Saving frames: {i + 1}/{n}", flush=True)
    print(f"  Saving frames: saved {done} frames with the look built in to {out_dir}", flush=True)
    return done


def make_gapfilled_frames(cleaned_dir, out_dir, foreground=None, jpeg_quality=95, names=None):
    """Gap Fill the CLEANED frames and save each as its own file in `out_dir` (a folder
    the person picked). The cleaned frames are never changed. The star step is sampled on
    pairs spread across the run first (modules.gapfill.sample_step), so every frame gets the
    same number of in-between copies. Motion is tracked on the cleaned neighbours, which
    are free of the trails that confuse the tracker (stelle-100, 2026-12-16)."""
    from modules.gapfill import GapFiller, sample_step
    names = list(names) if names is not None else _all_frames(cleaned_dir)
    if len(names) < 2:
        print("  Gap Fill: needs at least two cleaned frames", flush=True)
        return 0
    os.makedirs(out_dir, exist_ok=True)

    def load(i):
        if not 0 <= i < len(names):
            return None
        return _to_bgr(robust_imread(os.path.join(cleaned_dir, names[i]), cv2.IMREAD_UNCHANGED))

    first = None
    for _k in range(min(len(names), 5)):      # the first frame may be unreadable
        first = load(_k)
        if first is not None:
            break
    ground = None
    if foreground and os.path.exists(foreground):
        m = robust_imread(foreground, cv2.IMREAD_GRAYSCALE)
        if m is not None and first is not None:
            if m.shape[:2] != first.shape[:2]:      # painted at another size: fit it, keep the ground safe
                m = cv2.resize(m, (first.shape[1], first.shape[0]), interpolation=cv2.INTER_NEAREST)
            ground = m > 0
    step = sample_step(len(names), load, ground=ground)     # the sky only, never the foreground
    print(f"  Gap Fill: star step {step if step is None else round(step, 2)} px "
          f"(sampled across the run)", flush=True)
    gf = GapFiller(available_bytes=_available_bytes, locked_step=step)
    _lock = threading.Lock()
    _progress = {"done": 0, "finished": 0}

    def one(i):
        """Gap Fill frame i and save it. With the star step fixed for the whole run
        (sample_step), a frame depends only on itself and its neighbour, so frames can be
        done side by side and give exactly the same pictures as one at a time."""
        nm = names[i]
        cur = load(i)
        saved = False
        if cur is not None:
            nxt = load(i + 1)
            if nxt is not None:
                ra, rb = cur, nxt
            else:                                  # the last frame: carry the motion forward
                ra, rb = load(i - 1), cur
            out = gf.fill(cur, ra, rb, ground) if ra is not None else cur
            ext = os.path.splitext(nm)[1].lower()
            params = [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)] if ext in (".jpg", ".jpeg") else None
            saved = bool(robust_imwrite(os.path.join(out_dir, nm), out, params))
        with _lock:
            _progress["done"] += 1 if saved else 0
            _progress["finished"] += 1
            print(f"  Gap Fill: {_progress['finished']}/{len(names)}", flush=True)
        return saved

    # Worker count: frames are independent only when the step is locked; each worker holds one
    # frame's working memory (BYTES_PER_PX per pixel), so the count is capped by free memory.
    workers = 1
    if step is not None and first is not None and len(names) > 2:
        from modules.gapfill import memory_needed
        need = memory_needed(first.shape[0], first.shape[1], first.dtype)
        avail = _available_bytes()
        by_mem = int(0.5 * avail / need) if (avail and need > 0) else 1
        workers = max(1, min(6, (os.cpu_count() or 2) // 2, by_mem, len(names)))
    if workers > 1:
        print(f"  Gap Fill: working on {workers} frames at a time", flush=True)
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(one, range(len(names))))
    else:
        for i in range(len(names)):
            one(i)
    done = _progress["done"]
    for why in gf.notes:
        print(f"  NOTE: some frames were left as they were: {why}", flush=True)
    if gf.notes:
        print("STC_WARN: Gap Fill couldn't fill some photos, so they were left as they were.",
              flush=True)
    print(f"  Gap Fill: saved {done} of {len(names)} frames to {out_dir}", flush=True)
    return done


def make_red_trail_map(original_dir, out_path=None, masks_dir=None,
                       foreground_mask=None):
    """OUTPUT 3 — the RED TRAIL MAP (dev-only in the app, `--red-map`).

    The lighten-stacked BEFORE image with every DETECTED trail painted solid red:
    a picture of what the detector found. Detections come from the per-frame
    <stem>_polys.json files STC writes to cleanr_workspace/masks/ during a run,
    unioned across frames. The foreground is excluded via the foreground mask so
    red never lands on the landscape. Skips the first/last 3 like the video. No
    silent drops: frames missing detections are counted and reported."""
    import json
    if masks_dir is None or foreground_mask is None:
        from modules.workspace import find_workspace
        ws = find_workspace(original_dir) or os.path.join(original_dir, "cleanr_workspace")
        if masks_dir is None:
            masks_dir = os.path.join(ws, "masks")
        if foreground_mask is None:
            _fg = os.path.join(ws, "foreground_mask.png")
            foreground_mask = _fg if os.path.exists(_fg) else None
    exts = tuple(IMAGE_EXTS)

    names = sorted(
        [f for f in os.listdir(original_dir)
         if os.path.splitext(f)[1].lower() in exts and is_image_name(f)
         and os.path.isfile(os.path.join(original_dir, f))],
        key=natural_key,
    )
    end = len(names) - SKIP_LAST
    names = names[SKIP_FIRST:end] if end > SKIP_FIRST else names[SKIP_FIRST:]
    if not names:
        raise SystemExit("no frames to map")

    first = robust_imread(os.path.join(original_dir, names[0]), cv2.IMREAD_COLOR)
    if first is None:
        raise SystemExit("could not read first frame")
    cw, ch = _canvas_size(first.shape[1], first.shape[0])
    print(f"red map: canvas {cw}x{ch}  (detections from {masks_dir})")

    before = None
    red = np.zeros((ch, cw), np.uint8)
    used = 0
    n_poly = 0
    no_detect = []
    for nm in names:
        im = robust_imread(os.path.join(original_dir, nm), cv2.IMREAD_COLOR)
        if im is None:
            continue
        before = _fill_canvas(im, cw, ch) if before is None \
            else np.maximum(before, _fill_canvas(im, cw, ch))
        used += 1
        pj = os.path.join(masks_dir, os.path.splitext(nm)[0] + "_polys.json")
        if not os.path.exists(pj):
            no_detect.append(nm)
            continue
        try:
            d = json.load(open(pj))
        except Exception:
            no_detect.append(nm)
            continue
        W, H = d.get("width"), d.get("height")
        if not W or not H:
            continue
        scale = max(cw / W, ch / H)
        x0 = (W * scale - cw) / 2.0
        y0 = (H * scale - ch) / 2.0
        for p in d.get("polygons", []):
            pts = np.array(p.get("corners", []), np.float32)
            if len(pts) < 3:
                continue
            pts[:, 0] = pts[:, 0] * scale - x0
            pts[:, 1] = pts[:, 1] * scale - y0
            cv2.fillPoly(red, [pts.astype(np.int32)], 255)
            n_poly += 1
    if before is None:
        raise SystemExit("no readable frames")

    # Exclude the foreground so red never lands on the landscape (255 = foreground).
    if foreground_mask:
        fg = robust_imread(foreground_mask, cv2.IMREAD_GRAYSCALE)
        if fg is not None:
            fg = _fill_canvas(fg, cw, ch)
            red[fg > 127] = 0

    overlay = before.copy()
    overlay[red > 0] = (0, 0, 255)        # solid red (BGR) on detected trails

    if out_path is None:
        from modules.workspace import find_workspace
        ws = find_workspace(original_dir) or os.path.join(original_dir, "cleanr_workspace")
        out_path = os.path.join(ws, "STC_red_trail_map.jpg")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    robust_imwrite(out_path, overlay, [cv2.IMWRITE_JPEG_QUALITY, 95])
    pct = 100.0 * (red > 0).mean()
    print(f"wrote {out_path}  ({used} frames, {n_poly} detections, "
          f"{pct:.1f}% red)")
    if no_detect:
        print(f"  NOTE: {len(no_detect)} frame(s) had no saved detections "
              f"(run with detection-saving on for the full map; e.g. {no_detect[0]})")
    return out_path


def _fold_depth(im, top):
    """A frame as float32 on the stack's own scale (top = 255 or 65535). A frame of the
    other depth is promoted or reduced by the same x257 the cleaning engine uses, so an
    8-bit frame among 16-bit ones is never clipped or crashed on."""
    f = im.astype(np.float32)
    frame_top = 65535.0 if im.dtype == np.uint16 else 255.0
    if frame_top != top:
        f *= top / frame_top
    return f


def _comet_stack_fullres(dirpath, names, tail_frames):
    """DEV-ONLY comet stack. Like _stack_fullres, but dims the running stack a
    little before folding each new frame, so every star trail fades into a comet
    tail. ORDER MATTERS here (unlike order-independent lighten-max), and `names`
    arrives in true capture order from _list_frames. `tail_frames` is how many
    frames of star motion stay visible: the per-frame dim factor is chosen so a
    trail is about 4% bright (near invisible) after that many frames."""
    fade = 0.04 ** (1.0 / max(int(tail_frames), 1))
    acc = None
    top = None
    used = 0
    for i, nm in enumerate(names):
        im = _to_bgr(robust_imread(os.path.join(dirpath, nm), cv2.IMREAD_UNCHANGED))
        if im is None:
            continue
        if top is None:       # the first readable frame sets the stack's depth
            top = 65535.0 if im.dtype == np.uint16 else 255.0
        f = _fold_depth(im, top)
        if acc is None:
            acc = f
        else:
            if f.shape != acc.shape:
                f = cv2.resize(f, (acc.shape[1], acc.shape[0]), interpolation=cv2.INTER_AREA)
            acc *= fade
            np.maximum(acc, f, out=acc)
        used += 1
        # Per-frame progress so the Star Trail window's bar moves during a comet
        # rebuild (parsed as "label: i/n" by the GUI, same as _stack_fullres).
        print(f"  comet star trail: {i + 1}/{len(names)}", flush=True)
    if acc is None:
        return None
    print(f"  comet star trail: faded-stacked {used} frames "
          f"(tail {int(tail_frames)} frames, per-frame dim {fade:.3f})", flush=True)
    return np.clip(acc, 0, top).astype(np.uint16 if top > 255 else np.uint8)


# Tapered Ends: how dark the very first / very last frame is, in photographic
# stops. 7.5 stops is about 0.5% brightness -- effectively invisible -- and is the
# depth the hand method this copies reaches over its 150-frame ramp.
TAPER_DEPTH_STOPS = 7.5
# The stops are LIGHT stops, like Photoshop's Exposure adjustment (which works in
# linear light). The frames hold gamma-encoded values, so a light multiplier w is a
# multiplier of w ** (1 / TAPER_GAMMA) on the stored numbers. Multiplying the stored
# numbers by w directly made the fade about twice as steep as his.
TAPER_GAMMA = 2.2
TAPER_MIN_FRAMES = 3      # each end tapers at least this many frames
TAPER_MIN_SEQUENCE = 10   # below this many frames a taper is too coarse to see


def taper_ramp_frames(n_frames, fraction):
    """How many frames each end of the sequence tapers over: `fraction` of the
    sequence (0.1 / 0.2 / 0.3), never fewer than TAPER_MIN_FRAMES, and never more
    than half the sequence (so the two ends cannot overlap)."""
    k = int(round(float(fraction) * int(n_frames)))
    return max(0, min(max(k, TAPER_MIN_FRAMES), int(n_frames) // 2))


def taper_weight(i, n_frames, ramp):
    """Brightness multiplier (0..1) for frame `i` of `n_frames`. The first and last
    `ramp` frames climb from TAPER_DEPTH_STOPS dark up to full brightness; every
    frame between them is 1.0 (untouched). A step of equal stops per frame is a
    steady geometric fade, the same shape as Comet Mode's."""
    if ramp <= 0:
        return 1.0
    d = min(i, n_frames - 1 - i)          # frames in from the nearest end
    if d >= ramp:
        return 1.0
    return 2.0 ** (-TAPER_DEPTH_STOPS * (1.0 - d / float(ramp)))


def _taper_stack_fullres(dirpath, names, fraction):
    """Tapered Ends stack: every trail fades in at its start and out at its end,
    while the middle of the sequence stays at full brightness. Each frame is dimmed
    by taper_weight() by its distance from the nearest end of the sequence, then
    folded in with lighten-max. Unlike Comet Mode the dimming depends only on the
    frame's position, not on how old the star's earlier positions are. Capture order
    matters (the ends are the ends), and `names` arrives in true capture order."""
    n = len(names)
    ramp = taper_ramp_frames(n, fraction)
    acc = None
    top = None
    used = 0
    for i, nm in enumerate(names):
        im = _to_bgr(robust_imread(os.path.join(dirpath, nm), cv2.IMREAD_UNCHANGED))
        if im is None:
            continue
        if top is None:       # the first readable frame sets the stack's depth
            top = 65535.0 if im.dtype == np.uint16 else 255.0
        f = _fold_depth(im, top)
        w = taper_weight(i, n, ramp)
        if w < 1.0:
            f *= w ** (1.0 / TAPER_GAMMA)   # light multiplier -> stored-value multiplier
        if acc is None:
            acc = f
        else:
            if f.shape != acc.shape:
                f = cv2.resize(f, (acc.shape[1], acc.shape[0]), interpolation=cv2.INTER_AREA)
            np.maximum(acc, f, out=acc)
        used += 1
        print(f"  tapered star trail: {i + 1}/{n}", flush=True)
    if acc is None:
        return None
    print(f"  tapered star trail: stacked {used} frames "
          f"(ramp {ramp} frames at each end)", flush=True)
    return np.clip(acc, 0, top).astype(np.uint16 if top > 255 else np.uint8)


def _thicken(img, px, fg_mask=None):
    """Widen the long star trails by `px` pixels WITHOUT fattening the tiny noise
    specks. A plain dilation grows every bright pixel, so single-pixel chroma noise
    and hot pixels balloon into blobs. Instead, only bright shapes long enough to be
    a trail (>= 12 px on the longer side) are widened; isolated dots are left as-is.

    fg_mask (grayscale HxW, 255 = foreground) protects the ground: the foreground is
    never treated as a trail, and its pixels are restored untouched at the end, so a
    lit building/rock/snow can never be fattened or grown into."""
    px = int(px)
    if px <= 0:
        return img
    H, W = img.shape[:2]
    fg = None
    if fg_mask is not None:
        fg = fg_mask
        if fg.shape[:2] != (H, W):
            fg = cv2.resize(fg, (W, H), interpolation=cv2.INTER_NEAREST)
        fg = fg > 127
    bw = (img.max(2) > 24).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bw, 8)
    # One lookup pass, not one full-image scan per shape: a dense star field has
    # tens of thousands of bright dots, and the per-shape loop this replaces cost
    # ~13s at full resolution (measured, 38k shapes). Output is bit-identical.
    is_trail = (np.maximum(st[:, cv2.CC_STAT_WIDTH],
                           st[:, cv2.CC_STAT_HEIGHT]) >= 12)
    is_trail[0] = False                       # label 0 is the background
    trail = is_trail[lab].astype(np.uint8)
    if fg is not None:
        trail[fg] = 0                            # never widen the foreground itself
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    zone = cv2.dilate(trail, kern) > 0            # only around real trails
    grown = np.maximum(img, cv2.dilate(img, kern))
    out = img.copy()
    out[zone] = grown[zone]
    if fg is not None:
        out[fg] = img[fg]                        # keep the ground exactly as shot
    return out


def apply_brightness(img, amount):
    """Midtone brightness curve, the Levels midtone slider: black stays black and white
    stays white, and everything between moves. amount > 0 lifts the middle tones,
    amount < 0 pulls them down (the sky goes darker while the brightest trails stay
    bright). The curve is v' = v ** (2 ** -amount) on values scaled 0..1. A plain
    multiply was tried first and looked flat: it turned a bright sky into grey and
    gave the trails no extra contrast. A lookup table keeps it exact for 16-bit
    and avoids a float copy of a picture that can be 100+ MB."""
    top = 65535 if img.dtype == np.uint16 else 255
    expo = 2.0 ** (-float(amount))
    lut = np.round(top * (np.arange(top + 1, dtype=np.float64) / top) ** expo)
    return lut.astype(img.dtype)[img]


# ── TRAIL SMOOTHING ─────────────────────────────────────────────────────────
# Each frame's stars are softened into small round blobs BEFORE the frames are
# stacked, so the dots of a trail overlap into one continuous soft line (the look
# of a slightly out-of-focus lens). It has to happen per frame: closing, widening
# or direction-filling the finished stack fused neighbouring trails and left
# blocky seams (tried and rejected, see the project notes). The recipe, as
# approved on the Joshua Tree 700-frame set (2026-11-19):
#   1. brightness curve up (gamma 2.2), so the blur mixes light, not stored values
#   2. near-white stars boosted a little first, so they bloom like out of focus
#   3. round disc blur, radius 1 to 5 (3 is the look that was picked)
#   4. curve back down
#   5. each frame averaged with the frames either side of it
# The sharp original is NEVER put back on top: that made beads and a thin core.
SMOOTH_GAMMA = 2.2
SMOOTH_HIGHLIGHT_START = 0.70      # stored value (0..1) above which stars are boosted
SMOOTH_HIGHLIGHT_GAIN = 4.0        # up to 5x the light at pure white
SMOOTH_MAX_RADIUS = 5
# The radius is in pixels, but a trail looks thinner on a higher-megapixel frame, so
# the radius is scaled by the picture's width against this reference (5472 px, the
# 20 MP frames Medium was picked on). Medium then looks the same on every camera.
SMOOTH_REFERENCE_WIDTH = 5472
_SMOOTH_KERNELS = {}


def smooth_radius_for_width(radius, width, reference=SMOOTH_REFERENCE_WIDTH):
    """The blur radius to use on a frame `width` pixels wide. With no reference
    the radius is used as given."""
    if not reference or width <= 0:
        return float(radius)
    return float(radius) * float(width) / float(reference)


def _smooth_kernel(radius):
    """Soft-edged round disc, normalised to add up to 1. `radius` may be a
    fraction (scaled radii are); a whole number gives the same disc as always."""
    radius = round(float(radius), 2)
    k = _SMOOTH_KERNELS.get(radius)
    if k is None:
        n = int(np.ceil(radius))
        yy, xx = np.mgrid[:2 * n + 3, :2 * n + 3]
        d = np.hypot(yy - (n + 1), xx - (n + 1))
        k = np.clip(radius + 0.5 - d, 0, 1).astype(np.float32)
        k /= k.sum()
        _SMOOTH_KERNELS[radius] = k
    return k


_SMOOTH_LUTS = {}
SMOOTH_MAX_THREADS = 8      # measured 2026-11-19: 8 threads gave the best time, 12 no better
SMOOTH_SPARE_CORES = 2      # left free for the window and the rest of the machine


def _smooth_lut(top):
    """What the brightness curve up (gamma) AND the near-white boost do to every
    possible stored value, worked out once: 256 entries for 8-bit, 65536 for 16-bit.
    Both steps depend only on a pixel's own value, so a table lookup gives exactly
    what computing them per pixel does, at a fraction of the cost."""
    lut = _SMOOTH_LUTS.get(top)
    if lut is None:
        n = int(top) + 1
        x = np.arange(n, dtype=np.float32) * np.float32(1.0 / top)
        lin = np.power(x, np.float32(SMOOTH_GAMMA))
        hl = x - np.float32(SMOOTH_HIGHLIGHT_START)
        hl *= np.float32(1.0 / (1.0 - SMOOTH_HIGHLIGHT_START))
        np.clip(hl, 0.0, 1.0, out=hl)
        hl *= np.float32(SMOOTH_HIGHLIGHT_GAIN)
        hl += np.float32(1.0)
        lin *= hl
        _SMOOTH_LUTS[top] = lut = lin
    return lut


def smooth_threads():
    """Worker threads for the smoothing bands: the machine's cores less a couple
    left free, never more than SMOOTH_MAX_THREADS, never fewer than 1."""
    n = int(cv2.getNumberOfCPUs()) if hasattr(cv2, "getNumberOfCPUs") else (os.cpu_count() or 1)
    return max(1, min(SMOOTH_MAX_THREADS, n - SMOOTH_SPARE_CORES))


# Memory safeguard (2026-11-20). A 45 MP 16-bit TIFF sequence peaked at about 6.8 GB.
# Before the run starts we work out how much memory the whole frame needs at once; if
# that is more than the share of the free memory we allow, the picture is stacked in
# horizontal strips instead (every frame is read once per strip). The stack works one
# pixel at a time and the blur reads a few rows either side of a strip, so the result
# is the same; only the time grows.
SMOOTH_MEM_BUDGET = 0.70      # share of the memory free right now that smoothing may use
SMOOTH_MEM_OVERHEAD = 1.4     # measured: the real peak (6.8 GB) was about 1.3x the arrays added up
SMOOTH_MAX_STRIPS = 16
SMOOTH_MIN_STRIP_ROWS = 64


def _available_bytes():
    """Memory free right now, or None when it cannot be read."""
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:
        return None


def smooth_memory_plan(h, w, bytes_per_sample, with_ground, available=None, between=0):
    """(strips, bytes_needed_whole) for stacking an h-by-w colour frame.

    Bytes needed per sample at once: three smoothed frames kept for the average (12),
    the stack (4), the unsmoothed ground stack when there is a ground mask (4), thread
    scratch while the blur runs (8), and this frame and the next one read ahead
    (2 x the file's bytes per sample). The first four shrink with the strip height; the
    last does not. `strips` is 1 when everything fits in the allowed share of the free
    memory."""
    n = float(h) * float(w) * 3.0
    # With in-between frames (`between` per pair) the average reaches one real step
    # either side, so 2*(between+1)+1 smoothed frames are kept, not three; the motion
    # field (8 bytes a pixel, a third of that per sample) and the in-between frame
    # being made add about 3 + 2 x the file's bytes per sample.
    kept = 2 * (int(between) + 1) + 1
    per_strip = 4.0 * kept + 4.0 + (4.0 if with_ground else 0.0) + 8.0
    if between:
        per_strip += 3.0 + 2.0 * float(bytes_per_sample)
    fixed = 2.0 * float(bytes_per_sample)
    whole = SMOOTH_MEM_OVERHEAD * n * (per_strip + fixed)
    if available is None:
        available = _available_bytes()
    if not available:
        return 1, whole
    budget = SMOOTH_MEM_BUDGET * float(available)
    if whole <= budget:
        return 1, whole
    room = budget - SMOOTH_MEM_OVERHEAD * n * fixed
    if room <= 0:
        strips = SMOOTH_MAX_STRIPS
    else:
        strips = int(np.ceil(SMOOTH_MEM_OVERHEAD * n * per_strip / room))
    strips = min(max(strips, 2), SMOOTH_MAX_STRIPS, max(1, int(h) // SMOOTH_MIN_STRIP_ROWS))
    return int(strips), whole


def _smooth_band(im, y0, y1, kernel, lut, top):
    """Rows y0..y1 of the smoothed frame. Reads a few rows either side of the band
    (half the blur's width) so the blur is the same at the seams as on the whole
    frame; the real top and bottom of the picture reflect, as before."""
    H = im.shape[0]
    pad = kernel.shape[0] // 2 + 1
    a, b = max(0, y0 - pad), min(H, y1 + pad)
    lin = lut[im[a:b]]
    out = cv2.filter2D(lin, -1, kernel, borderType=cv2.BORDER_REFLECT)
    out = out[y0 - a:y0 - a + (y1 - y0)]
    np.clip(out, 0.0, 1.0, out=out)
    np.power(out, np.float32(1.0 / SMOOTH_GAMMA), out=out)
    out *= np.float32(top)
    return out


def smooth_frame(im, radius, bands=None, workers=None, rows=None):
    """One frame softened (steps 1 to 4 above). Takes an 8-bit or 16-bit BGR frame
    and returns float32 in that frame's own number range (0..255 or 0..65535), so
    a 16-bit trail stays 16-bit. Never changes `im`. `rows=(y0, y1)` softens only
    those rows of the frame (reading the rows around them as the blur needs) and
    returns just that strip.

    SPEED (2026-11-19, measured on 20 MP: 1.1 s a frame became 0.17 s). The curve
    and boost are one table lookup (_smooth_lut), and the picture is cut into
    horizontal bands worked on by several threads at once (most of these steps
    cannot use more than one core on their own). With one band the result is the
    old one exactly; with several, a value can differ in the last digit of float
    arithmetic (at most about 1e-5 on a 0-255 scale). Timed as one wall-clock step
    under the permanent "smooth.*" timers (modules/step_timer)."""
    from modules import step_timer
    top = 65535 if im.dtype == np.uint16 else 255
    kernel = _smooth_kernel(radius)
    lut = _smooth_lut(top)
    y_lo, y_hi = (0, im.shape[0]) if rows is None else (int(rows[0]), int(rows[1]))
    H = y_hi - y_lo
    workers = smooth_threads() if workers is None else max(1, int(workers))
    pad = kernel.shape[0] // 2 + 1
    if bands is None:
        bands = max(1, min(workers, H // max(1, 4 * pad)))
    bands = max(1, int(bands))
    with step_timer.step("smooth.bands"):
        if bands == 1:
            return _smooth_band(im, y_lo, y_hi, kernel, lut, top)
        edges = (y_lo + np.linspace(0, H, bands + 1)).astype(int)
        result = np.empty((H,) + tuple(im.shape[1:]), np.float32)
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(workers, bands)) as ex:
            futs = [(int(edges[i]), ex.submit(_smooth_band, im, int(edges[i]),
                                              int(edges[i + 1]), kernel, lut, top))
                    for i in range(bands)]
            for y0, f in futs:
                part = f.result()
                result[y0 - y_lo:y0 - y_lo + part.shape[0]] = part
        return result


def _mean_of(frames):
    """Average of up to three float frames in ONE new array (no stacked copy)."""
    out = frames[0] + frames[1] if len(frames) > 1 else frames[0].copy()
    for f in frames[2:]:
        out += f
    if len(frames) > 1:
        out *= np.float32(1.0 / len(frames))
    return out


# ── GAP-FILLER (in-between frames for Smooth) ───────────────────────────────
# When the stars move further between two frames than the blur can bridge, each
# frame leaves its own faint bump along the trail (beads). Blur strength cannot fix
# that without thickening the trail, so Smooth makes IN-BETWEEN frames instead: for
# each pair of real frames the motion of every star is tracked on the full-size
# frames, and one to four extra frames are built from the earlier real frame,
# moved part of the way along that motion. They go through the same blur and the
# same three-frame averaging as real frames, one real step either side, so the look
# of the trail is the one that was picked; the gaps are simply closed.
# Approved on the Borrego Springs set (2026-11-23): 3.3 s per real frame on a
# 12-core Mac with full-size tracking; the tracking is the slow part.
GAPFILL_SKIP_BELOW = 0.6          # star step / blur radius at or below which no in-between frames are made
GAPFILL_TARGET_SPACING = 0.4      # wanted spacing of stars after filling, as a share of the blur radius
GAPFILL_MAX_BETWEEN = 4           # most in-between frames made per pair of real frames
GAPFILL_MARGIN = 128              # rows read beyond a strip so tracking and blur agree at its seams
GAPFILL_PROBE_PAIRS = 5           # frame pairs spread through the sequence that are measured first
_GAPFILL_GRIDS = {}


# Motion tracking is shared with Gap Fill (modules/gapfill.py), where it is explained.
from modules.gapfill import flow_gray as _flow_gray, pair_flow as _pair_flow  # noqa: E402


def _probe_star_step(dirpath, names):
    """How far the stars move between two real frames, in pixels: the typical
    motion of the stars in a few frame pairs spread through the sequence, measured
    on the sky half of the frame's middle band (cheap: about 0.4 s a pair). 0.0 when
    it cannot be measured (too few frames, no stars found)."""
    if len(names) < 3:
        return 0.0
    picks = sorted({int(round(f * (len(names) - 2))) for f in np.linspace(0.1, 0.9, GAPFILL_PROBE_PAIRS)})
    steps = []
    for i in picks:
        pair = []
        for nm in (names[i], names[i + 1]):
            p = os.path.join(dirpath, nm)
            im = _to_bgr(robust_imread(p, cv2.IMREAD_UNCHANGED)) if os.path.exists(p) else None
            if im is None:
                break
            pair.append(im)
        if len(pair) < 2 or pair[0].shape != pair[1].shape:
            continue
        h, w = pair[0].shape[:2]
        x0 = max(0, w // 2 - 800)
        a, b = (q[:int(h * 0.6), x0:x0 + 1600] for q in pair)
        D = _pair_flow(a, b)
        mag = np.hypot(D[..., 0], D[..., 1])
        sel = (_flow_gray(b) >= 90) & (mag > 0.5)
        if int(sel.sum()) >= 50:
            steps.append(float(np.median(mag[sel])))
    return float(np.median(steps)) if steps else 0.0


def gapfill_between_count(step_px, radius_px):
    """In-between frames to make per pair of real frames: none when the blur already
    bridges the gap (step at most GAPFILL_SKIP_BELOW of the radius), otherwise enough
    to bring the spacing down to GAPFILL_TARGET_SPACING of the radius, one to four."""
    if step_px <= 0 or radius_px <= 0 or step_px <= GAPFILL_SKIP_BELOW * radius_px:
        return 0
    n = int(np.ceil(step_px / (GAPFILL_TARGET_SPACING * radius_px))) - 1
    return int(min(max(n, 1), GAPFILL_MAX_BETWEEN))


def _between_frames(prev, flow, count, cap):
    """`count` frames between `prev` and the frame after it: `prev` moved q/(count+1)
    of the way along `flow`. A motion bigger than `cap` pixels (something that is not
    a star, or a failed track) is shortened to it, so a bad track cannot smear."""
    mag = np.hypot(flow[..., 0], flow[..., 1])
    if cap > 0 and float(mag.max()) > cap:
        scale = np.minimum(1.0, cap / np.maximum(mag, 1e-6)).astype(np.float32)
        flow = flow * scale[..., None]
    h, w = prev.shape[:2]
    grid = _GAPFILL_GRIDS.get((h, w))
    if grid is None:
        _GAPFILL_GRIDS.clear()
        grid = _GAPFILL_GRIDS[(h, w)] = np.meshgrid(np.arange(w, dtype=np.float32),
                                                    np.arange(h, dtype=np.float32))
    gx, gy = grid
    out = []
    for q in range(1, count + 1):
        t = q / float(count + 1)
        out.append(cv2.remap(prev, gx - t * flow[..., 0], gy - t * flow[..., 1],
                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    return out


def _smooth_stack_fullres(dirpath, names, radius, taper=0.0, comet_tail_frames=0,
                          fg=None, reference_width=None, gap_fill=True):
    """The smoothed stack (see _smooth_stack_rows), made in as few strips as the free
    memory allows: usually one (the whole frame at once, as before); on a computer
    that cannot hold a huge frame's working copies it is built strip by strip, each
    strip reading every frame again, and put together (see smooth_memory_plan)."""
    probe = None
    for nm in names:
        p = os.path.join(dirpath, nm)
        if os.path.exists(p):
            probe = _to_bgr(robust_imread(p, cv2.IMREAD_UNCHANGED))
            if probe is not None:
                break
    if probe is None:
        return None
    h, w = probe.shape[:2]
    bps = 2 if probe.dtype == np.uint16 else 1
    del probe
    # In-between frames (the gap-filler): measure how far the stars move between
    # frames; when that is more than the blur bridges, each pair gets extra frames.
    between, step_px = 0, 0.0
    if gap_fill and radius:
        from modules import step_timer
        eff = smooth_radius_for_width(radius, w, reference_width)
        with step_timer.step("smooth.probe"):
            step_px = _probe_star_step(dirpath, names)
        between = gapfill_between_count(step_px, eff)
        if between:
            print(f"  smoothing: the stars move {step_px:.1f} px between frames, more than the "
                  f"blur ({eff:.1f} px) bridges, so {between} in-between frame(s) are added "
                  f"per pair to keep the trails continuous. This takes longer.", flush=True)
        elif step_px > 0:
            print(f"  smoothing: the stars move {step_px:.1f} px between frames and the blur "
                  f"({eff:.1f} px) bridges that; no in-between frames needed.", flush=True)
    avail = _available_bytes()
    strips, whole = smooth_memory_plan(h, w, bps, fg is not None, avail, between)
    if strips <= 1:
        return _smooth_stack_rows(dirpath, names, radius, taper, comet_tail_frames,
                                  fg, reference_width, between=between, step_px=step_px)
    print(f"  smoothing: a {w} x {h} frame needs about {whole / 2 ** 30:.1f} GB at once "
          f"and about {(avail or 0) / 2 ** 30:.1f} GB is free, so the stack is built in "
          f"{strips} strips. It takes longer and the picture is the same.", flush=True)
    edges = np.linspace(0, h, strips + 1).astype(int)
    out = None
    for k in range(strips):
        part = _smooth_stack_rows(dirpath, names, radius, taper, comet_tail_frames, fg,
                                  reference_width, rows=(int(edges[k]), int(edges[k + 1])),
                                  pass_index=k, pass_count=strips,
                                  between=between, step_px=step_px)
        if part is None:
            return None
        if out is None:
            out = np.empty((h,) + tuple(part.shape[1:]), part.dtype)
        out[int(edges[k]):int(edges[k + 1])] = part
    return out


def _smooth_stack_rows(dirpath, names, radius, taper=0.0, comet_tail_frames=0,
                       fg=None, reference_width=None, rows=None, pass_index=0,
                       pass_count=1, between=0, step_px=0.0):
    """Lighten-max stack in which every frame is smoothed first (see above). Works
    with all three styles: plain, Fading Ends (`taper`, a fraction of the sequence)
    and Comet (`comet_tail_frames`). `names` arrives in capture order, reversed
    already for a reversed comet. `fg` is the ground mask (255 = ground) or None:
    the ground is put back from the same stack built WITHOUT smoothing, so rocks
    and trees stay sharp. Full depth is kept: 16-bit frames give a 16-bit stack.
    `reference_width`: when given, `radius` is scaled by the first frame's width
    against it (see SMOOTH_REFERENCE_WIDTH); None uses the radius as given.
    `between`: in-between frames made per pair of real frames (the gap-filler, see
    above); 0 = none, the stack is then exactly the plain three-frame one. `step_px`
    is the measured star step, used only to cap a bad motion track.
    Returns the stack, or None if no frame could be read."""
    from modules import step_timer
    n = len(names)
    P = int(between) + 1                      # sub-frames per real step
    keep = 2 * P + 1                          # smoothed sub-frames kept: one real step either side
    flow_cap = max(8.0, 3.0 * float(step_px))
    eff_radius = float(radius)
    ramp = taper_ramp_frames(n, taper) if taper else 0
    fade = 0.04 ** (1.0 / (max(int(comet_tail_frames), 1) * P)) if comet_tail_frames else None
    dtype = None
    top = 255.0
    B = None          # the smoothed stack
    A = None          # the same stack without smoothing, kept only to restore the ground
    buf = []          # the last `keep` smoothed sub-frames (three real frames when nothing is added between)
    prev_im = None    # the previous real frame, the source of the in-between frames
    used = 0
    missing, unreadable, resized = [], [], []
    full_shape = None         # the first frame's shape; every other frame is resized to it
    y_lo = y_hi = None        # the rows this pass makes (the whole frame unless `rows` is given)

    def _chunks():
        """Row ranges inside the stack, about 16 MB of float32 each: the stack is
        updated a chunk at a time so no second full-size array is needed."""
        hs = y_hi - y_lo
        ch = max(16, 4000000 // max(1, full_shape[1] * 3))
        return [(r0, min(hs, r0 + ch)) for r0 in range(0, hs, ch)]

    def _read(nm):
        p = os.path.join(dirpath, nm)
        if not os.path.exists(p):
            return nm, "missing"
        return nm, _to_bgr(robust_imread(p, cv2.IMREAD_UNCHANGED))

    def _add_sub(smx, mulx):
        """Put one smoothed (sub-)frame into the stack. The stack starts at the first
        FULL average: the first two frames would otherwise enter as a one- and a
        two-frame average, brighter than every later one (a bright dot at the start of
        each trail); they still count, inside the first full average. The average is
        over the last two real steps: every sub-frame in them, so three real frames
        when nothing is added in between (as always) and 2*(between+1)+1 sub-frames
        when it is. The same span, so the same brightness and softness, but sampled
        closely enough that no bump is left between frames (tested 2026-11-23: three
        frames a whole step apart, with in-between frames only at the same phase,
        left the beads in place)."""
        nonlocal B
        buf.append(smx)
        del buf[:-keep]
        with step_timer.step("smooth.average_stack"):
            if len(buf) >= keep:
                sel = list(buf)
            elif n < 3:
                sel = buf[-3:]
            else:
                return
            if B is None:
                B = _mean_of(sel)
                if mulx is not None:
                    B *= mulx
            else:
                if fade is not None:
                    B *= np.float32(fade)
                for r0, r1 in _chunks():
                    m = _mean_of([b[r0:r1] for b in sel])
                    if mulx is not None:
                        m *= mulx
                    np.maximum(B[r0:r1], m, out=B[r0:r1])

    # Read the NEXT frame while this one is smoothed: reading a big TIFF takes
    # about as long as the smoothing itself, and the two need different resources.
    from concurrent.futures import ThreadPoolExecutor
    reader = ThreadPoolExecutor(max_workers=1)
    pending = reader.submit(_read, names[0]) if names else None
    for i, nm in enumerate(names):
        with step_timer.step("smooth.read_wait"):
            _nm, im = pending.result()
        pending = reader.submit(_read, names[i + 1]) if i + 1 < n else None
        if isinstance(im, str):          # the file is not there
            missing.append(nm)
            continue
        if im is None:
            unreadable.append(nm)
            continue
        if dtype is None:
            dtype = im.dtype if im.dtype in (np.uint8, np.uint16) else np.dtype(np.uint8)
            top = 65535.0 if dtype == np.uint16 else 255.0
        if im.dtype != dtype:
            # 257 maps 255 exactly onto 65535, the cleaning engine's own convention.
            if dtype == np.uint16 and im.dtype == np.uint8:
                im = im.astype(np.uint16) * 257
            elif dtype == np.uint8 and im.dtype == np.uint16:
                im = (im >> 8).astype(np.uint8)
            else:
                im = np.clip(im, 0, top).astype(dtype)
        if full_shape is not None and im.shape != full_shape:
            im = cv2.resize(im, (full_shape[1], full_shape[0]), interpolation=cv2.INTER_AREA)
            resized.append(nm)
        if taper:
            w = taper_weight(i, n, ramp)
            mul = np.float32(w ** (1.0 / TAPER_GAMMA))
        else:
            mul = None
        if full_shape is None:
            full_shape = im.shape
            y_lo, y_hi = (0, im.shape[0]) if rows is None else (int(rows[0]), int(rows[1]))
            eff_radius = smooth_radius_for_width(radius, im.shape[1], reference_width)
            if reference_width and pass_index == 0:
                print(f"  smoothing radius {eff_radius:.1f} px for a frame {im.shape[1]} px wide",
                      flush=True)
        # In-between frames come first (they sit between the previous real frame and
        # this one), then the real frame itself, each through the same blur and stack.
        pushes = []
        if between and prev_im is not None:
            e0 = max(0, y_lo - GAPFILL_MARGIN)
            e1 = min(full_shape[0], y_hi + GAPFILL_MARGIN)
            with step_timer.step("smooth.flow"):
                D = _pair_flow(prev_im[e0:e1], im[e0:e1])
            with step_timer.step("smooth.between"):
                mids = _between_frames(prev_im[e0:e1], D, between, flow_cap)
                del D
                for q, mid in enumerate(mids, 1):
                    smq = smooth_frame(mid, eff_radius, rows=(y_lo - e0, y_hi - e0))
                    mq = None
                    if taper:
                        mq = np.float32(taper_weight(i - 1 + q / float(P), n, ramp) ** (1.0 / TAPER_GAMMA))
                    pushes.append((smq, mq))
                del mids
        pushes.append((smooth_frame(im, eff_radius, rows=(y_lo, y_hi)), mul))
        for smx, mulx in pushes:
            _add_sub(smx, mulx)
        pushes = None
        if fg is not None:
            with step_timer.step("smooth.average_stack"):
                if A is None:
                    A = im[y_lo:y_hi].astype(np.float32)
                    if mul is not None:
                        A *= mul
                else:
                    if fade is not None:
                        A *= np.float32(fade ** P)       # one real step of fade
                    for r0, r1 in _chunks():
                        fa = im[y_lo + r0:y_lo + r1].astype(np.float32)
                        if mul is not None:
                            fa *= mul
                        np.maximum(A[r0:r1], fa, out=A[r0:r1])
        prev_im = im if between else None
        used += 1
        print(f"  smooth star trail: {pass_index * n + i + 1}/{n * pass_count}", flush=True)
    reader.shutdown(wait=True)
    if B is None and buf:     # fewer than three frames could be read
        B = _mean_of(buf[-3:])
    buf = None            # the last smoothed frames are no longer needed
    if B is None:
        return None
    if pass_index == pass_count - 1:
        print(f"  smooth star trail: stacked {used} of {n} frames "
              f"(smoothing {int(radius)}, radius {eff_radius:.1f} px)", flush=True)
    dropped = missing + unreadable
    _LEFT_OUT.update(dropped)
    if dropped and pass_index == 0:
        print("  " + "!" * 60, flush=True)
        print(f"  WARNING [smooth star trail]: {len(dropped)} frame(s) NOT stacked "
              f"({len(missing)} missing, {len(unreadable)} unreadable) -- the "
              f"stack is INCOMPLETE.", flush=True)
        print(f"    skipped: {', '.join(dropped[:20])}"
              + (f" ... (+{len(dropped) - 20} more)" if len(dropped) > 20 else ""),
              flush=True)
        print("  " + "!" * 60, flush=True)
    if fg is not None and A is not None:
        g = fg
        if g.shape[:2] != full_shape[:2]:
            g = cv2.resize(g, (full_shape[1], full_shape[0]), interpolation=cv2.INTER_NEAREST)
        g = g[y_lo:y_hi] > 127
        B[g] = A[g]
    # Truncate, exactly as the plain, Fading Ends and Comet stackers do, so the ground
    # restored above matches what those styles give today, to the last level. A chunk
    # at a time, so the clipped copy is never a whole extra frame.
    out = np.empty(B.shape, dtype)
    for r0, r1 in _chunks():
        out[r0:r1] = np.clip(B[r0:r1], 0, top).astype(dtype)
    # Where the time went, from the permanent timers (never lost in a scratch script).
    snap = step_timer.snapshot()["steps"]
    parts = [(k, v) for k, v in snap.items() if k.startswith("smooth.")]
    if parts and used and pass_index == pass_count - 1:
        print("  smoothing time per frame: " + ", ".join(
            f"{k.split('.', 1)[1]} {v[1] / used:.2f}s"
            for k, v in sorted(parts, key=lambda kv: -kv[1][1])), flush=True)
    return out


def _dots_read(path):
    """The speck stage's frame reader, timed and counted under "dots.read" (seconds
    summed over every thread that reads, so it can exceed the wall-clock time)."""
    from modules import step_timer
    t0 = time.perf_counter()
    try:
        return robust_imread(path, cv2.IMREAD_COLOR)
    finally:
        step_timer.add("dots.read", time.perf_counter() - t0)


def _print_hotpix_times(n_frames):
    """Where the hot-pixel phase went, from the permanent timers, for the Star Log:
    wall-clock seconds for each step and how many times each frame was read. Observes
    only; changes nothing. (Not a slash or a count-of line, so the progress bar's
    parser ignores it.)"""
    from modules import step_timer
    snap = step_timer.snapshot()["steps"]
    wall = [("dots.blob_candidates", "listing dots"), ("dots.sky_motion", "measuring sky motion"),
            ("dots.scan", "scanning for specks"), ("dots.judge", "judging dots"),
            ("dots.map_chromatic", "  of which coloured-dot map"), ("dots.map_white", "  white-dot map"),
            ("dots.persistence", "  persistence check"),
            ("dots.fill", "filling specks"), ("dots.self_check", "self-check"),
            ("flashes.find", "finding flashes"), ("flashes.repair", "repairing flashes"),
            ("ground.find", "checking the ground"), ("ground.repair", "repairing the ground")]
    parts = [f"{label} {snap[k][1]:.0f}s" for k, label in wall if k in snap]
    if parts:
        print("  hot-pixel time by step: " + ", ".join(parts), flush=True)
    reads = {k: snap[k] for k in ("dots.read", "flashes.read") if k in snap}
    if reads and n_frames:
        print("  frame reads per frame (and seconds summed over threads): " + ", ".join(
            f"{k.split('.')[0]} {v[0] / n_frames:.1f} ({v[1]:.0f}s)" for k, v in reads.items()),
            flush=True)


def _make_star_trail(cleaned_dir, out_path=None, stack=None, comet_tail=0,
                    thicken_px=0, remove_hotpix=False, reverse=False,
                    match_cleaned=None, out_format="jpg",
                    trim_start=0, trim_end=0, brightness_stops=0.0, taper=0.0,
                    smooth_px=0, workspace_from=None):
    """OUTPUT 1 — the quick-and-dirty full-resolution STAR TRAIL (`--star-trail`).

    `smooth_px`: Trail Smoothing, 0 (off) to 5. Every frame is softened with a round
    blur of that radius before stacking, so a trail becomes one continuous soft line
    (see smooth_frame). Works with plain, Fading Ends and Comet. It re-reads every
    frame, like those two styles do, and costs about 0.25 s a frame on 20 MP JPEGs
    (it was 1.2 s before the lookup-table / bands / threads speed-up).

    `trim_start` / `trim_end`: extra frames to leave out of the front / back of the
    sequence, on top of the automatic first-3-and-last-3 skip (the Star Trail tab's
    Frame Range slider). 0 = use every frame. Only applies when this function does
    the stacking itself; a `stack` handed in by the in-run stacker is saved as is.

    `brightness_stops`: midtone curve for the finished trail, -2 (darker sky, bright
    trails stay bright) to +2 (lifted midtones); black and white stay put. 0 = as
    stacked. Applied last, after thickening and before the depth is chosen, so 16-bit
    files keep their full precision. The Star Trail tab's Brightness slider.

    `stack`: optional pre-built full-resolution lighten-max stack from the in-run
    incremental stacker. When given, the cleaned folder is NOT re-read -- the stack
    is saved straight out. When None (the CLI path) the folder is stacked here.

    `out_format`: the format the finished trail should be SAVED AS ("jpg", "tif8",
    "tif16"). At the end of a run that is whatever the frames were cleaned to, so
    a 16-bit clean yields a 16-bit trail with nothing thrown away. From the Star
    Trail window it is whatever the user picked, which may be LOWER than the
    frames hold -- a JPEG to post, or an 8-bit TIFF to keep the file manageable.
    It is never higher: 8-bit frames cannot fill a 16-bit file with anything real.

    IT MATTERS EVEN WHEN out_path IS GIVEN. It names the file only when out_path
    is absent, but it always decides the DEPTH, because a file extension cannot
    tell an 8-bit TIFF from a 16-bit one. Callers that pass an explicit .tif path
    and forget this argument get the default, "jpg", and their 16-bit trail is
    quietly flattened -- which is exactly what happened to the end-of-run trail on
    2026-08-30 until finalize() was made to pass the run's format through.

    A lighten/maximum stack of the CLEANED frames (trails already removed) written
    as a JPG. This is NOT a comet-mode / gap-filled StarStaX stack -- just the
    brightest pixel per location across the cleaned sequence: fast, full-res, and
    good enough to share. Saved as cleaned_star_trail.jpg.

    STANDALONE: call make_star_trail(cleaned_dir, out_path) from anywhere, or run
        python3 make_share_clip.py --star-trail --cleaned "<cleaned folder>" [--out <file.jpg>]
    """
    _t_stack = time.time()
    names = None   # set by the stacking branch below; reused by the hot-pixel re-stack
    _taper_on = bool(taper) and float(taper) > 0
    _smooth = max(0, min(int(smooth_px or 0), SMOOTH_MAX_RADIUS))
    if _smooth > 0:
        # Smoothing has to touch every frame before stacking, so it cannot reuse the
        # stack the run already built: rebuild from the frames in capture order.
        if not os.path.isdir(cleaned_dir):
            raise SystemExit(f"cleaned folder not found: {cleaned_dir}")
        names = (_list_frames_matched(cleaned_dir, match_cleaned)
                 if match_cleaned else _list_frames(cleaned_dir))
        if not names:
            raise SystemExit(f"no cleaned frames found in {cleaned_dir}")
        names = _apply_trim(names, trim_start, trim_end)
        _is_comet = (not _taper_on) and bool(comet_tail) and float(comet_tail) > 0
        if _is_comet and reverse:
            names = names[::-1]
            print("  comet: processing frames in reverse order", flush=True)
        _tail_frames = (max(1, int(round(float(comet_tail) * len(names))))
                        if _is_comet else 0)
        # The ground mask keeps the foreground sharp, found the same way thickening
        # finds it. Without one the whole frame is smoothed.
        _fg_s = None
        try:
            from modules.workspace import find_workspace
            # Its own import name: later branches of this function import
            # robust_imread locally, which makes the bare name unusable up here.
            from modules.io_safe import robust_imread as _read_mask
            _ws_s = find_workspace(workspace_from or cleaned_dir)
            if _ws_s:
                _fgp_s = os.path.join(_ws_s, "foreground_mask.png")
                if os.path.isfile(_fgp_s):
                    _fg_s = _read_mask(_fgp_s, cv2.IMREAD_GRAYSCALE)
        except Exception:
            _fg_s = None
        print(f"{len(names)} frames -> smoothed star trail (smoothing {_smooth}"
              + ("" if _fg_s is not None else ", no foreground mask: whole frame smoothed")
              + ")", flush=True)
        stack = _smooth_stack_fullres(cleaned_dir, names, _smooth,
                                      taper=float(taper) if _taper_on else 0.0,
                                      comet_tail_frames=_tail_frames, fg=_fg_s,
                                      reference_width=SMOOTH_REFERENCE_WIDTH)
        if stack is None:
            raise SystemExit(f"smoothed stacking failed (cleaned dir = {cleaned_dir})")
    elif _taper_on or (comet_tail and float(comet_tail) > 0):
        # Tapered Ends (taper = fraction of the sequence at each end) and Comet mode
        # are both order-dependent, so neither can reuse the order-independent
        # lighten-max stack the run already built. Rebuild from the cleaned folder
        # in true capture order instead. comet_tail is a FRACTION of the sequence
        # (0.5/0.75/1.0), so the tail scales to the frame count.
        if not os.path.isdir(cleaned_dir):
            raise SystemExit(f"cleaned folder not found: {cleaned_dir}")
        names = (_list_frames_matched(cleaned_dir, match_cleaned)
                 if match_cleaned else _list_frames(cleaned_dir))
        if not names:
            raise SystemExit(f"no cleaned frames found in {cleaned_dir}")
        names = _apply_trim(names, trim_start, trim_end)   # before reverse: trim = capture order
        if _taper_on:
            stack = _taper_stack_fullres(cleaned_dir, names, float(taper))
            if stack is None:
                raise SystemExit(f"tapered stacking failed (cleaned dir = {cleaned_dir})")
        else:
            if reverse:
                names = names[::-1]      # flip which end of each comet tail fades
                print("  comet: processing frames in reverse order", flush=True)
            tail_frames = max(1, int(round(float(comet_tail) * len(names))))
            stack = _comet_stack_fullres(cleaned_dir, names, tail_frames)
            if stack is None:
                raise SystemExit(f"comet stacking failed (cleaned dir = {cleaned_dir})")
    elif stack is None:
        if not os.path.isdir(cleaned_dir):
            raise SystemExit(f"cleaned folder not found: {cleaned_dir}")
        names = (_list_frames_matched(cleaned_dir, match_cleaned)
                 if match_cleaned else _list_frames(cleaned_dir))
        if not names:
            raise SystemExit(f"no cleaned frames found in {cleaned_dir}")
        names = _apply_trim(names, trim_start, trim_end)
        print(f"{len(names)} frames (first {SKIP_FIRST} and last {SKIP_LAST} "
              f"skipped) -> full-res lighten-max star trail", flush=True)
        stack = _stack_fullres(cleaned_dir, names, "star trail")
        if stack is None:
            raise SystemExit(f"stacking failed (cleaned dir = {cleaned_dir})")
    print(f"  stack phase: {time.time() - _t_stack:.0f}s", flush=True)

    # Opt-in sky-speck removal (--remove-hotpix): finds hot pixels, cosmic rays,
    # and Bayer defects by reading the frames -- once, judging them 20 at a time --
    # then paints them out on the finished stack (2026-08-09; it used to re-read
    # AND re-stack every frame, which left holes darker than the sky; the whole
    # story is in modules/sky_dots.py). This is what
    # the Star Trail window's checkbox triggers; it supersedes the light per-map
    # cleanup below. If the foreground guard trips (specks clumped into an
    # unmasked landscape) it prints HOTPIX_SKIPPED and keeps the plain trail.
    if remove_hotpix:
        try:
            from modules.workspace import find_workspace
            from modules.io_safe import robust_imread
            from modules.sky_dots import remove_specks, SkyDotsBail
            # Keep the comet order the stack was built with; only list here if the
            # stack was handed in (in-run stacker) and names was never set.
            if not names:
                names = _list_frames(cleaned_dir)
            fg = None
            run_map = None
            ws = find_workspace(workspace_from or cleaned_dir)
            if ws:
                fgp = os.path.join(ws, "foreground_mask.png")
                if os.path.isfile(fgp):
                    fg = robust_imread(fgp, cv2.IMREAD_GRAYSCALE)
                # The clean itself wrote this, one batch at a time: the record of
                # where THIS camera's stuck pixels are. Far better evidence than
                # anything recoverable from the finished stack, and free.
                hmp = os.path.join(ws, "hot_pixel_map.png")
                if os.path.isfile(hmp):
                    run_map = robust_imread(hmp, cv2.IMREAD_GRAYSCALE)
            try:
                _t_hp = time.time()
                stack = remove_specks(cleaned_dir, names, stack, fg, _dots_read,
                                      comet_tail=comet_tail, run_map=run_map)
                print(f"  hot-pixel phase: {time.time() - _t_hp:.0f}s", flush=True)
                # The flash finder (modules/flash_repair.py): single-frame flashes and blinking
                # sensor defects in the sky, coloured specks on the ground. It never raises and
                # prints its own plain-English summary for the Star Log.
                try:
                    from modules.flash_repair import run_on_folder
                    _t_ff = time.time()
                    stack = run_on_folder(cleaned_dir, names, stack, fg,
                                          lambda p: robust_imread(p, cv2.IMREAD_COLOR))
                    print(f"  flash finder: {time.time() - _t_ff:.0f}s", flush=True)
                    print(f"  hot-pixel phase: {time.time() - _t_hp:.0f}s", flush=True)
                    _print_hotpix_times(len(names))
                except Exception as e:
                    print(f"  flash finder skipped ({type(e).__name__})", flush=True)
                    print("STC_WARN: The search for flashes and blinking dots didn't run.", flush=True)
            except SkyDotsBail as b:
                print(f"HOTPIX_SKIPPED: {b}", flush=True)
        except Exception as e:
            print(f"HOTPIX_SKIPPED: hot-pixel removal failed ({e}); kept the plain trail",
                  flush=True)

    # NOTE (2026-07-20, Bruce's call): the automatic sky stuck-pixel cleanup that
    # used to run here (the June #24 experiment, shipped v2.66) was REMOVED. It
    # depended on the run's hot_pixel_map.png, which the GUI deletes at run end,
    # so it almost never ran -- and when a stale map survived, it could smear real
    # scenery mistaken for defects (runs/green_smear_zone_cap_2026_07_20/). Sky
    # speck cleaning is the opt-in checkbox above (remove_hotpix); ground cleaning
    # happens per-frame during the run. content_aware_fill stays in
    # modules/hot_pixels.py for the planned cosmic-ray work.

    if thicken_px and int(thicken_px) > 0:
        print("thickening trails…", flush=True)   # phase marker for the progress bar
        _t_th = time.time()
        # Load the foreground mask (if painted) so thickening never fattens the ground.
        _fg = None
        try:
            from modules.workspace import find_workspace
            from modules.io_safe import robust_imread
            _ws = find_workspace(workspace_from or cleaned_dir)
            if _ws:
                _fgp = os.path.join(_ws, "foreground_mask.png")
                if os.path.isfile(_fgp):
                    _fg = robust_imread(_fgp, cv2.IMREAD_GRAYSCALE)
        except Exception:
            _fg = None
        stack = _thicken(stack, thicken_px, _fg)
        print(f"thickened star trails by {int(thicken_px)} px"
              + (" (foreground protected)" if _fg is not None else " (no foreground mask)"),
              flush=True)
        print(f"  thicken phase: {time.time() - _t_th:.0f}s", flush=True)

    if brightness_stops and float(brightness_stops) != 0.0:
        stack = apply_brightness(stack, brightness_stops)
        print(f"brightness curve {float(brightness_stops):+.1f}", flush=True)

    if out_path is None:
        out_path = os.path.join(cleaned_dir, "STC_cleaned_star_trail" + star_trail_ext(out_format))
    # ASKING FOR LESS IS ALLOWED. The depth used to be whatever the frames
    # happened to be, so somebody stacking 16-bit frames could not choose an
    # 8-bit file even when that was what they wanted -- the request was simply
    # ignored and they got 16-bit anyway. Going the other way is still refused
    # everywhere: no amount of scaling turns 8-bit frames into real 16-bit data.
    # >>8 is the same conversion the cleaning engine uses (_to_dtype).
    if str(out_format or "").lower() in ("jpg", "tif8") and stack.dtype == np.uint16:
        print(f"  saving as 8-bit ({out_format}) from 16-bit frames, as asked",
              flush=True)
        stack = (stack >> 8).astype(np.uint8)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    drop_stale_twin(out_path)
    ok = write_star_trail(out_path, stack)
    if not ok:
        raise SystemExit(f"could not write {out_path}")
    h, w = stack.shape[:2]
    print(f"wrote {out_path}  ({w}x{h} full-res lighten-max star trail)", flush=True)
    return out_path


# ════════════════════════════════════════════════════════════════════════════
# COMMAND-LINE ENTRY POINT — picks ONE output by flag. The app calls this same
# script (one process per requested output); a person can run it the same way.
#   --star-trail  -> make_star_trail   (needs --cleaned, or --original to derive it)
#   --red-map     -> make_red_trail_map (needs --original)
#   (no flag)     -> make_share_clip    (the video; needs --original)
# ════════════════════════════════════════════════════════════════════════════

def make_star_trail(cleaned_dir, out_path=None, stack=None, comet_tail=0,
                    thicken_px=0, remove_hotpix=False, reverse=False,
                    match_cleaned=None, out_format="jpg",
                    trim_start=0, trim_end=0, brightness_stops=0.0, taper=0.0,
                    smooth_px=0, gap_fill=False, save_frames_dir=None,
                    overwrite_frames=False, save_accumulation_dir=None,
                    protect_dirs=None):
    """make_star_trail with the Star Trail tab's frame options, which are independent:

    `gap_fill`: the star trail is stacked from gap-filled copies of the frames (the gaps
    between the stars closed, see modules/gapfill.py), so the trails come out solid.
    `save_frames_dir`: the frames are also saved into that folder, as made by the options
    above (gap-filled when `gap_fill` is on, otherwise plain copies). Hot-pixel removal
    works on the star trail picture only, not on the saved frames.

    With Gap Fill on and no folder, the gap-filled frames go into a scratch folder that is
    removed afterwards. The cleaned (or original) frames are never changed. A folder that
    already holds frames is refused unless `overwrite_frames` (the app asks first)."""
    # A saved mask that can't be read stops the build here, before anything is made or saved.
    from modules.workspace import find_workspace as _find_ws
    from modules.io_safe import read_mask as _read_mask_checked
    _ws_m = _find_ws(cleaned_dir)
    if _ws_m:
        _read_mask_checked(os.path.join(_ws_m, "foreground_mask.png"))
    if stack is not None or not (gap_fill or save_frames_dir or save_accumulation_dir):
        return _make_star_trail(cleaned_dir, out_path, stack, comet_tail, thicken_px,
                                remove_hotpix, reverse, match_cleaned, out_format,
                                trim_start, trim_end, brightness_stops, taper, smooth_px)
    import shutil
    import tempfile
    from modules.workspace import find_workspace
    if not os.path.isdir(cleaned_dir):
        raise SystemExit(f"cleaned folder not found: {cleaned_dir}")
    if out_path is None:
        out_path = os.path.join(cleaned_dir, "STC_cleaned_star_trail" + star_trail_ext(out_format))
    # Folders that hold the person's own photos (the frames being read, the originals, the
    # cleaned set) can never be a save folder, so a save can never replace them.
    guarded = [os.path.realpath(d) for d in [cleaned_dir, match_cleaned] + list(protect_dirs or [])
               if d]

    def _refuse_if_guarded(folder, what):
        if os.path.realpath(folder) in guarded:
            raise SystemExit(f"FRAMES_FOLDER_PROTECTED: {folder} ({what} cannot be the folder "
                             f"that holds your own photos)")

    if gap_fill and match_cleaned:
        raise SystemExit("GAP_FILL_NEEDS_CLEANED_FRAMES: Gap Fill works on the cleaned frames, "
                         "not on uncleaned originals")
    base = find_workspace(cleaned_dir) or cleaned_dir
    # The Frame Range: saved frames and the growing trail cover only the frames the slider says
    # it is using. None = no range set, every frame (as before).
    sel = frames_in_range(cleaned_dir, trim_start, trim_end)
    dest = None
    if save_frames_dir:
        dest = os.path.abspath(save_frames_dir)
        _refuse_if_guarded(dest, "the frames folder")
        if _frames_already_in(dest) and not overwrite_frames:
            raise SystemExit(f"FRAMES_FOLDER_NOT_EMPTY: {dest}")
    if save_accumulation_dir:
        acc_dir = os.path.abspath(save_accumulation_dir)
        _refuse_if_guarded(acc_dir, "the growing-trail folder")
        if _frames_already_in(acc_dir) and not overwrite_frames:
            raise SystemExit(f"FRAMES_FOLDER_NOT_EMPTY: {acc_dir}")
    scratch = stack_scratch = gf_scratch = None
    # Saved frames carry the look (Comet, Fading Ends, Smoothing, Brightness), so a lighten stack
    # of them anywhere gives the finished trail. The star trail itself is still built from the
    # unchanged frames, so the look is never applied twice.
    bake = bool(save_frames_dir) and look_is_active(comet_tail, taper, smooth_px, brightness_stops)
    _fg_arr = None
    if bake:
        try:
            _wsb = find_workspace(cleaned_dir)
            if _wsb and os.path.isfile(os.path.join(_wsb, "foreground_mask.png")):
                from modules.io_safe import robust_imread as _rdb
                _fg_arr = _rdb(os.path.join(_wsb, "foreground_mask.png"), cv2.IMREAD_GRAYSCALE)
        except Exception:
            _fg_arr = None
    try:
        # Gap Fill with no folder to save into works in a folder of its own, made fresh with
        # a unique name (so nothing of the person's can ever share it) and removed after.
        if gap_fill and dest is None:
            dest = scratch = tempfile.mkdtemp(prefix="gapfill_scratch_", dir=base)
        t0 = time.time()
        expected = len(sel) if sel is not None else len(_all_frames(cleaned_dir))
        if gap_fill:
            fg = None
            ws = find_workspace(cleaned_dir)
            if ws and os.path.isfile(os.path.join(ws, "foreground_mask.png")):
                fg = os.path.join(ws, "foreground_mask.png")
            _gf_out = dest
            if bake:
                _gf_out = gf_scratch = tempfile.mkdtemp(prefix="gapfill_scratch_", dir=base)
            saved = make_gapfilled_frames(cleaned_dir, _gf_out, fg, names=sel)
            print(f"  gap fill phase: {time.time() - t0:.0f}s", flush=True)
            if bake:
                _bn = sel if sel is not None else _all_frames(cleaned_dir)
                _bn = [x for x in _bn if os.path.isfile(os.path.join(_gf_out, x))]
                saved = bake_frames(_gf_out, _bn, dest, comet_tail, taper, smooth_px,
                                    brightness_stops, _fg_arr, reverse)
            stack_dir, match = _gf_out, None
        elif save_frames_dir:
            if bake:
                _bn = sel if sel is not None else _all_frames(cleaned_dir)
                saved = bake_frames(cleaned_dir, _bn, dest, comet_tail, taper, smooth_px,
                                    brightness_stops, _fg_arr, reverse)
            else:
                saved = save_plain_frames(cleaned_dir, dest, names=sel)
            stack_dir, match = cleaned_dir, match_cleaned
        else:
            saved, stack_dir, match = expected, cleaned_dir, match_cleaned
        if gap_fill or save_frames_dir:
            _report_saved(saved, expected, "frames")
            if not save_frames_dir and saved < expected:
                print(f"STC_WARN: Gap Fill left out {expected - saved} of {expected} photos.",
                      flush=True)
            if stack_dir == dest:
                # A folder that held frames from an earlier run must not leak into this
                # star trail: stack only the frames just written.
                wrote = [n for n in (sel if sel is not None else _all_frames(cleaned_dir))
                         if os.path.isfile(os.path.join(dest, n))]
                if len(_all_frames(dest)) != len(wrote):
                    stack_scratch = tempfile.mkdtemp(prefix="stack_scratch_", dir=base)
                    for n in wrote:
                        try:
                            os.symlink(os.path.join(dest, n), os.path.join(stack_scratch, n))
                        except OSError:
                            shutil.copy2(os.path.join(dest, n), os.path.join(stack_scratch, n))
                    stack_dir = stack_scratch
        if save_accumulation_dir:
            _fg_acc = None
            try:
                from modules.io_safe import robust_imread as _rd
                _ws_a = find_workspace(cleaned_dir)
                if _ws_a and os.path.isfile(os.path.join(_ws_a, "foreground_mask.png")):
                    _fg_acc = _rd(os.path.join(_ws_a, "foreground_mask.png"), cv2.IMREAD_GRAYSCALE)
            except Exception:
                _fg_acc = None
            done = save_accumulation(stack_dir, acc_dir, comet_tail=comet_tail, taper=taper,
                                     thicken_px=thicken_px, brightness_stops=brightness_stops,
                                     fg=_fg_acc, names=sel)
            _report_saved(done, len(_all_frames(stack_dir)), "growing-trail pictures")
        # The saved frames are already cut to the Frame Range, so the star trail must not
        # cut it a second time.
        _cut = sel is not None and stack_dir != cleaned_dir
        return _make_star_trail(stack_dir, out_path, None, comet_tail, thicken_px,
                                remove_hotpix, reverse, match, out_format,
                                0 if _cut else trim_start, 0 if _cut else trim_end,
                                brightness_stops, taper, smooth_px,
                                workspace_from=cleaned_dir)
    finally:
        for _d in (scratch, stack_scratch, gf_scratch):
            if _d:
                shutil.rmtree(_d, ignore_errors=True)


# Photos a build had to leave out (missing or unreadable), gathered from every pass so the
# person gets one count at the end.
_LEFT_OUT = set()


def _print_left_out():
    """The one line the window shows when photos were left out of what it just made."""
    n = len(_LEFT_OUT)
    if n:
        what = "1 photo couldn't be read and was" if n == 1 else f"{n} photos couldn't be read and were"
        print(f"STC_WARN: {what} left out.", flush=True)


def _report_saved(done, expected, what):
    """Say plainly when frames could not be saved, instead of letting the run look fine."""
    if expected and done == 0:
        print(f"STC_ERROR: None of the {what} could be saved. Check that the folder can be "
              f"written to.", flush=True)
        raise SystemExit(f"FRAMES_NOT_SAVED: none of the {expected} {what} could be saved "
                         f"(is the folder writable, and are these photo types supported?)")
    if done < expected:
        print(f"FRAMES_PARTIAL: only {done} of {expected} {what} could be saved", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Make a shareable before/after star-trail MP4, Red Trail Map, or full-res cleaned star trail.")
    ap.add_argument("--gap-fill", action="store_true",
                    help="star trail from gap-filled frames (the gaps between stars closed)")
    ap.add_argument("--save-frames", default=None, metavar="DIR",
                    help="also save the frames (gap-filled when --gap-fill) into DIR")
    ap.add_argument("--save-accumulation", default=None, metavar="DIR",
                    help="save the growing trail (frames 1 to N stacked, one picture per frame) into DIR")
    ap.add_argument("--protect", action="append", default=[], metavar="DIR",
                    help="a folder of the person's own photos that may never be a save folder (repeatable)")
    ap.add_argument("--overwrite-frames", action="store_true",
                    help="allow --save-frames into a folder that already holds frames")
    ap.add_argument("--original", default=None, help="folder of original frames (video / red map)")
    ap.add_argument("--cleaned", default=None, help="cleaned frames (default: <original>/cleaned)")
    ap.add_argument("--out", default=None, help="output file (default depends on mode)")
    ap.add_argument("--red-map", action="store_true",
                    help="make the Red Trail Map image instead of the wipe video")
    ap.add_argument("--star-trail", action="store_true",
                    help="make the full-res cleaned star trail (lighten-max of the cleaned frames)")
    ap.add_argument("--comet-tail", type=float, default=0.0,
                    help="star trail: comet tail length as a FRACTION of the sequence "
                         "(e.g. 0.5/0.75/1.0; 0 = plain trail)")
    ap.add_argument("--taper", type=float, default=0.0,
                    help="star trail: Tapered Ends -- trails fade in and out over this "
                         "FRACTION of the sequence at each end (e.g. 0.1/0.2/0.3; "
                         "0 = off). The middle stays at full brightness")
    ap.add_argument("--smooth", type=int, default=0, choices=range(0, SMOOTH_MAX_RADIUS + 1),
                    help="star trail: Trail Smoothing -- soften every frame with a round blur "
                         "of this radius (1 to 5; 3 is the picked look) so the trails become "
                         "continuous soft lines. 0 = off. Slow: re-reads and blurs every frame")
    ap.add_argument("--thicken", type=int, default=0,
                    help="star trail: widen the trails by this many pixels (0 = leave as shot)")
    ap.add_argument("--brightness", type=float, default=0.0,
                    help="star trail: midtone brightness curve, -2 (darker) to +2 (lighter); "
                         "black and white stay put (0 = as stacked)")
    ap.add_argument("--remove-hotpix", action="store_true",
                    help="star trail: remove sky hot pixels / colored specks (re-reads every frame)")
    ap.add_argument("--out-format", default="jpg", choices=["jpg", "tif8", "tif16"],
                    help="star trail: what to SAVE it as. Decides the depth, not just "
                         "the extension, so pass it even with --out. May be lower than "
                         "the frames hold (16-bit frames -> a JPEG is fine); it is never "
                         "raised, since 8-bit frames cannot fill 16 bits with real data")
    ap.add_argument("--trim-start", type=int, default=0,
                    help="star trail: leave out this many MORE frames from the start, "
                         "on top of the automatic first-3 skip (never fewer than "
                         f"{MIN_FRAMES_SHOWN} frames remain)")
    ap.add_argument("--trim-end", type=int, default=0,
                    help="star trail: leave out this many MORE frames from the end, "
                         "on top of the automatic last-3 skip")
    ap.add_argument("--reverse", action="store_true",
                    help="star trail (comet only): process frames in reverse order to flip the tail direction")
    ap.add_argument("--match-cleaned", default=None,
                    help="star trail from ORIGINAL frames: match the shot list to this "
                         "cleaned folder (same shots, same test-shot skip, one file per "
                         "shot even when RAW+JPG twins exist)")
    ap.add_argument("--masks-dir", default=None,
                    help="folder of <stem>_polys.json detections (red map; default: resolved)")
    ap.add_argument("--foreground", default=None,
                    help="foreground mask PNG to exclude from the red map (default: resolved)")
    ap.add_argument("--prebuilt-before", default=None,
                    help="pre-built BEFORE canvas stack PNG (video; skips re-stacking the originals)")
    ap.add_argument("--prebuilt-after", default=None,
                    help="pre-built AFTER canvas stack PNG (video; skips re-stacking the cleaned frames)")
    args = ap.parse_args()
    if args.star_trail:
        st_cleaned = args.cleaned or (os.path.join(args.original, "cleaned") if args.original else None)
        if not st_cleaned:
            ap.error("--star-trail needs --cleaned (or --original to default to <original>/cleaned)")
        from modules.io_safe import MaskUnreadable
        try:
            make_star_trail(st_cleaned, args.out, out_format=args.out_format,
                            comet_tail=args.comet_tail, taper=args.taper,
                            match_cleaned=args.match_cleaned,
                            thicken_px=args.thicken, smooth_px=args.smooth,
                            remove_hotpix=args.remove_hotpix,
                            gap_fill=args.gap_fill, save_frames_dir=args.save_frames,
                            overwrite_frames=args.overwrite_frames,
                            save_accumulation_dir=args.save_accumulation,
                            protect_dirs=args.protect,
                            reverse=args.reverse,
                            trim_start=args.trim_start, trim_end=args.trim_end,
                            brightness_stops=args.brightness)
        except MaskUnreadable as e:
            print(f"STC_ERROR: {e}", flush=True)
            raise SystemExit(2)
        _print_left_out()
    elif args.red_map:
        if not args.original:
            ap.error("--red-map needs --original")
        make_red_trail_map(args.original, args.out, args.masks_dir, args.foreground)
    else:
        if not args.original:
            ap.error("the wipe video needs --original")
        pb = pa = None
        if args.prebuilt_before and args.prebuilt_after:
            pb = robust_imread(args.prebuilt_before, cv2.IMREAD_COLOR)
            pa = robust_imread(args.prebuilt_after, cv2.IMREAD_COLOR)
            if pb is None or pa is None:
                ap.error("could not read the pre-built stack PNGs")
        make_share_clip(args.original, args.cleaned, args.out, before=pb, after=pa)
