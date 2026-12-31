"""
frame_list.py — single source of truth for listing the frames in a folder.

WHY THIS EXISTS
---------------
The GUI (star_trail_cleanr.py) and the worker (astro_clean_v5.py) each list the
photos in the input folder independently. The GUI counts them and splits them
into batches, handing the worker a starting frame number and a count. The worker
then re-lists the same folder and slices by those numbers. For the numbers to
mean the same thing on both sides, both MUST produce the identical frame list.

A folder can hold more than one file for the same frame: a JPG and a TIFF, or a
camera RAW alongside an in-camera JPG. We keep ONE per frame. The bug this module
fixes: that de-duplication used to happen inside the worker AFTER the GUI had
already counted files and planned batches, so the count was inflated by the
duplicate twins. Consequences were a final batch that collapsed below the
3-frame minimum (a hard crash) and seam frames that got cleaned twice. Removing
duplicates here, once, before any counting or slicing, on BOTH sides, keeps the
two in lockstep.

TWIN PREFERENCE (RAW vs JPG/TIFF)
---------------------------------
When a frame exists as both a RAW and a JPG/TIFF, the user picks which to process
(the GUI prompts once per folder, defaulting to RAW). That choice flows in as
`prefer_raw`. A frame that exists in ONLY one format is always kept regardless of
the preference, so nothing is ever dropped to zero.
"""

import os
import re

# The Frame Range slider (Star Trail and Timelapse tabs) lets a person cut frames
# off either end of the sequence, and never lets fewer than this many remain. The
# slider and both programs that act on it use THIS number, so it cannot drift.
MIN_FRAMES_SHOWN = 20


def apply_trim(names, trim_start=0, trim_end=0, hidden=0):
    """Cut `trim_start` frames off the front and `trim_end` off the back of an
    ordered frame list, and return what is left.

    The numbers are what the Frame Range slider shows, counted from the frames the
    person sees. `hidden` is how many frames the caller already dropped that the
    person is never told about (the star trail's automatic first-3-and-last-3
    skip is 6; the timelapse has none, so 0). They are added back when checking
    the floor, so the floor holds on the scale the person sees: what remains must
    still be at least MIN_FRAMES_SHOWN. If it would not be, the trim is IGNORED and
    said so out loud (no silent drops either way) -- a result built from a handful
    of frames is the one nobody asked for."""
    ts, te = max(0, int(trim_start or 0)), max(0, int(trim_end or 0))
    if not ts and not te:
        return names
    shown_after = len(names) + hidden - ts - te
    if shown_after < MIN_FRAMES_SHOWN:
        print(f"  WARNING: cutting {ts} from the start and {te} from the end would "
              f"leave only {max(shown_after, 0)} frames (the minimum is "
              f"{MIN_FRAMES_SHOWN}) -- using every frame instead.", flush=True)
        return names
    kept = names[ts:len(names) - te] if te else names[ts:]
    print(f"  frame range: cut {ts} from the start and {te} from the end "
          f"({len(kept)} of {len(names)} frames used)", flush=True)
    return kept


# Number-aware ("natural") ordering of frame paths. A plain text sort puts
# "10.jpg" right after "1.jpg" (and "2.jpg" all the way after "100.jpg"), which
# scrambles the capture order for folders whose filenames are NOT zero-padded --
# e.g. GoPro sets named 1.jpg ... 900.jpg. Scrambled order means the Star Bridge
# repair borrows from the wrong neighbor frames and the final stack is out of
# sequence. natural_key splits each path into text and number chunks and sorts
# the number chunks numerically, so 1, 2, ... 9, 10, 11 come out in true order.
# Zero-padded names (IMG_0001, 143A8819, LRT_00651) are UNAFFECTED -- their text
# order already equals their numeric order. re.split with a capturing group
# always alternates text/number chunks at fixed positions, so two paths compare
# text-to-text and int-to-int by position and never raise a type error.
_NUM_CHUNK_RE = re.compile(r"(\d+)")


def natural_key(path):
    """Sort key giving number-aware order for a file path (str or Path).
    Used for EVERY frame-list ordering so the GUI and worker stay in lockstep."""
    return [int(chunk) if chunk.isdigit() else chunk.lower()
            for chunk in _NUM_CHUNK_RE.split(str(path))]


# Extensions we treat as frames. Lower-case; callers compare case-insensitively.
# Camera RAW formats (libraw/rawpy coverage). A RAW is debayered to a 16-bit RGB
# array at load time in modules/io_safe.py; the detection/repair pipeline never
# sees a RAW file directly.
RAW_EXTS = {
    ".cr2", ".cr3", ".crw",          # Canon
    ".nef", ".nrw",                  # Nikon
    ".arw", ".srf", ".sr2",          # Sony
    ".raf",                          # Fujifilm
    ".dng",                          # Adobe / generic / DJI / Pixel
    ".orf",                          # Olympus / OM System
    ".rw2",                          # Panasonic
    ".pef",                          # Pentax
    ".srw",                          # Samsung
    ".raw", ".rwl",                  # Leica
    ".3fr", ".fff",                  # Hasselblad
    ".iiq",                          # Phase One
    ".mrw",                          # Minolta
    ".dcr", ".kdc",                  # Kodak
    ".mos",                          # Leaf
    ".erf",                          # Epson
    ".mef",                          # Mamiya
    ".gpr",                          # GoPro
}
_TIF_EXTS = {".tif", ".tiff"}
# .insp is an Insta360 photo: a plain JPEG (it starts with the JPEG marker and every
# JPEG reader opens it) with the camera's own data appended after the picture. So it
# ranks, and counts as 8-bit, exactly like a .jpg.
_JPG_EXTS = {".jpg", ".jpeg", ".insp"}
# Every extension the app accepts as a frame: JPG, Insta360 .insp, PNG, TIFF, plus all RAW
# formats above. Note PNG has no dedicated rank set of its own, so in twin
# de-duplication it is treated as a generic non-RAW "other" format.
IMAGE_EXTS = {".jpg", ".jpeg", ".insp", ".png", ".tif", ".tiff"} | RAW_EXTS

# Minimum frame size for trail detection. The detector tiles each frame into
# 640px windows; a frame whose shorter side is below this both detects poorly
# (trails are only a few pixels) and is below the tile size, which the tiler
# cannot form. Real camera frames are always far larger (thousands of px);
# only downsized web previews (e.g. 800x533) fall below this. The app blocks
# these up front with a clear message instead of producing junk or crashing.
MIN_FRAME_SHORT_SIDE = 1280


# TURBO saves its two pictures into the cleaned folder. They are finished pictures, never frames,
# so every reader of a photo folder skips them. Only the names TURBO itself makes are matched:
# _TURBO_<night>_<date>.jpg and _TURBO_REMOVED_<night>_<date>.jpg, numbered on a repeat, plus the
# names of earlier versions: <night>_TURBO_<date>.jpg (v3.32 to v3.36) and _REVERSE (v3.30, v3.31).
# A person's own photo with "turbo" in its name is kept.
_TURBO_NAME = re.compile(r"(^_TURBO_.+_\d{4}-\d{2}-\d{2}(_\d+)?(_REMOVED(_\d+)?)?"
                         r"|_TURBO((_REMOVED)?_\d{4}-\d{2}-\d{2}(_\d+)?|_REVERSE(_\d+)?)?)"
                         r"\.[Jj][Pp][Ee]?[Gg]$")


def is_turbo_picture(name):
    return _TURBO_NAME.search(os.path.basename(str(name))) is not None


def is_image_name(name):
    """True when a filename should be treated as one of the user's photos.

    THE EXTENSION IS NOT ENOUGH, and a real user lost a run to that (Jon B,
    2026-08-30). On a drive that cannot store extended attributes natively --
    exFAT, FAT, most network shares -- macOS writes a small hidden companion file
    beside each real file to hold them, named "._" plus the original name. It
    carries the SAME extension, so "._JBA7985.tif" looks exactly like a photo to
    any scan that only checks the ending, and the leading dot sorts it FIRST.

    His 399-frame sequence therefore listed as 798 photos, and the timelapse asked
    the first one for its dimensions, got nothing back, and died with
    "cannot unpack non-iterable NoneType object". The star trail survived only
    because it tolerates a frame it cannot read.

    The app helps create them: it writes a Finder comment onto every cleaned
    frame, which on such a drive has nowhere to live but a companion file. Copying
    from a Mac onto exFAT, or unpacking a Mac-made zip, does the same.

    Also skips any other dot-file, which is never a photo the user chose, and the
    "Icon\\r" file the Finder leaves in folders with a custom icon.

    Every folder scan in the app goes through this, so the rule lives in one place
    rather than being remembered separately by the cleaner, the star trail, and
    the timelapse -- which is how they came to disagree in the first place."""
    base = os.path.basename(str(name))
    if base.startswith("."):
        return False
    if base.startswith("Icon"):          # Finder's custom-icon file ("Icon\r")
        return False
    if is_turbo_picture(base):
        return False
    return os.path.splitext(base)[1].lower() in IMAGE_EXTS


def frame_too_small(width, height):
    """True if a frame is too small for reliable trail detection: its shorter
    side is under MIN_FRAME_SHORT_SIDE pixels."""
    return min(int(width), int(height)) < MIN_FRAME_SHORT_SIDE


def _stem_and_ext(path):
    """Return (stem, lowercased extension) for a str or Path, type-agnostic."""
    base = os.path.basename(str(path))
    stem, ext = os.path.splitext(base)
    return stem, ext.lower()


def is_raw(path):
    """True if a path's extension is a camera RAW format."""
    return _stem_and_ext(path)[1] in RAW_EXTS


def _format_rank(ext, prefer_raw):
    """Higher rank wins when two files share a frame stem.

    prefer_raw=True  -> RAW beats TIFF beats JPG beats anything else.
    prefer_raw=False -> TIFF beats JPG beats other; RAW ranks LAST so it is
                        only kept when it is the sole file for that frame.
    Ties (e.g. two TIFFs) are broken by sorted order in the caller (first kept).
    """
    if prefer_raw:
        if ext in RAW_EXTS:
            return 3
        if ext in _TIF_EXTS:
            return 2
        if ext in _JPG_EXTS:
            return 1
        return 0
    else:
        if ext in _TIF_EXTS:
            return 3
        if ext in _JPG_EXTS:
            return 2
        if ext in RAW_EXTS:
            return 0
        return 1


# One file type this dominant means the odd one out is not a frame (a finished star trail
# picture, a stack, a stray export). The cutoff is a rule of thumb for "the vast majority" (0.99): one stray TIFF among 99
# JPGs is dropped, while a small folder is never touched (3 JPGs and 1 TIFF is 75%).
ODD_TYPE_SHARE = 0.99


def _type_group(path):
    """JPG and JPEG are one type, TIF and TIFF are one type, every RAW is one type;
    anything else (PNG, HEIC...) is its own type."""
    ext = _stem_and_ext(path)[1]
    if ext in _JPG_EXTS:
        return "jpg"
    if ext in _TIF_EXTS:
        return "tif"
    if ext in RAW_EXTS:
        return "raw"
    return ext


def odd_type_split(paths, share=ODD_TYPE_SHARE):
    """(kept, odd): when one file type makes up `share` or more of `paths`, the files
    of any other type are `odd` and are left out. Otherwise nothing is odd. Order is
    kept. Counts one file per frame, so call it on a de-duplicated list."""
    paths = list(paths)
    counts = {}
    for p in paths:
        g = _type_group(p)
        counts[g] = counts.get(g, 0) + 1
    if len(counts) < 2:
        return paths, []
    main, n_main = max(counts.items(), key=lambda kv: kv[1])
    if n_main < share * len(paths):
        return paths, []
    return ([p for p in paths if _type_group(p) == main],
            [p for p in paths if _type_group(p) != main])


def dedupe_frames(paths, prefer_raw=True, drop_odd_type=True):
    """Keep one file per frame stem, honoring the RAW-vs-JPG/TIFF preference.

    Groups inputs by file stem (name without extension). When a stem has more
    than one file, the highest-ranked format wins (see _format_rank). A frame
    present in only one format is always kept, whatever the preference, so a
    RAW-only frame survives even when the user chose JPG/TIFF. Returns a new
    list, sorted, with the original path objects unchanged (strings stay
    strings, Paths stay Paths). Fully deterministic, so the same input always
    yields the same output, which is what lets the GUI and worker agree.
    """
    # Pre-sort the inputs so that, when two files of the SAME format share a
    # stem (e.g. two TIFFs), the first one in sorted order is the one kept --
    # higher-ranked formats still override later, but equal ranks never do
    # (the > comparison below is strict). This pre-sort is what makes the
    # tie-break deterministic and identical on the GUI and worker sides.
    chosen = {}
    for fp in sorted(paths, key=natural_key):
        stem, ext = _stem_and_ext(fp)
        if stem in chosen:
            _, prev_ext = _stem_and_ext(chosen[stem])
            # Replace the already-chosen file only if this one ranks STRICTLY
            # higher; equal-rank duplicates keep the earlier (sorted) one.
            if _format_rank(ext, prefer_raw) > _format_rank(prev_ext, prefer_raw):
                chosen[stem] = fp
        else:
            chosen[stem] = fp
    out = sorted(chosen.values(), key=natural_key)
    if drop_odd_type:
        # In ONE place, so the count, TURBO, DEEP CLEAN and the timelapse (the GUI and the
        # worker both come through here) always agree on which files are frames.
        out, odd = odd_type_split(out)
        if odd and out:
            # A frame whose twin in the main type exists keeps that twin (a TIFF of IMG_0007
            # that outranked its JPG must not take frame 7 out of the run with it).
            main = _type_group(out[0])
            twins = {}
            for fp in sorted(paths, key=natural_key):
                if _type_group(fp) == main:
                    twins.setdefault(_stem_and_ext(fp)[0], fp)
            out = sorted(out + [twins[_stem_and_ext(o)[0]] for o in odd
                                if _stem_and_ext(o)[0] in twins], key=natural_key)
    return out


def skipped_odd_type(folder, prefer_raw=True):
    """Base names of the files in `folder` that are left out because they are not the
    folder's main file type (see odd_type_split). For the Step 4 line, so a skip is
    always visible."""
    import glob
    frames = sorted(set(
        f for e in glob_patterns() for f in glob.glob(os.path.join(glob.escape(folder), e))
        if not is_turbo_picture(f)
    ), key=natural_key)
    frames = dedupe_frames(frames, prefer_raw=prefer_raw, drop_odd_type=False)
    return [os.path.basename(str(p)) for p in odd_type_split(frames)[1]]


def odd_type_notice(names):
    """One plain line about the files left out, or ''."""
    if not names:
        return ""
    shown = ", ".join(names[:ODD_MAX_NAMED])
    more = len(names) - ODD_MAX_NAMED
    if more > 0:
        shown += f" and {more} more"
    if len(names) == 1:
        return f"Will skip 1 file that is not the same type as the rest: {shown}"
    return f"Will skip {len(names)} files that are not the same type as the rest: {shown}"


def dedupe_jpg_tiff(paths):
    """Backwards-compatible alias. RAW wins, then TIFF, then JPG (the default
    preference). Kept so existing callers and tests keep working; new code
    should call dedupe_frames(paths, prefer_raw=...) directly."""
    return dedupe_frames(paths, prefer_raw=True)


def count_raw_twins(paths):
    """Count frame stems that exist as BOTH a RAW and a non-RAW (JPG/TIFF/PNG)
    file. This is what the GUI uses to decide whether to ask the user which
    format to process. Returns 0 when there are no such pairs."""
    # Build a map of frame stem -> set of extensions present for that frame.
    # Only recognized image extensions are counted; any other file is ignored.
    by_stem = {}
    for fp in paths:
        stem, ext = _stem_and_ext(fp)
        if ext in IMAGE_EXTS:
            by_stem.setdefault(stem, set()).add(ext)
    # A "twin" is a stem that has at least one RAW extension AND at least one
    # non-RAW extension (JPG/TIFF/PNG). Two RAWs of the same stem, or two JPGs,
    # do not count -- only mixed RAW/non-RAW pairs trigger the format prompt.
    n = 0
    for exts in by_stem.values():
        has_raw = any(e in RAW_EXTS for e in exts)
        has_other = any(e not in RAW_EXTS for e in exts)
        if has_raw and has_other:
            n += 1
    return n


def glob_patterns():
    """Return shell-glob patterns for every supported extension, both lower and
    upper case, for callers that scan a folder with glob.glob (case-sensitive on
    Linux). Keeps those callers in sync with IMAGE_EXTS automatically."""
    pats = []
    for e in sorted(IMAGE_EXTS):
        bare = e.lstrip(".")
        pats.append("*." + bare.lower())
        pats.append("*." + bare.upper())
    return pats


def gather_frames(folder):
    """List every image file in a folder, sorted, as a list of full path strings.

    Case-insensitive extension match. Does NOT de-duplicate — call
    dedupe_frames on the result when a unique-frame list is needed.
    """
    out = []
    for name in os.listdir(folder):
        # is_image_name, not a bare extension test: macOS companion files carry
        # the same extension as the photo they shadow. See is_image_name.
        if is_image_name(name):
            full = os.path.join(folder, name)
            if os.path.isfile(full):
                out.append(full)
    return sorted(out, key=natural_key)


def order_by_capture_time(paths, times):
    """Return `paths` reordered by true capture time when EVERY path has a
    timestamp in `times` (a dict path -> datetime or None); otherwise return
    `paths` unchanged (it is assumed already natural_key-sorted). This
    all-or-nothing rule per folder avoids mixing two ordering schemes. Ties
    (same-second frames) break by natural_key. Fixes filename orders that no
    longer match shooting order -- a camera file-number rollover (IMG_9999 ->
    IMG_0001 mid-shoot) or frames merged from two cards."""
    paths = list(paths)
    if not paths:
        return paths
    if any(times.get(p) is None for p in paths):
        return paths
    return sorted(paths, key=lambda p: (times[p], natural_key(p)))


def ordered_frame_list(folder, prefer_raw=True):
    """The frames of `folder` in the exact order a run will use them: every image,
    number-aware filename order, one file per frame (twins removed), then true
    capture-time order when every frame carries a timestamp.

    This is what the Step 4 Frame Range bar and the mask editor use, so that
    "cut 1 from the start" means the same frame on screen as it does inside the
    run. It repeats the first steps of the run's own frame listing (CleanerWorker
    in star_trail_cleanr.py) on purpose: that code is order-sensitive and guarded
    by tests, so it is left alone. Reading capture times takes a second or two on
    a big folder, so callers run this off the screen thread."""
    return ordered_frame_list_and_gaps(folder, prefer_raw=prefer_raw)[0]


# A pause in the shoot (battery swap, card swap, stopped to reframe) breaks every
# star trail at that spot, and the cleaning step cannot repair a trail that was
# never shot. A gap counts as unusual when it is this many times the typical gap
# between neighbouring frames, and never when it is shorter than the floor.
# Starting guesses, to be tuned on real sets.
GAP_FACTOR = 3.0
GAP_FLOOR_SECONDS = 30.0
GAP_MIN_FRAMES = 4          # fewer frames than this has no "typical" gap
GAP_MAX_REPORTED = 3        # the biggest few are shown, never a wall of them


def find_time_gaps(frames, times, limit=GAP_MAX_REPORTED):
    """Unusually long pauses between neighbouring frames, for a warning at load.

    `frames` is the run's ordered list and `times` a dict path -> datetime or
    None (the shutter time). Returns a list of (position, seconds, typical),
    `position` being the 0-based index of the frame BEFORE the pause. At most
    `limit`, the longest ones, listed in shooting order; limit=None returns them
    all (Step 4 does that, so it can drop the skipped ones before it cuts the list).

    Silent (returns []) when it cannot judge: any frame without a shutter time,
    too few frames, or no positive gaps to take a typical value from. It only
    reads; it never reorders or drops a frame."""
    frames = list(frames)
    if len(frames) < GAP_MIN_FRAMES:
        return []
    stamps = [times.get(f) for f in frames]
    if any(t is None for t in stamps):
        return []
    diffs = [(stamps[i + 1] - stamps[i]).total_seconds() for i in range(len(stamps) - 1)]
    positive = sorted(d for d in diffs if d > 0)
    if not positive:
        return []
    mid = len(positive) // 2
    typical = positive[mid] if len(positive) % 2 else (positive[mid - 1] + positive[mid]) / 2.0
    threshold = max(GAP_FLOOR_SECONDS, GAP_FACTOR * typical)
    big = [(i, d, typical) for i, d in enumerate(diffs) if d > threshold]
    big = sorted(big, key=lambda g: -g[1])[:limit]
    return sorted(big, key=lambda g: g[0])


def format_duration(seconds):
    """Plain wording for a length of time: '45s', '3m 35s', '1h 4m'."""
    s = int(round(seconds))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        m, r = divmod(s, 60)
        return f"{m}m {r}s" if r else f"{m}m"
    h, r = divmod(s, 3600)
    m = r // 60
    return f"{h}h {m}m" if m else f"{h}h"


GAP_EDGE_FRAMES = 10        # a pause this close to either end can be skipped past


def _frames_words(first, last):
    """'frame 4' or 'frames 1 to 3' (1-based frame numbers)."""
    return f"frame {first:,}" if first == last else f"frames {first:,} to {last:,}"


def pause_advice(gaps, sel_first, sel_last, edge=GAP_EDGE_FRAMES, min_keep=3):
    """Turn the camera pauses inside the frames to be cleaned into ONE plain
    message for Step 4, and, when a pause sits near either end, the frames to skip
    to get rid of it (Bruce, 2026-12-14: the old one-line-per-pause wording told
    people where a pause was but never what to do about it).

    `gaps` are (position, seconds, typical) from find_time_gaps, `position` being
    the index of the frame BEFORE the pause in the folder's full ordered list.
    `sel_first` and `sel_last` are the indexes of the first and last frame the run
    will clean. Only pauses with both neighbours inside that range should be passed.

    A pause within `edge` frames of the start is fixed by skipping every frame up to
    it; one within `edge` frames of the end by skipping every frame after it. No skip
    is offered if it would leave fewer than `min_keep` frames.

    Returns None when there is nothing to say, otherwise a dict:
      text       the message (plain words, frame numbers counted from 1)
      question   "Skip frames 1 to 3?" or "" when skipping cannot help
      new_first  index of the first frame to clean after the skip
      new_last   index of the last frame to clean after the skip
    """
    if not gaps:
        return None
    start = [g for g in gaps if g[0] + 1 - sel_first <= edge]
    end = [g for g in gaps if sel_last - g[0] <= edge and g not in start]
    new_first = max(g[0] + 1 for g in start) if start else sel_first
    new_last = min(g[0] for g in end) if end else sel_last
    if new_last - new_first + 1 < min_keep:        # skipping would leave too little
        start, end, new_first, new_last = [], [], sel_first, sel_last
    middle = [g for g in gaps if g not in start and g not in end]
    usual = format_duration(gaps[0][2])
    lines, question = [], ""
    if start or end:
        where = ("near the start and the end" if start and end
                 else "near the start" if start else "near the end")
        lines.append(f"Your camera paused longer than usual {where}. That leaves a "
                     f"small break in every star trail.")
        ranges = []
        if start:
            ranges.append(_frames_words(sel_first + 1, new_first))
        if end:
            ranges.append(_frames_words(new_last + 2, sel_last + 1))
        question = "Skip " + " and ".join(ranges).replace(" and frames ", " and ") + "?"
    if middle:
        spots = [f"{format_duration(s)} after frame {p + 1:,}" for p, s, _t in middle]
        spots = spots[0] if len(spots) == 1 else ", ".join(spots[:-1]) + " and " + spots[-1]
        also = "also " if lines else ""
        breaks = "a small break" if len(middle) == 1 else "small breaks"
        lines.append(f"Your camera {also}paused for {spots} (usual is {usual}), so "
                     f"each star trail will have {breaks} there.")
    return {"text": " ".join(lines), "question": question,
            "new_first": new_first, "new_last": new_last}


# A file name that looks like an accident: a double extension (IMG_6616.jpg.jpg) or a
# name ending in "copy", "(1)" or "edited". Such a file goes into the stack like any
# other, and one stray or edited frame can mark the whole picture (2026-11-19: a hand-made
# IMG_6616.jpg.jpg left rectangles and dots in a smoothed trail). The app only TELLS the
# person, before the run: it never skips, renames or moves anything.
_IMG_EXT = r"(?:jpe?g|tiff?|png|cr2|cr3|nef|arw|dng|raf|orf|rw2|heic|webp)"
_DOUBLE_EXT = re.compile(r"\." + _IMG_EXT + r"\." + _IMG_EXT + r"$", re.IGNORECASE)
_ACCIDENT_STEM = re.compile(r"(?:\bcopy(?:\s*\d+)?|\(\d+\)|[ _-]edited)$", re.IGNORECASE)
ODD_MAX_NAMED = 3


def odd_file_names(frames):
    """Base names of the files in `frames` whose names look like an accident, in
    the order they appear. Only reads names; never changes the list."""
    odd = []
    for f in frames:
        base = os.path.basename(str(f))
        stem = os.path.splitext(base)[0]
        if _DOUBLE_EXT.search(base) or _ACCIDENT_STEM.search(stem):
            odd.append(base)
    return odd


def odd_name_notice(odd):
    """One plain line telling the person about the unusual names, before the run."""
    if not odd:
        return ""
    named = ", ".join(odd[:ODD_MAX_NAMED])
    more = len(odd) - ODD_MAX_NAMED
    if more > 0:
        named += f" and {more} more"
    if len(odd) == 1:
        return (f"1 file has an unusual name and will be included: {named}. If it isn't a "
                "normal frame, take it out of the folder first.")
    return (f"{len(odd)} files have unusual names and will be included: {named}. If they "
            "aren't normal frames, take them out of the folder first.")


def ordered_frame_list_and_gaps(folder, prefer_raw=True):
    """ordered_frame_list plus the unusual time gaps in it: (frames, gaps). The
    capture times are read once and used for both the ordering and the gap check."""
    import glob
    frames = sorted(set(
        f for e in glob_patterns() for f in glob.glob(os.path.join(glob.escape(folder), e))
        if not is_turbo_picture(f)
    ), key=natural_key)
    if not frames:
        return [], []
    frames = dedupe_frames(frames, prefer_raw=prefer_raw)
    gaps = []
    try:
        from modules.io_safe import capture_time
        times = {f: capture_time(f) for f in frames}
        frames = order_by_capture_time(frames, times)
        gaps = find_time_gaps(frames, times, limit=None)
    except Exception:
        pass            # keep filename order, same as the run does
    return frames, gaps


def trim_from_end(frames, trim_end=0):
    """Drop `trim_end` frames off the back of an ordered list. Never leaves fewer
    than 3 (the run's hard minimum): a trim that would is ignored."""
    n = max(0, int(trim_end or 0))
    if n <= 0 or len(frames) - n < 3:
        return frames
    return frames[:len(frames) - n]


def run_selection(frames, cut_start=0, cut_end=0, limit=""):
    """Which frames a run will process, from the Step 4 choices: leave out
    `cut_start` frames at the front and `cut_end` at the back, then take at most
    `limit` of what is left, counting from the new front ("All Frames", "" or a
    non-number means no cap). The same order of operations as the run itself:
    range first, then the cap inside it."""
    s = max(0, int(cut_start or 0))
    out = frames[s:] if s else list(frames)
    out = trim_from_end(out, cut_end)
    if str(limit).strip() not in ("All Frames", ""):
        try:
            out = out[:max(0, int(limit))]
        except ValueError:
            pass
    return out


def write_manifest(manifest_path, ordered_paths):
    """Write the canonical ordered frame list (one absolute path per line) so
    the worker can use the GUI's exact order instead of re-deriving it. This
    keeps the two sides in perfect lockstep and means the worker never re-reads
    every frame's timestamp on every batch."""
    with open(manifest_path, "w", encoding="utf-8") as f:
        for p in ordered_paths:
            f.write(str(p) + "\n")


def read_manifest(manifest_path):
    """Read a frame manifest written by write_manifest: the ordered list of
    path strings (blank lines ignored)."""
    with open(manifest_path, encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f if line.strip()]
