# How this codebase fits together (START HERE)

Written for someone — person or AI — opening this repository for the first time.
It answers: what runs when a user clicks Clean, which files matter, and which
files are dead weight that will mislead you.

For what the app is *for*, read `README.md`. For how updating works, read
`AUTO_UPDATE.md`. For the working rules of this project, read `CLAUDE.md`.

---

## The one thing to understand first

**The app runs the cleaning engine as a separate program, not as an import.**

`star_trail_cleanr.py` is the window. `astro_clean_v5.py` is the engine. To run
the engine, the app re-runs *its own executable* with a `--cleanr-worker` flag,
and the re-invoked process becomes the engine instead of opening a window.

That looks strange until you know why: in a frozen app there is no Python
interpreter lying around to call. `sys.executable` **is** the app. So "run a
script" has to mean "run myself, in worker mode".

Everything follows from that:

- The two sides share no memory. Instructions go out as command-line arguments;
  progress comes back as lines of text on stdout that the app parses.
- The engine cannot crash the window, and a long run cannot freeze it.
- **The two sides can disagree, and that is this codebase's most dangerous bug
  class.** The app decides which frames to clean, in what order, and writes them
  to a manifest; the engine reads that manifest verbatim. When those two lists
  were built at different moments, every run died with `need >= 3 frames (got 0)`
  and two users lost a day (fixed 2026-08-21, locked by
  `tests/test_manifest_matches_plan.py`).

---

## What happens during one run

1. **Scan the folder** (`star_trail_cleanr.py`, `modules/frame_list.py`)
   List the frames (the folder name is used literally, so a name with square brackets
   works), keep one copy of each shot (twins with the same file name stem collapse, RAW
   over TIFF over JPG; DEEP CLEAN's alternate puts RAW last), then apply the
   "vast majority" file-type rule: when 99% or more of the shots are one type (JPG/JPEG/INSP
   count together, TIF/TIFF together, all RAW together, others each alone), files of any
   other type are left out and named in orange under the Frame Range bar; a matching copy of
   the main type is restored if one exists. This rule knows the file type, not what is in the
   file, so one real RAW exposure among 99 JPGs is skipped. Order by true capture time when
   every frame has one, otherwise by number-aware file name. Measure every file, keep the
   dominant size and report anything skipped. All of it lives in `dedupe_frames`, the one
   choke point both the app and the engine use.
2. **Plan the batches and write the manifest**
   Up to 20 frames per batch. The manifest is written *after* every filter has
   been applied, so it is exactly the list the plan counts.
3. **Clean each batch** (`astro_clean_v5.py`, one process per batch)
   - *Detect* (`modules/detect_trails.py`, `modules/detect_pipeline.py`): a YOLO
     segmentation model reads each frame in 640x640 tiles; results merge into one
     mask per frame; a painted foreground mask keeps the landscape out of it.
   - *Repair* (`modules/repair.py`): "Star Bridge" takes the same patch of sky
     from the frames either side, morphs between them, and lays that over the
     trail. The stars survive because they genuinely were there a few pixels
     along, one frame earlier and later.
   - *Gap Fill* (optional, the "Gap Fill" box, `--gap-fill`, `modules/gapfill.py`):
     just before each cleaned frame is written, the in-between steps of the star
     motion (tracked on the original frame and its neighbour) are folded into it,
     so stars are short dashes. Because it happens before the write, the star trail
     and video stacked from the cleaned frames come out filled with no extra pass.
     Never stops a run: on any problem the frame is written as it was.
   - *Hot pixels* (optional, the "Remove hot pixels" box, `--remove-specks`,
     `modules/frame_specks.py`): runs right after the ground stuck-pixel step and
     BEFORE Gap Fill, because Gap Fill follows the stars and would drag a stuck
     pixel into a dash. A pixel that stands well above the median of its own 7x7
     neighbourhood, judged against that photo's noise, in 80% of the photos at the
     same spot is a sensor defect (a star passes through a pixel once). Two looks:
     the batch's own 20 photos, and a whole-run map built once per run from ~30
     photos spread across the night (`--speck-map`, `workspace/speck_map.png`,
     cleared by the GUI at run start, built by whichever batch finds none). The whole-run look
     matters on slow skies (stars moving a fraction of a pixel a photo), where 20
     consecutive photos cannot tell a star from a stuck pixel and the batch look
     abstains. Shapes too big for a defect, the ground, and spots where a star would
     barely move over the span are left alone. Every marked pixel is replaced in every
     photo with a real sky pixel copied from 3 to 6 px away (keeps the grain, so the
     lighten-max stack has no dark holes; see the August 2026 note in
     `modules/sky_dots.py`). It does NOT use the engine's own stuck-pixel map (0 specks
     on a bright-sky set) nor the Star Trail tab's stack-based finder
     (`sky_dots.find_speck_map`: 48 of 167 there, because its candidates come from the
     finished stack with fixed brightness cutoffs). Never stops a run.
   - Write cleaned copies. **Originals are never modified.**
4. **Build the extras** (`make_share_clip.py`, `modules/share_stacker.py`)
   The star trail stack, the before/after video, the timelapse.
5. **Report** (`modules/usage_report.py`) — one small anonymous record, only if
   the user opted in.
  A spot with a star-like halo in the average photo is left alone (a slow star looks like a
  stuck pixel to the persistence test). The Star Trail tab's own speck box adds this same
  whole-run finder to its stack-based one (`sky_dots._add_persistent_specks`), because the
  stack-based one alone caught 48 of 167 specks on a bright sky. Gap Fill and the hot-pixel step
  report their own seconds (`gap_fill_s`, `speck_removal_s`); the time estimate takes the measured
  seconds back out of the speed it saves for the next run.

---

## What a run produces (expected outcome)

If a run worked, this is what exists afterwards. **The original photos are never
modified** — everything is written alongside them.

```
<your photo folder>/            your originals, untouched
└── cleaned/                    one cleaned copy per frame, same filenames
    └── STC Extras/             everything else the run made
        ├── STC_cleaned_star_trail.jpg    star trail stacked from the CLEANED frames
        ├── STC_original_star_trail.jpg   the same stack from the ORIGINALS, to compare
        ├── STC_share_video.mp4           short before/after video
        ├── STC_star_trail_*.jpg          trails you built on the Star Trail tab; the
        │                                 filename records the settings used
        ├── STC_timelapse_*.mp4           timelapses you built
        ├── foreground_mask.png           the mask you painted, reused next run
        ├── hot_pixel_map.png             where this camera's stuck pixels are, found
        │                                 during the clean, 20 frames at a time
        ├── masks/                        what the detector found, per frame:
        │                                 <frame>.png, <frame>_raw.png, <frame>_polys.json
        ├── star_log_<date>.txt           THE file to read when something looked wrong
        ├── run_log_<date>.jsonl          machine-readable record of every step
        └── Archive/                      older logs, tucked out of the way
```

Older runs put this folder next to the originals as `cleanr_workspace/`. Both
names are still found (`modules/workspace.py`), so old sequences keep working.

**A good run:** every frame has a cleaned counterpart, the star trail opens with
no streaks across it, and the Star Log is short.

**A run worth investigating:** frames are missing from `cleaned/`, the Star Log
lists skipped files, or the star trail still shows a streak — which means the
detector missed it, and the masks folder will show what it did find at that frame.

**A failed run** stops with a message saying what happened. The message is meant to
be actionable on its own; if it is not, that is a bug in the message, not just in
the code.

---

## The files that matter

### Entry points
| file | what it is |
|---|---|
| `star_trail_cleanr.py` | The desktop app: every window, tab, and control, plus run orchestration. Large because it is the whole interface. Does no image work. |
| `astro_clean_v5.py` | The cleaning engine. Command-line program, one batch per invocation. **This is the live engine.** |
| `make_share_clip.py` | Star trail stacks and the before/after video. Also run as a worker process. |
| `fast_preview.py` | **TURBO**, the orange button on the Main page: ONE quick star trail picture from the ORIGINALS with single-frame airplane and satellite lines taken out (brighter than both neighbouring frames, line search, lighten-max stack; the first and last frames use their one neighbour twice). No AI, plain NumPy/OpenCV, runs as a worker process (`--cleanr-worker`) that reads an ordered frame list and writes ONE JPEG to a temporary spot. Then the app opens a Save As window (it refuses the photo folder and the cleaned folder), moves the picture there, shows the ready panel ("N frames. Made in 2m 58s.") and opens the saved picture 0.4 s later so it lands on top. If the move fails the picture stays and Save As asks again. It saves no cleaned frames. Mixed 8-bit and 16-bit photos stack at 16-bit; a photo of a different size stops it with that photo named. It can miss faint dotted lines and some planes: it is built to be fast, not perfect. `STC Extras/STC_fast_preview.jpg` is only the worker's fallback when no explicit path is supplied. Evidence and timings: `runs/fast_stage1`. |
| `timelapse_maker.py` | Timelapse rendering. |
| `mask_painter.py` | The foreground-mask painting widget; `MaskEditorWindow` in `star_trail_cleanr.py` hosts it. White is protected foreground, black may be cleaned. Back, the red X and the window's own close all go through one close handler: nothing changed closes at once, otherwise Save / Don't Save / Cancel (undoing back to the saved picture counts as no change). "Process the whole frame" sends a blank mask through the normal save step, which deletes any saved mask; a failed save keeps the painting counted as unsaved. |
| `build_helper.py` | PyInstaller packaging. Touch with care: dropping a `--collect-all` line here breaks the frozen app for every new install while working perfectly from source. |

### `modules/` — the real work
Every file opens with a plain explanation of its job; read that before the code.

Detection: `detect_trails.py`, `detect_pipeline.py`, `trail_grouper.py`,
`slope_match.py`, plus
- `red_light.py`: the shared red navigation-light test.
- `crossing_splitter.py` and `crossing_peel.py`: cut a blob of two or more
  crossing trails into one shape per trail (the peel is the newer method).
- `star_size.py`: measures how long and fat the stars are in THIS set, so a short
  real trail is kept and only star-sized pieces are dropped.
- `mover_rescue.py`: keeps a plane's strobe dash that the star-size rule would
  otherwise throw away.
- `neighbor_net.py`: the "second look for long lines". After detection and the static
  filter, and before repair, each frame is compared with the one before and after. Anything
  long and thin that only THIS frame has (a satellite or plane the AI missed) is added to the
  cleaning mask. On for every clean (`--no-second-look` turns it off for tests). It is a net
  under the AI, not a replacement: only long lines count (length is a fraction of the photo's
  long side), the sky mask keeps it off the ground, and lines the AI already marked are skipped.
  Each addition prints "Second look: frame ... added a line ..." in the run output, and the
  timing table shows `neighbor.find` with pieces found, added and already marked.
  Join rule: a shape too short or faint to count alone is added when its box lies within
  `JOIN_GAP` (20 px) of a piece that counted (a line cut by two 640 px tiles). Bridge rule: a
  faint shape not touching a counted piece is added when it lies on the same straight line
  (direction within `BRIDGE_ANGLE` 4 degrees, centre within `BRIDGE_OFFSET` 10 px of the
  other's path, up to `BRIDGE_GAP` 120 px away); only the shape's own box is added, never the
  gap. The join checks box distance only, with no angle test. `gap_fill_patches` then closes
  spaces up to `GAP_FILL_PX` (15 px) wide beside additions, in patches of at least 20 px,
  clipped to the sky.
- `static_filter_helpers.py`: checks for the step that throws out fixed objects
  (rooflines, fence posts) without throwing out a bright trail lying across them.
- `box_mask.py`: holds each trail's mask as just the small box it covers, not a
  whole-frame mask (on a busy 22 MP set, those mostly-empty whole-frame masks
  had been 17.5 GB of a 30.7 GB peak).

Repair and cleanup: `repair.py` (Star Bridge), `hot_pixels.py`, `sky_dots.py`, plus
- `flash_repair.py`: finds single-frame flashes (cosmic rays, sensor glitches)
  that would leave a dot in the finished star trail. Used by the star trail
  builder, not by the per-batch engine.

Plumbing: `io_safe.py` (every image read goes through it), `frame_list.py`
(single source of truth for what counts as a frame), `workspace.py`,
`run_logger.py`, `user_folder.py`, `keep_awake.py`, plus
- `insp_carry.py`: keeps an Insta360 `.insp` photo's own camera data when its
  frame is cleaned.
- `parallel_read.py` and `read_ahead.py`: read frames from disk a few at a time
  while earlier ones are being worked on, still handing them over in order.
- `cpu_threads.py`: lets the AI step use several processor threads when there is
  no graphics chip to run on (about 3 times faster on those machines).

Measuring: `step_timer.py` (every timed step records its time and counts here),
`step_guide.py` (one plain sentence per timed step, printed beside the numbers),
`run_timing_report.py` (adds the batches together into one timing block in the
Star Log).

Hardware: `nvidia_detect.py`, `gpu_pack.py`
Updates and telemetry: `update_check.py`, `sparkle_updater.py`,
`winsparkle_updater.py`, `model_update.py`, `usage_report.py`

**Kept but NOT used by the app:** `align.py` (frame alignment) and `clean_sky.py`
(a background built from many frames). Both belong to repair methods that were
retired; nothing in the app or the engine imports them. Do not read them to learn
how cleaning works today.

### `scripts/` — release machinery, not shipped in the app
`publish_appcast.py` (writes and verifies the update feeds),
`mirror_upload.py` (copies installers to our own server),
`release_signer.py` (manual fallback), `check_gpu_wheels.py`,
`smoke_built_bundle.py`, `diagnose_winsparkle.py`, `watch_ci.sh`

### `tests/` — run with `python3 tests/run_all.py`, takes about 90 seconds
Structural safety net, not a quality bar. Visual correctness is judged by eye.
Many of these tests exist because a specific bug reached real users; each says so
at the top, so a failure explains itself without archaeology.

### `tools/` and `dataset_pipeline/`
Development only: annotation review, dataset assembly, model training. Never
shipped. `tools/` holds the review GUIs (Trail ScreenR, TileFixR, TrailFixR,
Mask CheckR, Poly InspectR).

---

## Dead weight — present on the developer's machine, NOT in this repository

These are **gitignored**. They do not exist in a fresh clone and never reach CI,
so if you are reading the repository you will not meet them. They do exist in the
working copy where this app is developed, which is where the confusion happens —
a grep there returns hits in code that has not run since April.

| path | status |
|---|---|
| `astro_clean.py`, `astro_clean_v2.py`, `astro_clean_v3.py` | Superseded engine generations. The live engine is `astro_clean_v5.py`. |
| `archive/` | Snapshots taken just before big rewrites. |
| `v5_star_bridge_backup_2026_04_09/` | A whole-tree snapshot from April 2026 — every file in it has a live twin one directory up. |

Each of those carries a header or README saying so, in the working copy. If you
are grepping locally and land in one, it is almost certainly not the code that
runs.

---

## Where the sharp edges are

- **The GUI/engine contract.** Anything that changes which frames are cleaned, or
  their order, has to change on both sides at once. See the manifest note above.
- **Frozen versus source.** The app behaves differently when packaged: no console,
  no system Python, bundled data files. `build_helper.py` and the smoke tests in
  `tests/test_runtime_imports_bundled.py` exist for this.
- **Updating.** Two separate channels (a banner that reads GitHub releases, and
  the Sparkle/WinSparkle feeds) that are easy to confuse. `AUTO_UPDATE.md` is the
  source of truth and says so at the top.
- **Windows ships two installer files on purpose** (`.exe` for the updater, `.zip`
  for the website). They look like a duplicate; merging them silently breaks every
  Windows update. `AUTO_UPDATE.md` has the section.
- **Thresholds on pixel brightness must be relative to the local sky**, never a
  fixed number. A fixed bar is one camera on one night: the same code then behaves
  completely differently on a dark sky and a bright one.
- **Per-component work must slice to the component's bounding box.** Writing
  `mask == i` over a full frame inside a loop over components looks harmless and
  is catastrophic: on a 44MP frame with 183 components that is roughly 16 billion
  element operations to inspect blobs a few hundred pixels across.
  `connectedComponentsWithStats` already returns the box, and the surrounding
  code is usually reading it for width and height anyway. This has cost real
  users FOUR times: `sky_dots._fill_specks` (minutes of waiting on a 30MP
  stack, 2026-08-09), `detect_pipeline.stage_prune_phantoms`'s component loop
  (57% of the largest stage in detection, 2.62s to 0.00s with byte-identical
  output, 2026-08-25), the trim loop DIRECTLY BELOW that one, walked past while
  fixing it and found a day later, and `repair.py`'s per-polygon path plus
  `_split_component`, which together were half of the repair stage (2026-08-26,
  7.6s to 3.9s a frame, byte-identical).

  THE CHEAP QUESTIONS. Most of these ask `np.where` for the coordinates of every
  lit pixel when they only need the count and the corners of the box.
  `np.count_nonzero` plus `np.any` along each axis answers that 25x faster on a
  44MP frame (90ms to 3.5ms, measured) with the identical result. Where the
  coordinates really are needed -- fitting a rectangle to the point cloud --
  crop to the box first and shift them back: same rectangle, 3x cheaper. When you fix one of these,
  read the whole function, not the loop you came for. Guarded by
  `tests/test_no_fullframe_per_component.py` and `tests/test_detect_mask_cost.py`.
- **Ask the AI's detection for its OUTLINE, never for its raster.** SAHI's
  `prediction.mask.bool_mask` is a property, so it re-renders on every access,
  and despite the name it returns float64: `np.zeros([h, w])` with no dtype,
  filled, then an `.astype(bool)` whose result is discarded without being
  assigned. On a 44MP frame that is 354 MB where 44 MB would do, once per
  detection, in every stage that asks. `trail_grouper._pred_to_mask` now fills
  the outline into uint8 itself, copying SAHI's own rounding so the pixels are
  identical, and the stages share one set of masks through
  `PipelineState.pred_masks` instead of each building its own. Together with the
  trim-loop fix that took phantom pruning and polygon fitting from 15.27s to
  7.16s over four 44MP frames, output byte-identical.
- **Anything timed must appear in the timing summary.** The summary's rows used
  to be a hand-written list, so a stage added later had no row and its time
  vanished from every report while still counting inside its parent. That hid
  `prune_phantoms`, the largest stage in detection, through two rounds of
  support emails about a slow machine. The summary now prints anything timed
  that has no row, and states any remaining gap.
- **Every stage assumes a three-channel photo, so the reader guarantees one.**
  Black-and-white sources are real: telescope sub-frames converted from FITS
  without debayering, and mono astro cameras. Those files hold a single channel,
  and the pipeline is written throughout for (height, width, 3) -- repair asks
  for the brightest of the three colours at a pixel, the 16-bit TIFF writer
  converts BGR to RGB. A user's folder of greyscale subs crashed every batch
  (`AxisError: axis 2 is out of bounds`, 2026-08-25). The promotion happens once
  in `modules/io_safe.py` (`_promote_grey`), beside the central orientation fix,
  so the worker, the detector and the tools all inherit it; do not add per-stage
  guards instead. Two consequences worth knowing: the writer asks the FILE on
  disk what it was (`is_single_channel`) so a greyscale source is handed back
  greyscale rather than at triple the size, and stuck-pixel detection is a
  genuine no-op on such frames because it tells a defect from a star by their
  colours. Guarded by `tests/test_mono_input.py`.
- **Sacred data.** Original source images are never modified, and manually
  reviewed annotation files are never regenerated.
