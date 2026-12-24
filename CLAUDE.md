# Astrophotography Airplane & Satellite Trail Removal — v5

## Standing instructions (apply to every response)
- **Trail ScreenR / Tile ScreenR copy reference = use the embedded job ID and image path, always.** The reference format is: `TrailScreenR | frame N (IMG_XXXX) | polygon #N (cvat id NNNNN) | job J | /full/path/to/image.jpg`. Use the job ID and CVAT shape ID to query `GET http://localhost:8080/api/jobs/{job_id}/annotations` (auth: username bherwig2, password from `~/.star_trail_cleanr/cvat_credentials`), find the shape where `shape['id'] == cvat_id`, and use the embedded image path directly. Never search labelme JSON files as a substitute — they are stale. Tile ScreenR references have the same job/path fields but no cvat shape id (tile-based, not polygon-based).
- **NEVER claim what our code does or doesn't do without reading the code first.** Bruce is not a programmer. He believes every technical claim I make and acts on it (defers features, reshapes plans). Before saying "our pipeline uses X," "we strip Y," "we can't do Z because of library W" — grep or Read the actual file. If I catch myself hedging with "I think" or "given that we use" about our own code, STOP and check. Past examples where I got this wrong: told Bruce EXIF couldn't be preserved when the code already had PIL pass-through, told him the tile-merge step was the polygon step, told him the detection grid matched the training grid when it didn't. Full rule and trip-wire phrases in `feedback_never_guess_about_our_code.md`.
- **Before giving any recommendation or advice:** verify the reasoning applies to the actual system in use. Check relevant source files or context before advising. Flag uncertainty explicitly with "I think" or "I'm not sure" — do not present unverified reasoning as fact.
- **Do NOT touch `version.txt` during development.** The per-edit .001 bump rule was retired 2026-04-24. `version.txt` now matches the shipped GitHub tag exactly (e.g., `1.7` for `v1.7-beta`) and is updated ONLY at release time, once, to match the new tag. See `feedback_version_scheme.md` for the ship procedure.

## Sacred data — NEVER touch
- **Original source images** — never delete, overwrite, or modify. Convert/copy alongside, never replace.
- **Reviewed LabelMe labels** — never regenerate or overwrite manually reviewed JSON files. Back up first.

## Read the map before changing code
`ARCHITECTURE.md` (repo root) explains how the pieces fit: the app runs the
cleaning engine as a SEPARATE PROCESS (`--cleanr-worker`), the two sides can
disagree about which frames to clean, and several files at the root are dead
history (`astro_clean.py`, `_v2`, `_v3`, `archive/`,
`v5_star_bridge_backup_2026_04_09/`). Read it before editing anything unfamiliar.

## Current pipeline (v5) — 2 steps
1. **Detect** — per-frame YOLO/SAHI tiled inference with sky mask and component filtering
2. **Repair** — Star Bridge morph from neighbor frames N-1/N+1, black fill fallback
   - Black fill (zeros) is transparent in lighten-max stacks — real stars from other frames always win
   - No alignment step, no clean-sky background step (removed — 2x speedup, no quality loss)

## Key technical facts
- Star motion between frames is NOT a simple rotation — only true with pole-centered framing + no lens distortion. Off-axis framing and wide-angle lenses create non-uniform motion fields.
- Hot pixels are multi-pixel clusters (~5px wide after demosaic), not single-pixel defects. Detected via color imbalance filter (single-channel Bayer CFA defect → ratio 5-100x).
- GUI (`star_trail_cleanr.py`) chunks frames into 20-frame batches and runs `astro_clean_v5.py` as a subprocess per batch.
- All users shoot on fixed tripods. No tracking mounts. Foreground is perfectly static across every frame — same pixel, every shot.
- Airplane and satellite trails can each span 2 to 20 consecutive frames. Do not assume short duration for either.
- Satellite constellation growth will roughly double the number of visible satellites in the next few years, increasing both the frequency of satellite trail events and the variety of crossing angles (including low-angle crossings). Robust crossing detection is increasingly critical.
- Sequences are typically night sky, but twilight-to-darkness sequences are common (timelapse converted to star trail). Users run STC on the dark portion where trails are visible -- pure twilight frames are too bright for trails to show in a lighten-max stack so they're irrelevant. Twilight frames are out-of-distribution for the model (gradient sky, warm tones) and may produce more FPs or misses.
- Framing: most sequences include a horizon with foreground (landscape, buildings, trees). Full-sky framing with no horizon is possible but uncommon.
- Source files: predominantly full-resolution TIFFs, not JPEGs. Bruce expected mostly JPEGs but real-world usage is mostly TIFFs. Design and performance decisions should treat TIFF as the primary case.

## Release checklist (ALWAYS do all steps before tagging)
0. **Run the smoke tests — must be all-green: `python3 tests/run_all.py`**
1. **If `build_helper.py` was edited or any change to it was stashed, audit the runtime first.** Removing a `--collect-all` line or stashing one away breaks the frozen bundle the moment a top-level import in worker code depends on it. The `test_runtime_imports_bundled.py` smoke test catches this, but only if you actually ran step 0. The v1.81-beta crash (every new install died on Batch 1 with `ModuleNotFoundError: skimage`) was caused by exactly this: stashing a `--collect-all skimage` line while a top-level `from skimage import ...` was still in `modules/detect_trails.py`. Never stash `build_helper.py` changes without confirming the runtime still works without them.
2. **Pyflakes lint gate runs in CI on every tag and blocks the four bundle builds on any `undefined name` finding** in `star_trail_cleanr.py`, `astro_clean_v5.py`, or `modules/*.py`. The v1.97-beta launch crash (`name 'screen' is not defined` on first-time-launch) was caused by a one-line drop during a refactor and would have been blocked by this gate. Locally the same check runs as part of `tests/run_all.py` (test_lint.py). If a future release fails the gate, fix the underlying name reference. Do NOT add the file to an exclusion list; do NOT weaken the gate; do NOT bypass with `--skip` flags. The gate exists because Bruce's reputation is on the line every release and this class of bug is invisible until a fresh user opens the app.
3. **If `assets/best.pt` is being updated to a new model, update `_DEV_FALLBACK_MODEL` in `star_trail_cleanr.py` to match in the same commit.** The fallback is only reached when running live Python source (no bundled model present), but if it's stale, all live-source testing silently runs the wrong model. v11 sat as the fallback while v12 was shipped for months because this step was missed.
4. Update `CHANGELOG.md` with the new version and a plain-English summary of changes
4. Commit `CHANGELOG.md` together with the code changes (same commit or immediately before tag). **`main` is moved forward to the release on every `v*` tag by the `sync-changelog` job in `.github/workflows/build.yml`** — releases are tagged from the long-lived `release` branch (renamed from `release-2.95` on 2026-11-18), not main, so this keeps main equal to what shipped (code, `CHANGELOG.md`, `version.txt`) and keeps every in-app link to `blob/main/...` (About tab changelog, NVIDIA setup guide) alive. It only fast-forwards: if main ever holds a commit the release lacks, the job FAILS with a message; fix it with `git merge -s ours origin/main` on `release`, then re-run. Do NOT hand-copy files to main; the job does it (it runs in parallel with `publish-appcast`, so a failure there can't block the user-facing release).
5. Tag the release (`git tag vX.XX-beta`)
6. Push commits and tag (`git push && git push origin vX.XX-beta`)
7. **Start the watcher the moment the tag is pushed, in the BACKGROUND, without being asked, and never make Bruce ask for an update.** Find the new run id (`gh run list --workflow build.yml --limit 2`), then run `bash scripts/watch_ci.sh <run id>`. It is silent while things run and FIXES the failures that are not our fault: a job queued 5 minutes with no runner (the Apple Silicon Mac stall on v3.27 to v3.29) is cancelled and rerun, and a failed job whose log shows GitHub or the network (an upload error page, a timeout) is rerun, up to 3 times. A failure that looks like OUR code stops it and it says which job. It only says "SHIPPED" when `release`, `mirror-installers`, `publish-appcast`, `publish-appcast-mirror` and `sync-changelog` are all green. Tell Bruce once when it prints SHIPPED or NEEDS YOU, with what it healed. No per-minute or per-chunk updates (Bruce, 2026-12-24: "I don't need a minute by an update"). Do NOT post per-release download links: startrailcleanr.com serves permanent universal links and the auto-update prompt covers existing users, so per-release URLs have no audience. (This is the standard watcher; never invent a new one each release. The watcher lives in `scripts/watch_ci.py`; the `.sh` is a thin wrapper.)
8. **Auto-update feeds publish AUTOMATICALLY now — confirm BOTH the `publish-appcast` AND `publish-appcast-mirror` jobs went green.** On every `v*` tag, after the installers are built and the GitHub release is created, the `publish-appcast` job (`.github/workflows/build.yml`) signs each installer with the `SPARKLE_ED_PRIVATE_KEY` secret, prepends the new version to all three appcasts on `gh-pages` via `scripts/publish_appcast.py`, and then HARD-FAILS if the live feeds don't advertise the new version. The `publish-appcast-mirror` job then publishes the single-item feeds on OUR server (`api.startrailcleanr.com` — the feeds the app actually READS from v2.80 on, download links pointed at the mirror installer copies) and HARD-FAILS unless those live feeds advertise the new version with matching installer sizes. `mirror-installers` is critical path for the same reason. So "release done" = `publish-appcast` and `publish-appcast-mirror` both green, NOT just "the build compiled." If that job is red, auto-update users did NOT get the release — read its log and fix it; do not consider the release shipped. This replaced the old manual `scripts/release_signer.py` step that was skipped after v2.04-beta and silently froze every auto-update user 43 versions behind. `release_signer.py` is kept only as a manual fallback (it also does delta updates); normal releases need no manual publish step. Never re-introduce a manual "remember to publish the feed" step — the whole point is that it can't be forgotten. **`AUTO_UPDATE.md` (repo root) is the read-first source of truth for how the entire update system works — feeds, the two in-app notifications, the platform behavior, and the bootstrapping rule. Read it (and the code it cites) before making ANY claim about update behavior. Never describe how updating works from memory.**
9. **VERIFY THE UPDATER ON A REAL FROZEN BUILD before calling an updater-touching release done — no exceptions.** Three updater bugs shipped (dead engine 2.51, SSL banner-check failure 2.58, BOOL-arg Sparkle delegate crash 2.58) because "done" was declared on a proxy (it built / the engine loaded / tests passed) that never exercised the real update path. They all live in the Python↔Sparkle↔macOS boundary that dev and CI cannot see. So for any release that touches `update_check.py`, `model_update.py`, `sparkle_updater.py`, `winsparkle_updater.py`, the banner, or `build_helper`'s update bundling: publish a throwaway `vX.YY-test` release (higher number; cancel the CI it triggers) AND add a matching temp top entry to the appcast feed, then have Bruce install the real build, relaunch, confirm the ORANGE BANNER fires (proves the GitHub-releases check), click it, and confirm the native Sparkle INSTALL WINDOW opens with NO crash (proves the install path). Then delete the throwaway release+tag and revert the appcast (`/releases/latest` can 404 for a few seconds after; it recomputes). Full procedure + the two-channel distinction (banner reads `/releases/latest`, Sparkle reads the appcast — NOT interchangeable) are in `AUTO_UPDATE.md`. "Built and green" is NOT "the updater works."

**Model-only releases (`model-v*` tags):** Always publish as prerelease (`gh release create --prerelease` or `gh release edit --prerelease`). Model releases contain only `best.pt` — no app installers. If published as a full release, GitHub's `/releases/latest` resolves to the model tag instead of the most recent app release, breaking the permanent download link on startrailcleanr.com. The model updater is not affected — it queries all releases via `/releases?per_page=100` and sees prereleases too.

## Smoke test suite (`tests/`)
Regression safety net for Claude's edits — Bruce does not run these himself.
- Run with: `python3 tests/run_all.py` (takes <1 second, no external deps)
- Suite covers: `version.txt` sanity, module-import health, hot-pixel detect+repair on synthetic frames, and CLAUDE.md structural invariants (sacred-data rule, version-bump rule, release checklist, trained-models location, CVAT setup).
- **Run these after any non-trivial edit to `modules/*.py`, `astro_clean_v5.py`, `star_trail_cleanr.py`, or CLAUDE.md itself.** If a test fails, fix the root cause — don't weaken the test.
- These are smoke tests, not quality tests. Visual ML correctness (trail detection quality, repair aesthetics) is still judged by Bruce's eye in Photoshop — the suite only catches structural regressions.

## Active script
`astro_clean_v5.py` — YOLO-based detection + Star Bridge morph repair.

## Key paths
- GUI: `star_trail_cleanr.py` (PySide6 native desktop)
- Detection: `modules/detect_trails.py`
- Repair: `modules/repair.py`
- Hot pixels: `modules/hot_pixels.py`
- Build: `build_helper.py` (PyInstaller)
- Tools: `tools/` folder (inference, training, LabelMe utilities)
- Mask CheckR: `tools/mask_checkr.py` — picks a CVAT task + frame range, fetches reviewed polygons directly from CVAT API (NOT from local labelme_json files — those are stale pre-annotation starting points and never reflect Bruce's CVAT review work), black-fills each polygon, lighten-max stacks all frames; any visible trail = missed annotation. Outputs two JPEGs: plain stack and tile-grid overlay with A1/B2-style labels. Single-instance locked. Output folder: `mask_checkr_output/`
- YOLO MaskViewR: `tools/mask_viewr.py` — frame-by-frame STC detection mask viewer. Shows colored numbered outlines for every detected trail region. Navigate with arrow keys; scroll/pinch to zoom; drag to pan. Tile grid overlay toggleable.
- TileFixR: `tools/tile_fixr.py` — per-tile CVAT polygon editor. Walks 640x640 tile windows per frame, pulls polygons from CVAT, lets you click to mark polygons for deletion, then pushes deletions back to CVAT in one batch.
- TrailFixR: `tools/trail_fixr.py` — visual polygon reviewer for YOLO trail detections. Pulls annotations from CVAT, crops each polygon with proportional padding, presents for review with brightness control and zoom/pan.

## Trained YOLO models
All trained models live on the **local Mac** at `/Users/bruceherwig/Documents/yolo_runs/` — NOT on T7 Shield. Default ultralytics output path.
- **Shipped in app since v3.0-beta (2026-11-04): v7 A = `trail_detector_v7a_scratch`.** `assets/best.pt` is its `weights/best.pt` stripped of training state (md5 `80bf5dd1b564e6f79388812f84550ba4`, 23,892,300 bytes; the unstripped 47.5 MB training file has a different md5, so compare by masks or by this md5, never against the training folder). From stock YOLOv8s-seg weights on the corrected-label `dataset_v7_final`, SGD `lr0=0.01`, mask mAP50 0.8275 (training log). The app header shows it as "Trail DetectoR v7 A". `_DEV_FALLBACK_MODEL` points at the training folder copy. Verified 2026-12-14. **Before calling any model "test" or "shipped", md5 `assets/best.pt` and check `BUNDLED_MODEL_VERSION`; this section went stale for six weeks once.**
- Previous: `trail_detector_v5/run_v14_finetune2` (fine-tune from v4, md5 `cf1910ab...`, shipped until v3.0) → `trail_detector_v13s_tiled` (the "v4" model) → `trail_detector_v12s_tiled`.
- **THREE separate numbering schemes exist and they do not line up. Never say "vN" without saying which clock.**
  1. *Training-run folders* in `~/Documents/yolo_runs/` (`v12s_tiled`, `v13s_tiled`, `trail_detector_v5`, `trail_detector_v7a_scratch`) — internal. The shipped one is `trail_detector_v7a_scratch`.
  2. *Pipeline version* in the CLAUDE.md history below (v1–v5 = detection-algorithm generations).
  3. *Public model tags* (`model-vN` GitHub releases → the app's "Trail Detector vN"), which start at v2.
  The bundled model and the public feed AGREE. Verified 2026-12-14: `model-v7` is published (as a prerelease, per the model-release rule below) and its `best.pt` is byte-identical to `assets/best.pt` (md5 `80bf5dd1...`); `BUNDLED_MODEL_VERSION = "model-v7"` in `modules/model_update.py`; the updater only ever offers a strictly-newer tag, so no downgrade is possible. When writing docs or blog posts, **describe the detector by what it is** (YOLOv8s-seg, 640×640 tiles), not by a version number.
- If you think a model is "missing" because it's not in `/Volumes/T7 Shield/AI Projects/Star Trail CleanR/models/`, check `~/Documents/yolo_runs/` first before panicking.

## CVAT setup (annotation review)
- Local Docker instance: `http://localhost:8080`, username `bherwig2`
- Password: stored at `~/.star_trail_cleanr/cvat_credentials` (chmod 600, outside repo). **Never hardcode the password in scripts.**
- Project in CVAT: "Star Trail CleanR" — single label `trail`, each dataset batch = separate Task
- Upload script: `tools/labelme_to_cvat.py` — reads password from credentials file at import time. To run for a new batch, edit only two lines: `IMAGE_AND_JSON_FOLDER` and `CVAT_TASK_ID`.
- Standard CVAT task settings: Image quality 95 (default 70 is too low for thin trail review), subset blank, labels auto-inherited from project.
- Pre-annotation workflow: run `tools/infer_trails.py` with current best model → `tools/masks_to_labelme.py` to convert masks → `tools/labelme_to_cvat.py` to push into CVAT as pre-annotations. Bruce reviews with a head start instead of labeling from scratch.

## Batch constraints
- Max 20 frames per batch (star rotation >5min causes false positives)
- GUI loads ±1 neighbor frame per batch for Star Bridge repair across batch edges

## Version history
- v1: stacked temporal diff + Hough (no alignment)
- v2: three-frame comparison + PCA (phase-aligned)
- v3: per-frame Hough on centroids (zero FPs, many misses)
- v4: motion vector histogram + Hough residual
- v5: YOLO AI detection + Star Bridge morph repair (**current**)
