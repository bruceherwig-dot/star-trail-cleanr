"""The TURBO log: one plain text file per TURBO run, in <cleaned>/STC Extras/.

The DEEP CLEAN Star Log's small sibling. When someone reports a missed trail or a slow TURBO,
this file is what they can send. It is written after a finished, failed or stopped run, under
its own name (turbo_log_*.txt) so it never pushes a DEEP CLEAN Star Log into Archive/.
"""
import os

# Timer name -> what a person would call it. Anything not listed is printed under its own name.
STEP_NAMES = (
    ("turbo.load", "Reading photos"),
    ("turbo.star_length", "Measuring star length"),
    ("turbo.real_star", "Measuring real stars"),
    ("turbo.red_dots", "Short red dot rows"),
    ("turbo.find", "Finding trails"),
    ("turbo.follow", "Following trails between photos"),
    ("turbo.side_line", "Second lines beside trails"),
    ("turbo.shape_rule", "Curved trails"),
    ("turbo.faint_red", "Faint red trails"),
    ("turbo.remove_and_stack", "Removing and stacking"),
    ("turbo.reverse", "Removed Trails picture"),
    ("turbo.save", "Saving the picture"),
)
# Measured inside another step above, so they are indented under it.
INSIDE = (("turbo.shape_find", "of which curved shapes", "turbo.find"),
          ("turbo.bright_dash", "of which bright dashes", "turbo.find"),
          ("turbo.faint_red_find", "of which faint red pieces", "turbo.find"),
          ("turbo.faint_red_stars", "of which star checks", "turbo.faint_red"),
          ("turbo.faint_red_predict", "of which predicting pieces", "turbo.faint_red"),
          ("turbo.faint_red_reread", "of which restacking reads", "turbo.faint_red"))


def _took(seconds):
    if seconds < 60:
        return f"{seconds:.1f}s"
    return f"{int(seconds) // 60}m {int(seconds) % 60:02d}s"


def render(*, start, seconds, outcome, header, photo_folder, output_folder, camera, done, total,
           stats=None, pictures=(), error="", output=()):
    """The log as a list of lines. `header` is [(label, value)], `stats` is the worker's
    FASTPREVIEW_STATS dictionary, `output` is the worker's other printed lines."""
    stats = stats or {}
    lines = ["Star Trail CleanR: TURBO log", "www.startrailcleanr.com", ""]
    rows = [("Date", start.strftime("%Y-%m-%d")), ("Started", start.strftime("%H:%M:%S")),
            ("Result", outcome), ("Time taken", _took(seconds))] + list(header)
    frames = f"{done:,} of {total:,}"
    rows.append(("Frames processed", frames))
    if stats.get("width"):
        rows.append(("Picture size", f"{stats['width']} x {stats['height']}, {stats['bits']}-bit"))
    if "mask" in stats:
        rows.append(("Foreground mask", "used" if stats["mask"] else "none"))
    lines += [f"{label + ':':<23}{value}" for label, value in rows]
    lines += ["", "Camera Info"]
    lines += [f"  {label + ':':<21}{camera.get(key, 'Unknown')}" for label, key in
              (("Camera", "camera"), ("Lens", "lens"), ("Date/Time taken", "taken"),
               ("F-stop", "fstop"), ("ISO", "iso"))]
    lines += ["", "Photo folder:", f"  {photo_folder}", "", "Output folder:", f"  {output_folder}"]
    if pictures:
        lines += ["", "Pictures saved:"] + [f"  {p}" for p in pictures]
    if error:
        lines += ["", "Problem:", f"  {error}"]

    steps = stats.get("steps", {})
    if steps:
        frames_done = max(1, done)
        lines += ["", "Where the time went",
                  "  Several photos are worked on at once, so these add up to more than the time taken.",
                  f"  {'Step':<34}{'Total':>10}{'Per frame':>12}"]

        def row(name, label):
            total_s = steps[name][1]
            lines.append(f"  {label:<34}{_took(total_s):>10}{total_s / frames_done:>11.3f}s")
        known = {n for n, _ in STEP_NAMES} | {n for n, _, _ in INSIDE}
        for name, label in STEP_NAMES:
            if name in steps:
                row(name, label)
                for inner, inner_label, parent in INSIDE:
                    if parent == name and inner in steps:
                        row(inner, "  " + inner_label)
        for name in sorted(set(steps) - known):
            row(name, name)
    counts = stats.get("counts", {})
    if counts:
        lines += ["", "What it found"]
        lines += [f"  {name}: " + ", ".join(f"{k} {v}" for k, v in sorted(d.items()))
                  for name, d in sorted(counts.items())]
    if stats.get("traceback"):
        lines += ["", "Error detail", stats["traceback"].rstrip()]
    if output and outcome != "Finished":
        lines += ["", "Last lines from TURBO"] + [f"  {l}" for l in output]
    return lines


def write(workspace_dir, start, lines):
    """Save the lines as turbo_log_<date_time>.txt without ever writing over an older one."""
    os.makedirs(workspace_dir, exist_ok=True)
    stem = os.path.join(workspace_dir, f"turbo_log_{start.strftime('%Y-%m-%d_%H-%M-%S')}")
    path, n = stem + ".txt", 2
    while os.path.exists(path):
        path, n = f"{stem}_{n}.txt", n + 1
    with open(path, "x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path
