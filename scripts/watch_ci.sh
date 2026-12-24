#!/usr/bin/env bash
# Watch a Star Trail CleanR GitHub Actions BUILD until it ships, and fix the failures that are not
# our fault (a Mac job with no runner after 5 minutes, a GitHub upload error). All the logic is in
# scripts/watch_ci.py; read its header for the full rules.
#
# Usage:
#   bash scripts/watch_ci.sh 41918437171            # a specific run. ALWAYS pass the run id.
#   bash scripts/watch_ci.sh 41918437171 --max-minutes 5
#   bash scripts/watch_ci.sh 41918437171 --dry-run  # say what it would do, change nothing
#   bash scripts/watch_ci.sh                        # newest run of build.yml (can be the PREVIOUS
#                                                   # release right after a push; find the new id first)
#
# Run it in the BACKGROUND the moment the tag is pushed. It is silent while things run and prints
# only what it did to heal the run and one final line.
# Exit codes: 0 = shipped, 1 = needs a human (it says why), 2 = still running after --max-minutes.
exec python3 "$(dirname "$0")/watch_ci.py" "$@"
