"""Layout of the Mac download window, read by dmgbuild (see build.yml).

    dmgbuild -s installers/dmg/settings.py "Star Trail CleanR" OUT.dmg

Run from the repository root. The icon positions match the arrow drawn in
background.tiff (make_background.py): move one, move the other.
"""
# dmgbuild runs this file with `defines` set to its -D options.
app = defines.get("app", "dist/StarTrailCleanR.app")  # noqa: F821

format = "UDZO"
filesystem = "HFS+"
# The app is copied with ditto by dmgbuild, which keeps its signature intact.
files = [(app, "StarTrailCleanR.app"),
         ("installers/open_me_first_mac.txt", "Open Me First.txt")]
symlinks = {"Applications": "/Applications"}

background = "installers/dmg/background.tiff"
window_rect = ((200, 120), (660, 488))
default_view = "icon-view"
show_toolbar = False
show_status_bar = False
show_tab_view = False
show_pathbar = False
show_sidebar = False
icon_size = 112
text_size = 13
icon_locations = {
    "StarTrailCleanR.app": (170, 155),
    "Applications": (490, 155),
    "Open Me First.txt": (330, 338),
}
