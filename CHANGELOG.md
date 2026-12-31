# Star Trail CleanR, Version History

---

## v3.37-beta
Red plane lights and flashes are no longer left behind, TURBO pictures are easier to find, and failures now show a message.

- **Fixed: a plane trail could be found but only partly removed,** leaving strips of red wing light and pieces of the red flashes. A trail outlined as one shape now gets one box when the narrower boxes would miss part of it, including both wing lights of one plane.
- **Changed: the "Support" button is now "Tip Jar".**
- **Changed: TURBO picture names are easier to find.** They now start with _TURBO_ or _TURBO_REMOVED_, then your folder name and the date.
- **Fixed: several failures passed without saying anything,** such as a saved mask that could not be read, photos left out of Save frames, or a failed timelapse leaving half a video. Each now shows a message.
- **Smoke tests:** 1,283 passing.

---

## v3.36-beta
TURBO catches faint red plane trails that are too weak to see in any one photo.

- **New: TURBO removes faint red trails by following them from photo to photo.** When short red pieces in three photos in a row line up, it works out where the next one should be and looks there. Red and orange stars, which move with the other stars, are left alone.
- **This takes a little longer:** usually a few seconds, and more on very long sets. It can also use up to about 1 GB more memory.
- **Smoke tests:** 1,257 passing.

---

## v3.35-beta
TURBO catches more dashed and red plane trails. The Frame Range grips now move one at a time.

- **Fixed: TURBO could leave short rows of red dots from a flashing plane light.**
- **Fixed: TURBO could leave dashes that were missed in several photos in a row, or at the very start or end of a trail.** A new shape in the sky now only needs a matching piece in the photo before or after, not both.
- **Fixed: on the Main page, dragging one Frame Range grip could drag the other with it.** Each grip now moves only itself, and the frame count follows.
- **Smoke tests:** 1,252 passing.

---

## v3.34-beta
TURBO catches wide plane trails on quiet nights and gets going sooner. Canon raw photos now get the camera pause warning.

- **Fixed: TURBO could leave a wide plane trail, several lines side by side, on a quiet dark sky.**
- **Fixed: no camera pause warning on Canon raw (CR2) photos.** The app could not read when they were taken. It can now, so it warns you, offers to skip the frames, and puts them in the order they were shot.
- **Faster: TURBO starts counting sooner,** and the button shows "Revving up" with a spinning bar until it does, then "Full throttle!" and the photo count. Clicking it still stops the run.
- **Changed: Edit Mask is greyed out while TURBO runs.**
- **Smoke tests:** 1,252 passing.

---

## v3.33-beta
Timelapse keeps your computer awake and shows how far along it is. TURBO catches long dashed plane trails it used to leave, removes fewer stars on noisy photos, and writes a log. The Mac download is easier to install.

- **Fixed: a long timelapse could stall when the computer went to sleep.** The computer now stays awake while it renders.
- **New: the timelapse bar shows the percent and the frame count,** and tells you if no new frame has arrived for 5 minutes. If the video maker cannot start, you now see that it failed.
- **Fixed: TURBO could leave a long dashed plane trail in a sky full of stars.** The moving stars no longer make TURBO mistake a long line for moving scenery.
- **Fixed: on noisy photos, TURBO could remove stars as if they were short dashes.** A short dash now has to be clearly longer than your stars.
- **New: every TURBO run saves a log in the STC Extras folder.** Send it if TURBO misses a trail or runs slowly.
- **Mac: the download opens as a drag-to-Applications window,** and the Open Me First notes now say what to do if there is no Open Anyway button.
- **Smoke tests:** 1,249 passing.

---

## v3.32-beta
TURBO saves into your cleaned folder, shows you the results, and no longer removes close bright stars.

- **Changed: TURBO saves both pictures into the "cleaned" output folder, with the date in the file name.** There is no Save As window or finished pop-up. The folder, the Removed Trails picture and your star trail open on their own, and Open Cleaned Folder lights up.
- **Changed: the "reverse star trail" is now called Removed Trails.**
- **New: TURBO pictures are never counted as frames.** Later cleans, star trails and time-lapses skip them.
- **Fixed: bright stars sitting close together could be removed as if they were one long dash.** A streak that is in the same place, moved with the sky, in the photos before and after is now left alone.
- **Fixed: TURBO now never changes anything inside your painted foreground mask.**
- **Smoke tests:** 1,238 passing.

---

## v3.31-beta
TURBO catches short bright dashes it used to leave behind.

- **Fixed: a plane or satellite could leave a line of bright dashes in the TURBO picture.** TURBO now measures how long the stars are in your photos and removes a bright, thin streak at least twice that long.
- **Smoke tests:** 1,238 passing.

---

## v3.30-beta
TURBO catches more planes, keeps your stars solid, and now shows you what it took out.

- **New: a reverse star trail with every TURBO run.** It is your middle photo with everything TURBO removed drawn back on, saved beside your star trail picture.
- **Fixed: TURBO could cut star trails into dashes** on some nights when a foreground mask was painted.
- **Improved: TURBO finds more trails.** Blinking red and green plane lights, the second line beside a plane's first, curving trails, broken short pieces and trails over orange sky.
- **New: an "i" after the TURBO and DEEP CLEAN lines** says how each one works.
- **Improved: the other "i" buttons.** They are quieter, open on a click instead of on hover, and there is one for each style.
- **Improved: the main page.** The window opens tall and wide enough to show everything, the Frame Range bar shares a row with How many frames, and the style descriptions are in plain words.
- **Smoke tests:** 1,232 passing.

---

## v3.29-beta
This release fixes a batch of problems found in a careful review of the code. Most are things that only go wrong on unusual folders or after a failed save, but each one could have cost you a clean or a mask.

- **Fixed: folder names with square brackets.** A folder called "Night[1]" used to list photos from a different folder. Folder names are now read exactly as written.
- **Fixed: DEEP CLEAN no longer overwrites another night's photos.** If the output folder already holds same-named pictures that did not come from a clean, the run stops and tells you, instead of replacing them.
- **Fixed: TURBO with mixed 8-bit and 16-bit photos** now combines them instead of stopping. If one photo is a different size, the message names that photo.
- **Fixed: TURBO Save As.** The picture is copied to a temporary name and renamed only when complete, so a failed save cannot damage a picture already there, and a failed save asks again instead of throwing the picture away. A failed or stopped TURBO run now cleans up its temporary folder. Clicking TURBO while the folder is still being read now waits for the Frame Range instead of skipping it.
- **Fixed: Foreground Mask.** A mask that fails to save keeps its warning when you close the window. Choosing "Process the whole frame" now clears every old saved mask, and if one cannot be deleted you are told. A fully painted mask no longer crashes.
- **Improved: ARCHITECTURE.md** brought up to date for the next developer.
- **Smoke tests:** 1,184 passing.

---

## v3.28-beta
This release makes TURBO nicer to finish with and brings the FAQ tab up to date.

- **New: your TURBO picture opens by itself.** After you choose where to save it, the picture opens in your usual image app, on top of the "ready" panel. Open Picture is still there if you want to open it again.
- **Improved: the TURBO ready panel** now says how many frames went in ("276 frames. Made in 2m 58s."), and its note reads "TURBO is fast, not perfect. For the full clean and cleaned frames, use DEEP CLEAN."
- **Improved: the note under the TURBO button** reads "Quick cleaned star trail picture. Doesn't save frames."
- **Improved: the FAQ tab.** The workflow list follows the main page (Choose Your Photos, Create Foreground Mask, Save Your Cleaned Photos, Clean My Stars, Star Trail & Timelapse), there is a short "TURBO or DEEP CLEAN?" question, and one line says how TURBO finds trails.
- **Smoke tests:** 1,163 passing.

---

## v3.27-beta
This release brings TURBO, a fast way to get a finished star trail picture, and teaches DEEP CLEAN to catch more of the long satellite and plane lines. It also fixes TURBO stopping when a finished picture sits in your photo folder, and adds a close button with a save question to the Foreground Mask window.

- **New: TURBO.** One button makes a single star trail picture from your original photos in minutes. It uses no AI: it looks for the plane and satellite lines that show up in only one photo and leaves them out of the picture. It saves no cleaned photos, so use DEEP CLEAN when you want those. When the picture is ready, a Save As window asks where to put it. You can stop it at any time, and it will not let you save the picture inside your photo folder or your cleaned folder, where it could be mistaken for one of your frames.
- **New main page layout.** The bottom of the main page now reads "Clean My Stars" with two big buttons, TURBO! and DEEP CLEAN. The Open Cleaned Folder and Star Trail & Timelapse buttons sit on the heading line, lined up above DEEP CLEAN.
- **Improved: DEEP CLEAN catches more long satellite and plane lines.** After the AI has marked its lines, DEEP CLEAN now also checks each photo against the photos before and after it, and removes any long straight line the AI missed or marked only in part, including faint stretches with gaps in them. On one 222-photo night it found three satellites the AI had missed. It adds about 1.5 percent to a clean's time. It only works on the sky, never the ground.
- **Improved: Gap Fill measures how far the stars moved using the sky only,** so a bright foreground no longer affects it.
- **Fixed: leftover working folders.** The temporary folders the Star Trail tab uses are now cleaned up when a build finishes, when you stop it, when you close the window, and before a new build starts.
- **Fixed: a stray picture in your photo folder.** If a folder is almost all one file type (say 963 JPGs) and one file of another type sits in it, such as a finished star trail saved as Trail_Master.tif, that file is now left out of the count and the run. TURBO used to stop with a long error about sizes not matching. An orange line under the Frame Range says "Will skip 1 file that is not the same type as the rest" and names the file. A mixed folder, or a JPG and TIFF of the same shot, is handled as before. The "frames found" count in Step 1 now matches the count in Step 4.
- **Fixed: the TURBO error message** now says in plain words that some photos are a different size, and it wraps instead of stretching the window wider.
- **New: the Foreground Mask window has the same red X as the main page.** Closing it by the X, Back or the window's own close button closes at once if nothing changed. If you painted and did not save, it asks Save, Don't Save or Cancel.
- **Improved: TURBO.** The Save As window starts on your Desktop. "Made in 1m 8s" replaces "Made in 68 seconds", the notes under TURBO and DEEP CLEAN say what each saves ("No frames saved", "Cleans and saves every frame"), and the ready panel says "cleaned frames".
- **Small: one red.** The quit X and the TURBO Stop button now use the same darker red.
- **Smoke tests:** 1,161 passing.

---

## v3.26-beta
This release adds TURBO, a fast way to get a finished star trail picture, and teaches DEEP CLEAN to catch more of the long satellite and plane lines.

- **New: TURBO.** One button makes a single star trail picture from your original photos in minutes. It uses no AI: it looks for the plane and satellite lines that show up in only one photo and leaves them out of the picture. It saves no cleaned photos, so use DEEP CLEAN when you want those. When the picture is ready, a Save As window asks where to put it. You can stop it at any time, and it will not let you save the picture inside your photo folder or your cleaned folder, where it could be mistaken for one of your frames.
- **New main page layout.** The bottom of the main page now reads "Clean My Stars" with two big buttons, TURBO! and DEEP CLEAN. The Open Cleaned Folder and Star Trail & Timelapse buttons sit on the heading line, lined up above DEEP CLEAN.
- **Improved: DEEP CLEAN catches more long satellite and plane lines.** After the AI has marked its lines, DEEP CLEAN now also checks each photo against the photos before and after it, and removes any long straight line the AI missed or marked only in part, including faint stretches with gaps in them. On one 222-photo night it found three satellites the AI had missed. It adds about 1.5 percent to a clean's time. It only works on the sky, never the ground.
- **Improved: Gap Fill measures how far the stars moved using the sky only,** so a bright foreground no longer affects it.
- **Fixed: leftover working folders.** The temporary folders the Star Trail tab uses are now cleaned up when a build finishes, when you stop it, when you close the window, and before a new build starts.
- **Smoke tests:** 1,145 passing.

---

## v3.25-beta
This release makes the Star Trail tab faster and easier to watch while it works.

- **Faster: Gap Fill now works on several frames at a time.** Before, it used one core of your computer while the rest sat idle. On 12 real 27-megapixel frames it took about 40 percent less time (126s down to 73s), and every picture came out identical to the one-at-a-time version. It only does this when the star step is fixed for the whole run, and it limits itself by free memory.
- **New: "about 3m left" on the Star Trail tab.** The timer now shows an estimate of the time left, counting Gap Fill, saved frames, Growing trail, hot pixel removal and the stacking. It is remembered per frame, so a long run won't make a short one look slow. It says "about" and rounds up.
- **Fixed: the progress bar text was invisible on some Macs.** The Star Trail and Timelapse progress bars now have their own style, so the timer and time left always show.
- **Fixed: the two blue buttons on the main page** ("Open Cleaned Folder" and "Star Trail & Timelapse") now keep a margin around their words.
- **Smoke tests:** 1,094 passing.

---

## v3.24-beta
This is a small release that adds two warnings to the Save frames option on the Star Trail tab and tidies its wording.

- **New: a warning when the saved frames would only be duplicates.** If you tick Save frames to a folder with Normal style, no Smooth, no Brightness change, no Gap Fill and no Growing trail, the app now says "These frames will be duplicates" before it starts. You can pick a style or Growing trail, or choose Save Anyway.
- **Improved: the "folder already holds frames" notice.** It now says you can go back and pick a different folder with Browse, and Go Back is the default button so Enter never replaces your frames by accident.
- **Improved: the hover note on Save frames to a folder** now says each saved frame has your chosen style applied, so you can stack them with Lighten in another program.
- **Smoke tests:** 1,085 passing.

---

## v3.23-beta
This release makes the Star Trail tab tidier and clearer, makes the growing-trail pictures follow the look you pick, and fixes the way the mask screen steps through your photos.

- **New: the growing trail follows your look.** With Save frames to a folder and Growing trail ticked, each picture now shows the trail after that many frames in the style you picked: Comet Mode draws the comet moving, and Fading Ends fades in at the start. Thicken and Brightness apply too. Smooth & Thicken and hot-pixel removal are not applied to these pictures, and Reverse order is ignored.
- **Changed: Save frames to a folder saves every frame in your Frame Range, with your look built in.** The Each frame box is gone. Each saved frame has Comet Mode, Fading Ends, Smooth and Brightness applied (and Gap Fill if ticked), so you can stack the saved frames with Lighten in another program, like After Effects or StarStaX, and get your star trail. With no look picked they are plain copies. Thicken and hot-pixel removal apply to the star trail picture only. Growing trail is the one option under it, and it starts unticked.
- **Fixed: Save frames to a folder ignored the Frame Range.** If the slider said "Using 132 of 446 frames", all 446 were still saved (and Gap Fill worked on all 446). The saved frames and the growing trail now cover only the frames in your range. With no range set, every frame is saved.
- **Fixed: the mask screen jumped around when you stepped through photos.** It listed them in plain alphabetical order (stelle-1, stelle-10, stelle-100), while the run uses number order. It now uses the same order as the run, shows "Photo 3 of 40", steps with the left and right arrow keys (Shift for ten at a time), and skips photos it cannot read.
- **Improved: the Star Trail tab fits the window.** The green bar, the "Create another star trail" heading and the "click the image" hint are gone, the picture shrinks on a short window instead of the labels drawing over it, and the Open buttons hide while a trail is being built. The "will take longer to render" note now sits on the Cleanup and saving line.
- **New: an Open Folder button next to Save to.** It opens the folder your frames are saved to (greyed out until the folder exists), and replaces the Open Frames Folder button that appeared under the progress bar after a build.
- **Improved: clearer wording.** The Length box is narrower, Gap Fill sits on the Smooth & Thicken row, and when Gap Fill is ticked the note says "Gap Fill already does this", with a hover that explains why.
- **Changed: the Timelapse tab opens on Cleaned frames.** If there are no cleaned frames it opens on Original.
- **Smoke tests:** 1,084 passing.

---

## v3.22-beta
This is a stability release. It fixes several cases where cleaning did more or less than it should, and it keeps your 16-bit pictures 16-bit all the way to the end.

- **Fixed: Comet and Fading Ends now keep 16-bit photos at full quality.** They used to turn your 16-bit frames into 8-bit while building the picture. Normal star trails already kept the full depth.
- **Fixed: detections the cleaning step had already thrown out were still being repaired.** A small streak that was rejected as a false alarm could still get patched, changing sky that had nothing wrong with it. Only the detections that are kept are repaired now.
- **Fixed: a small trail next to a much longer one could be thrown away as a fixed object.** The check for static things like buildings and fence posts measured overlap against a cut-down piece of the neighbouring frame, so a small detection inside a long one looked like a perfect match. It now measures against the whole shape. A real fixed object is still removed.
- **Fixed: a batch could be larger than the memory limit allows.** A short last batch was folded into the one before it, so a limit of 20 frames could run 22. Batches are now split evenly and never go over the limit. No batch is ever smaller than 3 frames.
- **Changed: 16-bit repair now compares brightness on the right scale.** The repair step used limits written for 8-bit pictures. In a clean test scene the old limits wiped out bright stars under a repaired trail. On real photos I could not make it happen, so you may not see a difference. Nothing changed on the real frames I checked.
- **Privacy note in the README now matches the app.** For a photo the app cannot read, an opted-in crash report can include that one photo's file name, never where it is stored.
- **New: the smoke tests also run on Windows before every release.** Three Windows-only test failures had only shown up after a release was already started.
- **Smoke tests:** 1,066 passing.

---

## v3.21-beta
This release tidies the main page and the Star Trail, Timelapse and finish screens, gives the window a white look on Mac and Windows, and fixes a few cases where a stopped run or a crash report said the wrong thing.

- **Changed: the main page is now three steps.** 1. Choose Your Photos (folder and how many frames to clean), 2. Create Foreground Mask, 3. Save Your Cleaned Photos (folder, format and quality). The two notes above the buttons are now one quiet block, and Reset to Defaults is a small link.
- **Changed: the mask step explains itself.** It now reads "Create a rough mask to keep the software focused on cleaning the stars."
- **Improved: the Star Trail tab.** Gap Fill sits right beside Smooth & Thicken, with a "Cleanup and saving" heading above the hot pixel and save boxes. The Smooth & Thicken note now says "Off while Gap Fill is on", or "Gap Fill was already applied while cleaning" when your cleaning run did it.
- **Improved: the Timelapse tab.** It shows how long your video will be first ("Your video: about 12 seconds long"), and the quality choices read Standard: for sharing, High: for editing, and Maximum: biggest files.
- **Improved: the finish screen.** The spacing is tighter and the share lines are smaller and quieter, so the results and buttons stand out.
- **Changed: a white window on Mac and Windows**, even when your computer is set to dark mode.
- **Fixed: stopping at an unreadable photo said "Cleaning Complete".** It now says "Run Stopped" with an orange bar showing how many frames were cleaned.
- **Fixed: Gap Fill is switched off when your source is the original photos.** It works on cleaned frames only, and the tab says so instead of building a wrong stack.
- **Safer crash reports.** The unreadable-photo report no longer carries your folder path, and a crash report no longer carries folder names.
- **Smoke tests:** 1,046 passing.

---

## v3.20-beta
This release moves Gap Fill and hot pixel removal to the Star Trail tab so cleaning is faster, adds a way to save your frames to a folder, and fixes two cases where Gap Fill drew wrong marks.

- **Changed: Gap Fill and Remove hot pixels moved to the Star Trail tab.** They are no longer on the main page, so cleaning takes less time. Tick them on the Star Trail tab when you build your star trail. A star shows which options take longer to render.
- **New: Save frames to a folder.** On the Star Trail tab, tick it to save your frames to a folder you pick. It starts in a folder called star_trail_frames inside your cleaned folder. Choose **Each frame** to save a copy of every frame, gap-filled if Gap Fill is ticked. Choose **Growing trail (image sequence for a time-lapse)** to save one star trail picture per frame, each with the frames so far stacked, in a folder called accumulation. Your own frames are never changed, and the app asks before replacing frames already in a folder. Asked for by Francesco Gerardi.
- **Improved: Gap Fill is steadier.** It measures how far the stars move on about 20 pairs of frames across the whole run, then uses that one measurement for every frame, so each frame is filled the same way.
- **Fixed: Gap Fill could smear stars near a plane trail.** It followed the star motion using the next original photo, and a trail in that photo confused it. It now follows the motion in the cleaned frames.
- **Fixed: Gap Fill drew ticks and wobbly lines when something big and bright moved in the frame**, such as a flag flapping on a pole. Only star-sized dots now count when it measures the star motion.
- **Improved: Smooth & Thicken turns off while Gap Fill is ticked**, since Gap Fill already fills the gaps.
- **New: the top bar pulses and says "Cleaning in progress"** while a run is going.
- **Changed: the main page Reset button now says Reset to Defaults.**
- **Safer saving.** A save folder that holds your own photos (your originals or your cleaned frames) is refused with a plain message, so a save can never replace them. Frames left in a folder from an earlier run are no longer mixed into the new star trail. If some frames cannot be saved, the app says how many instead of reporting success. An unreadable first frame no longer stops Gap Fill.
- **Smoke tests:** 1,036 passing.

## v3.19-beta
This release adds Gap Fill, finds many more stuck hot pixels, and tidies the Timelapse and Star Trail tabs.

- **New: Gap Fill.** An optional box on the main page. It fills in the small gaps between stars in each cleaned frame, so star trails come out smooth and solid instead of dotted. It is off until you tick it.
- **Improved: hot pixel and colored speck removal now looks at the whole run.** Before, each batch of frames was checked on its own and a stuck pixel could slip through in some batches. Now a map is built from photos spread across the whole run, and the specks are removed from every photo before Gap Fill. On our test sets this caught nearly all of the specks we had marked by hand. Slow stars and the pole star are left alone, so a bright star is not mistaken for a stuck pixel.
- **Improved: the Star Trail tab uses the same whole-run speck finder.** Its "Remove hot pixels" box now catches the specks the old finder missed on bright skies.
- **Improved: the Star Trail tab greys out steps your cleaning already did.** If you cleaned with hot pixel removal or Gap Fill, the matching boxes on the Star Trail tab are greyed out with a short note, so nothing is done twice. Cleans made before this version have no note, so nothing is greyed for them.
- **Improved: the time estimate is more honest.** It now counts Gap Fill and hot pixel removal, and it saves what your computer actually measured for the next run, instead of a guess that could drift far too fast.
- **New: Reset button on the main page.** It puts the page back to its starting state: empty folders, 20 frames, JPG, no boxes ticked. It never touches a file on disk.
- **Improved: Timelapse and Star Trail tabs.** Clear headings, dropdowns sized to their contents, and a plain "your star trail is ready" state. Smoothing now sits beside Quality with a small blue "i" that explains it. While a movie or star trail builds, the progress bar carries the status text, so the window no longer grows and squeezes the picture over the controls.
- **Improved: the mask message sits on the mask row.** "Select an input folder first" now appears next to the mask button you pressed.
- **Fixed: tooltips could draw as a black bar on some Macs.** Tooltip colors are now set explicitly, and the two tips on the preview pictures were removed.
- **Smoke tests:** 1,018 passing.

## v3.18-beta
This release protects your original photos, shortens the wait at the finish screen when you clean only part of a folder, and makes several screens easier to read.

- **Fixed: cleaned frames could be written over your originals.** Cleaned frames are saved under the same names as your photos, so picking your photo folder as the output folder would have replaced them. The app now refuses that folder before anything is written, and tells you to pick a different one.
- **Improved: the finish screen arrives much sooner when you clean part of a folder.** The before picture used to be built from every photo in the folder. It now uses only the frames you cleaned.
- **Changed: warnings about camera pauses are plainer.** A pause near the start or end of your set asks whether to skip those frames, with Yes and No. A pause in the middle gets a short note. The warning follows the frames you have selected.
- **Improved: clearer screens.** The finish screen shows that your files are saved and puts Open Cleaned Folder at the top. The Frame Range bar says how many frames are skipped and used. Buttons you can click no longer look grayed out. The Star Trail and Timelapse tabs name their sources "Cleaned frames" and "Original uncleaned frames", and nothing is cut off when that window is narrow.
- **Removed: the Second ScrubbeR setting.** It ran the trail detector a second time on each photo turned upside down, and the current AI no longer needs it. If you had it switched on, cleaning now does the single normal pass.
- **Smoke tests:** 962 passing.

## v3.17-beta
This release makes the Star Trail speck cleanup work on 16-bit photos, makes the app switch between Light and Dark without restarting, and uses less memory on busy batches. It also replaces several silent failures with clear messages. Thank you to the users whose reports showed us these. Cleaned frames are unchanged: in our memory tests, every cleaned photo, mask and outline file came out identical to the version before (480 files).

- **Fixed: "Remove hot pixels & colored specks" did nothing on 16-bit star trails.** With 16-bit photos the checkbox was ignored without a word, and the star trail was saved with the specks still in it. It now cleans 16-bit star trails the same as 8-bit ones.
- **Fixed: the Foreground Mask editor lost your painting when the mask could not be saved.** If the output folder could not be written to, the editor closed with no message and the painting was gone. Now a message names the folder and what to try, and the editor comes back with your painting still in it.
- **Fixed: the Timelapse tab crashed when the output folder could not be written to.** Now, if you click Create Timelapse and the folder is locked or blocked, a box appears that names the folder and says what to try: pick a different Output Folder, or on a Mac allow Star Trail CleanR under Privacy & Security, Files & Folders. The timelapse does not start. Just looking at your saved videos, or opening the folder, no longer tries to create anything, so those can't fail this way.
- **New: photos that are only in the cloud are called out.** Photos that Google Drive, OneDrive or Dropbox have not downloaded to your computer cannot be opened. Before a run, the app now tells you how many there are and how to download them (Google Drive: Available offline; OneDrive: Always keep on this device), instead of stalling.
- **Changed: switching the Mac between Light and Dark no longer restarts the app.** It used to close and reopen on its own, which could lose a running job. The app now recolors itself in place, including during a run.
- **Improved: busy batches now need less memory.** Detections and finished trail masks are now held as small pieces instead of whole-photo arrays. On our busiest 22 megapixel test stretch, a batch now needs about 60 percent less memory with 16-bit TIFF photos and about 73 percent less with JPG. Other sets need the same or less. Every output file was identical.
- **Improved (anonymous, opt-in): the usage report counts offered updates that were declined.** This helps us tell whether someone who stayed on an old version was ever offered the new one. Nothing is sent unless you opted in to the usage report.
- **Smoke tests:** 947 passing.

## v3.16-beta
This release fixes a crash on Macs with less memory when cleaning photos from high-megapixel cameras. Thank you to the user whose crash report showed us the problem. Cleaned frames are unchanged: on our test frames the AI found exactly the same trails as before.

- **Fixed: cleaning stopped with a crash on some Macs with high-megapixel photos.** A MacBook Air cleaning 42 megapixel Sony RAW photos ran out of graphics memory and the run stopped. The AI cuts each photo into small squares, and the app was handing all of them (about 176 for a 42 megapixel photo) to the graphics chip at once. It now hands them over 16 at a time. In our test at that photo size, the most graphics memory used went from about 17 GB down to about 2.3 GB, with the same trails found and no loss of speed. If a computer still runs short, the app tries smaller groups, and as a last resort finishes the batch on the processor (slower, but the run completes) instead of stopping.
- **Smoke tests:** 900 passing.

## v3.15-beta
This release adds a Quality choice to the Timelapse tab, for anyone who wants a bigger, more detailed video to edit further.

- **New: a Quality choice on the Timelapse tab.** Standard (about 30 Mbps) stays the default and keeps dark sky and clouds clean for sharing. High (about 60 Mbps) and Maximum (about 100 Mbps) keep more detail for anyone who edits the video further, at a much bigger file: on 3 seconds of 4K night frames, 9.9 MB, 27 MB and 46 MB. A short clip can run a little above its number. Facebook, YouTube and Instagram re-compress uploads, so the extra is lost there. Thank you to the timelapse photographer who asked for it.

## v3.14-beta
This release fixes blotchy dark sky and blocky clouds in timelapse videos, and makes Smooth & Thicken cleaner: no bright dots at the start of a trail, and no beads when the stars move far between frames. Thank you to the workshop attendee whose timelapse showed the spotting; that report is why the video fix is here.

- **Fixed: timelapse videos had blotchy dark sky and blocky clouds.** A user saw dark gray spotting in a timelapse. On dark night sky the old fixed 15 Mbps setting smoothed the sky's natural fine texture into soft patches and showed square blocks in moving clouds and dark ground. The Timelapse tab now holds a steady high quality and is only capped at 30 Mbps, and the extra grain it used to add is gone because it only wasted space. Files are larger, about 2.5 times in our test on a noisy night sequence (9.9 MB against 3.9 MB for 3 seconds of 4K), and rendering takes about 40% longer. To get the clean look in an older timelapse, render it again from the original photos.
- **Fixed: Smooth & Thicken left a bright dot at the start of each trail.** The first two frames entered the stack as a one-frame and a two-frame average, which are brighter than every three-frame average after them. The stack now begins at the first full three-frame average. The first frames still count inside it.
- **Improved: Smooth & Thicken closes the beads between widely spaced frames.** When the stars move further between frames than the blur can bridge, each frame used to leave its own faint bump along the trail. Smooth now checks how far the stars move and, only when the gap is too wide, builds in-between frames from the real frames so the trail is continuous. When the gap is small nothing changes. This takes noticeably longer on those sequences (about 19 minutes for 350 frames on a 12-core Mac instead of about 1 minute); the hover text says so.

## v3.13-beta
This release makes the Mac app tell an older Mac why it cannot open, renames Trail Smoothing so its name says what it does, and tidies the hover text on the Star Trail tab. Thank you to the user whose Mac would not open the app; that report is why the Mac message is here. Cleaned frames are unchanged: every cleaned photo of a full 1,524-photo run came out identical to the version before.

- **Fixed: on an older Mac the app did nothing when you opened it.** A user on macOS Catalina (10.15) double-clicked the app and nothing happened, with no message. The Mac app now says which macOS it needs: macOS 15 (Sequoia) or newer. On an older Mac, macOS itself shows "You can't use this version of the application with this version of macOS" when you open it. The Mac download buttons on the website and the "Open Me First" note in the download say the same. (A Mac on macOS 12 to 14 might have worked; if you are on one of those and it runs, please tell us so the number can come down.)
- **Changed: Trail Smoothing is now called Smooth & Thicken.** The blur that joins the dots of a trail also makes the trail wider, which "Trail Smoothing" did not say. Only the name on screen changed: the choices (Off, Light, Medium, Strong), what they do, the "Will take longer to render" note and your saved settings are all as they were.
- **Improved: the hover text on the Star Trail tab is short.** The hover text on Smooth & Thicken was one line about 1,240 points wide on a 1,496 point screen, and the Comet Mode and Fading Ends ones about 900. They now wrap into short lines, 314 to 378 points wide, and say the same things about the ground and the normal star trail saved next to the result.
- **Fixed: the label column on the Star Trail tab cut off "Smooth & Thicken".** The column is now as wide as its longest label needs in your computer's own font, also at larger font sizes, and every row still lines up.
- **Faster: the crossing-trail steps measure each shape from its outline.** The steps that decide whether a blob is two trails crossing used to fit the tightest rotated rectangle to every pixel of the blob. They now fit it to the blob's outline, which gives the same rectangle and is 14 to 17 times faster at that one measurement. That is about 0.7 percent of a full run, so it is a small gain. We checked it against the old way on 6,491 real and synthetic shapes (no decision changed at either threshold), on every cleaned photo of a 1,524-photo run, and on 69 crossing frames from three sets (Alabama Hills, Spain and Lake Mead): all identical.
- **Smoke tests:** 883 passing.

## v3.12-beta
This release adds Trail Smoothing to the Star Trail tab, a gentler way to get a smooth, continuous star trail, and it makes the hot-pixel option on that tab about 40 percent faster. It also warns you before a run if your photos have a long pause in the middle or a file name that looks like an accident. The cleaning engine is untouched, so cleaned frames are exactly as they were in v3.11.

- **New: Trail Smoothing on the Star Trail tab (it replaces Trail Thickness).** Every photo is softened with a round blur before the trail is built, so a dotted trail becomes one continuous soft line. Choose Off, Light, Medium or Strong. It works with Normal, Fading Ends and Comet Mode, in 8-bit and 16-bit, and the ground stays exactly as sharp as in your normal star trail (it is put back from the unsmoothed stack, using your foreground mask when you painted one). The blur size scales with the width of your photos, so Medium looks the same on a 20 megapixel and a 45 megapixel camera. Because every photo is read and softened, it takes longer than a normal trail, and the tab says so next to the choice. A smoothing step used to take about 1.2 seconds per photo on a 20 megapixel JPEG; it now takes about 0.25.
- **Improved: Fading Ends and Comet Mode.** "Tapered Ends" is now called Fading Ends, and its Taper Length is now Fade Length. Comet Mode and Fading Ends share one Length choice: Short, Medium or Long (Long is the old Max for Comet Mode). Picking Fading Ends sets Length and Trail Smoothing to Medium.
- **New: a warning before the run if there is a long pause between your photos.** If the gap between two photos is unusually long (a battery or card swap), an orange note under the Frame Range line names the photos on either side of the gap and the usual gap between photos. It only warns. It never reorders or drops a photo, and it stays quiet when any photo has no shutter time to go by.
- **New: a warning before the run about file names that look like accidents.** A name such as IMG_6616.jpg.jpg (a doubled extension), or one ending in "copy", "(1)" or "-edited", is listed in the same orange note. One stray edited frame can leave permanent marks on a lighten-based star trail, so it is worth knowing before a long run. It only warns and never skips a file.
- **Faster: "Remove hot pixels & colored specks" on the Star Trail tab is about 40 percent faster, with identical results.** On 200 real 20 megapixel photos it went from 1 minute 35 seconds to 54 seconds. About 60 percent of one step was waiting on the disk, and each photo was opened about five times. Photos are now read a few ahead while the computer works on the current one, and several photos are judged at once. The same output files came out as before. The Star Log now shows how long each step of this option took.
- **Improved: Trail Smoothing no longer needs a huge amount of memory on very large photos.** It makes fewer full-size copies (about 15 percent less memory in a 12 megapixel 16-bit test, same picture). Before it starts it also checks how much memory is free, and if a very large photo's working copies would not fit, it builds the trail in horizontal strips instead. That takes longer but gives the same picture, and the Star Log says when it happens.
- **Smoke tests:** 871 passing.

## v3.11-beta
This release fixes a freeze that could stop a long run at the start of batch 2, and adds a little more speed in the crossing-trail steps. Thank you to the user who reported the freeze and worked out the cause. Cleaned frames are unchanged: on four test sets every cleaned frame and every mask file came out byte for byte the same as with v3.10.

- **Fixed: a run could freeze at "Batch 2" and never finish (seen on Windows with about 900 large JPG frames).** The app only read the engine's error messages after the engine had finished. Some JPG files make the image library print one warning per frame it cannot decode (the engine then reads those frames another way, so the cleaning itself was fine). About 20 frames of warnings fit in the small pipe between the app and the engine, so batch 1 finished, and during batch 2 the pipe filled, the engine stopped to wait, and the app waited for the engine, so neither moved and the engine used no processor time at all. The app now reads the engine's messages the whole time it runs, so the pipe can never fill. If a batch really does fail, the crash report still carries the engine's first and last 300 lines of messages. A new test floods a stand-in engine with 20,000 warnings and fails if the run ever hangs.
- **Faster: the crossing-trail steps.** Outlines that get dropped are now counted inside their own small box instead of across the whole picture (a test batch from one set went from 1.3 seconds to 0.03 seconds for that step). The line search in the crossing step now tries all 180 angles at once, and the tangle check reuses its answer when it sees an identical blob (that set's crossing step went from 3.4 seconds to 2.5 seconds and the tangle check from 0.72 seconds to 0.13 seconds).
- **New: finer timers.** The timing table now also shows the inside of the crossing-trail steps, so the next speed-up can be aimed at the real cost.
- **Behind the scenes:** each release now moves the project's main page on GitHub forward to match what shipped, so the version history link in the About tab and the NVIDIA setup guide link always work.
- **Smoke tests:** 822 passing.

## v3.10-beta
This release is about speed one more time, and about the app being able to say where its own time goes. Cleaned frames are unchanged: on four test sets (RAW to JPG, RAW to 16-bit TIFF and two JPG sets) every cleaned frame and every mask file came out byte for byte the same as with v3.09. All tests ran on a Mac using its graphics chip. Windows and Linux were not measured.

- **Faster: whole batches are 7 to 15 percent faster.** The same batches, run back to back with v3.09 and with this version: 34s down to 29s on 8 JPG frames of an aurora sequence, 24s down to 22s on 8 JPG frames of a Joshua Tree sequence, 61s down to 54s on 6 RAW frames written as JPG, and 61s down to 57s on the same 6 RAW frames written as 16-bit TIFF.
- **Faster: removing the false alarms from fixed objects.** Before a detection that repeats in nearby frames is thrown out as a fixed object, the app checks whether it is much brighter than the sky around it (a real bright trail is kept). That check used to measure across the whole picture for every detection. It now looks only around the detection. The step went from about 2.1 seconds to 0.2 seconds on a trail-heavy set, with the same answers.
- **Faster: finding each trail's outline.** Several steps found the edges of every detection by scanning the whole picture. Each detection now remembers the tile it was found in and the app looks only there. The same trick speeds up the step that removes phantom dotted lines, and the step that tidies crossings (its angle sorting is now done in one calculation instead of pair by pair).
- **Faster: saving frames on a Mac.** The app stamps its name and version into each cleaned file's Finder comment. It used to start a separate AppleScript for every frame. It now stamps the whole batch in one go (and falls back to one file at a time if that ever fails). Saving a batch took 0.8 to 1.8 seconds instead of 1.9 to 3.5 seconds. The stamped comments are identical.
- **New: the app now measures itself.** Every step that can take real time records when it ran, what it did and how long it took, and the timing table printed after each batch shows them, with a line for how much of each stage is still unexplained. The unexplained share of a batch went from 12 percent to 2 to 3 percent while finding these.
- **New: a run timing block in the Star Log.** The saved Star Log only keeps the first 50 and last 100 lines of a run, so for a long run it used to hold the timing of just one batch. The Run Summary at the top now adds up every batch and says, in plain words, where the whole run's time went: the computer (cores, memory, graphics or processor), each stage's time and share, the biggest steps with a sentence saying what each is for, and what the steps did. It holds only numbers and step names, never file names or pictures.
- **New: the anonymous usage report (only if you opted in) now carries where the time went.** Whole seconds per stage, the number of batches, your processor core count and memory size. Nothing else was added: no pictures, file names or folder names. This lets us explain a slow run without guessing.
- **Smoke tests:** 811 passing.

## v3.09-beta
This release is about speed once more, plus a rewrite of the text on the summary screen. Cleaned frames are unchanged: on four test sets and on a real 20-frame batch, every cleaned frame, every mask file and the saved stuck-pixel map came out the same as v3.08. Timed on one Mac using its graphics chip. Windows, Linux and Nvidia cards were not timed.
- **Faster: a 20-frame batch of 22 megapixel JPG aurora frames took about 80 seconds with v3.08 and about 67 seconds with this version**, 14 percent less engine time (70 seconds down to 60). All 20 cleaned frames were identical.
- **Fixed: the image-processing library was running on one processor core.** The AI library the app uses switches off multi-core use in OpenCV, the library that does the app's filtering and trail labelling, the moment it is loaded. The app now switches it back on after the AI library is loaded. Labelling the separate trail pieces in a frame is about 26 times faster, so the static-pixel filter's first pass went from 1.9 seconds to 0.2 seconds per batch, and the small-piece filter from 1.9 seconds to 0.2 seconds. A machine with more cores should gain more, and the same switch-off happens on Windows and Linux, but I only measured one Mac.
- **Faster: the stuck-pixel search is 15 to 74 percent faster.** It used to run the expensive brightness test over the whole picture for every frame, then the cheap colour test. A pixel is only kept if it passes both, so it now runs the colour test first and the brightness test only in the small patches around pixels that passed. On the 20-frame batch that step went from 5.9 seconds to 3.1 seconds. It finds exactly the same pixels, and when most of a picture is strongly coloured it falls back to the old search.
- **Improved: the summary screen.** The "Ready for the fun part!" text now says your star trail is already saved, and points you to the before-and-after video below it and to the next tab. The extra "Click thumbnail to watch" line beside the video is gone, since the play button says it.
- **Smoke tests:** 785 passing.

## v3.08-beta
This is a small speed release, again in repair. Cleaned frames are unchanged: on four test sets (RAW to JPG, RAW to 16-bit TIFF and two JPG sets) every cleaned frame and every mask file came out byte for byte the same as v3.07. Timed on one Mac using its graphics chip. Windows, Linux and Nvidia cards were not timed.
- **Faster: repair is 14 to 30 percent faster.** Repair takes the brightest colour channel of each pixel about a dozen times per trail piece, and numpy's way of doing that was slow on these small patches. Taking the maximum of the three channels directly is about 13 times faster per call and gives the same values. The step that measures how far the stars moved between neighbor frames also compared every candidate star pair with every other in a Python loop; one array comparison now finds the same neighbors (that step went from 3.8s to 2.0s on 8 JPG frames).
- **Faster: whole batches are 3 to 9 percent faster.** 35s down to 32s on 8 JPG frames of an aurora sequence, 27s down to 25s on 8 JPG frames of a Joshua Tree sequence, and 61s down to 59s on 6 RAW frames. The gain is small on its own.
- **Together with v3.06 and v3.07:** a 20-frame batch of 22 megapixel JPG frames from the aurora sequence took 186s with the v3.05 code and 97s with this one, 48 percent less, and all 20 cleaned frames were identical. Runs that use the processor instead of a graphics chip gain less, because the AI step is most of their time and it is unchanged.
- **Smoke tests:** 771 passing.

## v3.07-beta
This release is about speed again, in the parts of a run that are not the AI. Cleaned frames are unchanged: on three test sequences (a RAW set and two JPG sets) every cleaned frame and every mask file came out byte for byte the same as v3.06. Timed on one Mac using its graphics chip. Windows, Linux and Nvidia cards were not timed.
- **Faster: whole batches are 19 to 43 percent faster.** The same batches, run back to back with the v3.06 code and with this one: 79s down to 64s on 6 RAW frames, 51s down to 36s on 8 JPG frames of an aurora sequence, and 46s down to 26s on 8 JPG frames of a Joshua Tree sequence.
- **Faster: repair is 38 to 73 percent faster.** Two steps of repair did the same large piece of work for every star or every trail pixel. The step that measures how far the stars moved between neighbor frames compared the whole area against each star, once per star, and now looks only at the star itself (4 to 9 times faster). The step that restores dark ground under a trail worked out a per-pixel median over the whole area around the trail, and now works it out only where the trail is (3 to 6 times faster).
- **Faster: finding trails, apart from the AI itself, is about 15 percent faster.** Removing duplicate trail outlines and removing phantom dotted lines in empty sky both did whole-frame work for every outline or detection. They now work inside each one's own box, and the phantom step builds its working pictures faster (that step went from 8.3s to 5.3s on one batch).
- **Faster: frames are read three at a time.** The frames of a batch used to be read one after another before anything else started. They are now read three at a time and handed over in the same order, so nothing downstream changes. Reading 22 RAW frames went from 18.9s to 7.1s, and 22 JPG frames from 3.3s to 1.25s. How much a slow or external drive gains was not tested.
- **Faster: stuck-pixel repair on RAW and 16-bit TIFF frames.** It used to read every frame off the drive a second time (for a RAW frame, decode it a second time). It now uses the frame already in memory. That step went from 8.1s to 3.0s on 6 RAW frames.
- **Fixed: black spots on an 8-bit frame in a mixed batch.** When a folder holds mostly 16-bit frames and a few 8-bit JPGs, the stuck-pixel repair read the 8-bit file back at its own depth and painted its stuck-pixel spots black. It now paints them from the surrounding pixels like every other frame. I reproduced this on a test frame, not on a user's folder.
- **Processor-only runs gain less than graphics-card runs.** When the AI step runs on the processor it is most of the time, and this release does not change it. On a 3-frame processor-only test the whole run was about 5 percent faster than v3.06 (110s down to 104s, with the machine busy with other work, which slows the AI step too).
- **Smoke tests:** 763 passing.

## v3.06-beta
This release is about speed. Cleaned frames are unchanged: on the test sequences every cleaned frame and mask came out byte for byte the same as before. Timed on one Mac with nothing else running. Windows and Linux were not timed.
- **Faster: runs on the processor are about 3 times faster.** When a run does not use a graphics card (Windows without the GPU pack or without an Nvidia card, Linux, Intel Macs), the AI step that finds the trails was limited to one processor thread, because the AI library sets that when it loads. The app now lets it use up to 6 threads (never more than the machine has, minus two kept free). On a processor-only test, 3 frames took 4m 43s before and 1m 28s after on one sequence, and 3m 29s before and 1m 01s after on another. Runs that use a graphics card (Nvidia, or the Mac's graphics chip) are not changed. The log says "Processor run: AI step using N threads" when this applies.
- **Faster: repair is 33 to 45 percent faster.** Repair did several whole-frame passes for every trail piece. It now works only inside the box around each piece. Same pixels come out.
- **Faster: the stuck-pixel search is about a third faster and uses less memory.** It answers the same two questions with whole-number arithmetic on the 8-bit data instead of decimal arithmetic on full-size copies. The map it produces is identical, which was checked pixel for pixel, including at the exact edge of both tests.
- **Improved: the run log shows where repair spends its time**, so a slow repair can be traced to a part instead of an unexplained total. A line marks any time still unaccounted for.
- **Not changed:** the first and last frame of a run use a random grain in their repair, so two runs of the same frames can differ slightly there. That was already true and is unchanged.
- **Smoke tests:** 727 passing.

## v3.05-beta
This release fixes one thing: the Apple Silicon Mac download of v3.04-beta could not be opened. Nothing in the cleaning, the Star Trail tab or the Windows and Linux builds changes. Tested on the real v3.04 app on one Mac, not yet on a fresh download.
- **Fixed: "StarTrailCleanR is damaged and can't be opened" on Apple Silicon Macs.** The v3.04-beta Apple Silicon app went out without its signature seal. While the app was being built, the signing step stopped on leftover build files that two of the libraries we use had included, the build reported a warning and carried on. macOS told anyone who downloaded that build from the website that the app was damaged, and downloading it again gave the same result. The build now removes those leftover files (debug symbols and compiler object files, none of them used when the app runs) and seals the app. People who updated to v3.04 from inside the app were not affected, and the Intel Mac download was sealed correctly.
- **Improved: a build without a valid seal can no longer be released.** The build now stops if the app cannot be sealed, and a new check opens the finished disk image, the file you download, and fails the build unless the app inside is sealed. Before this, nothing looked at the signature, so the fault went out unnoticed.
- **Unchanged:** the app is still not notarized by Apple, so the first time you open it macOS shows its usual security warning. The steps in "Open Me First.txt" on the disk image still apply.
- **Smoke tests:** 706 passing.

## v3.04-beta
This release is about the Star Trail and Timelapse tabs and about choosing which frames a run uses. Tested on a handful of sequences and on an Insta360 camera's frames, not on a fresh camera.
- **New: Tapered Ends star trail style.** On the Star Trail tab, pick Tapered Ends and each trail fades in over the first part of the sequence and fades out over the last part, while the middle stays at full brightness. A Taper Length choice (Short 10%, Medium 20%, Long 30% of the frames at each end) scales it from 100 frames to 1,000. The fade is done in light stops, so the ramp looks even. It needs at least 10 frames. The fade shows best on the sparse parts of the sky, such as the short inner rings near the pole. Where the sky is crowded, a faded end is hidden behind the bright middle of a neighboring trail.
- **Improved: the Star Trail style options sit under the style you pick.** The three styles are on one row. Under them, one row shows only the options of the style you chose (Trail Length and Reverse order for Comet Mode, Taper Length for Tapered Ends). The tab keeps the same height whichever style is picked, so the caption no longer runs over the picture on a laptop screen.
- **New: a Frame Range bar on Step 4.** The same two-grip bar the Star Trail and Timelapse tabs have, so you can leave out frames at either end. A stray shot at the start of a folder (a different lens, a test frame) no longer has to be moved out by hand. The dropdown number and the bar are one selection. A line names the first and last file that will be processed.
- **Improved: the mask editor opens on the first frame the run will use**, not on the first file in the folder.
- **Fixed: a run skipped frames twice.** When the Frame Range left out frames at the start, the run counted those frames again. It now counts them once.
- **Fixed: the bottom buttons of the window could be cut off** when the Frame Range row appeared, and **a typed frame number snapped back to a list value** when the folder changed (10 or 185 became 250).
- **New: Insta360 .insp frames are accepted.** An .insp file is a JPEG with the camera's own data added. It is now an accepted frame type, and when an .insp source is cleaned to JPG, the camera's original header and trailer are copied onto the cleaned picture byte for byte. Every other source is unchanged. Checked on real 11904 by 5952 frames through the full engine.
- **Fixed: the Star Trail preview stayed blank for very large cameras.** Qt refuses to load any picture over 256 MB (about 67 megapixels), so the preview and the Timelapse poster stayed empty for an 11904 by 5952 camera even though the trail was written. The limit is raised to 2 GB.
- **Improved: Star Trail and Timelapse can be opened before cleaning.** The Setup button works as soon as the folder has images and opens the window on the original frames. The Cleaned source is grayed out until a run has written frames. Original-only builds no longer look for a cleaned shot list that does not exist.
- **Improved: wording.** "Frames" for the individual shots and "image" only for a finished picture, in the Step 1 and Step 6 text, the empty-folder and unreadable-file messages, the skipped-frames dialog, the FAQ and the "Will clean N frames" line.
- **Smoke tests:** 699 passing.

## v3.03-beta
This release is about trails that cross. With more satellites in the sky, two or more trails crossing each other is getting common, and the cleaner handled only the simple cases well (an X or a T). Tested on three sequences, with a finished cleaned result checked by eye on one of them, not on a fresh camera.
- **Improved: where trails cross, each trail now gets its own thin rectangle.** The detector often outlines a tangle of crossing trails as one connected shape. The older splitter could cut an X or a T but left a K, an L, a V, three or more trails through one point, and two parallel trails stuck together. The new step finds each straight line in the shape in turn, keeps the part of the outline along that line, and draws one rectangle for it (the line, its length, and the width of the detector's own outline plus 10%). Pieces of the same trail that the detector split at the crossing are joined back into one, so the app no longer re-runs the detector there and adds fat extra boxes. On drawn test shapes (X, K, V, L, T, stars of three to five lines, a grid) it found every line (50 of 50, against 41 of 50 before). On 12 Lake Mead frames compared with the reviewed trails, the share of each reviewed trail covered went from 0.77 to 0.84, no reviewed trail was missed (2 were before), and the number of boxes dropped from 53 to 44. On 16 Spain frames with crossings it went from 0.80 to 0.85, and the whole Alabama Hills sequence cleaned without problems when judged by eye.
- **Limits:** a gentle bend (a plane that turns about 20 degrees) and a fork that is nearly straight are deliberately left as one shape, so a crossing at a very shallow angle where the two lines only meet end to end is not cut. The boxes follow the detector's outline, so on some sequences they are still wider than a hand-drawn box (about 1.4 times the area on Spain). Several trails that run through one crossing are still sometimes covered by two boxes instead of one. The repaired result was checked by eye on one full sequence only. If a crossing looks worse than before, the engine option `--no-peel-crossings` turns the new step off.
- **Improved: the run log records every cut.** Each crossing that is cut is logged with its position, the number of lines found, the trail width and the angle between the arms.
- **Smoke tests:** 661 passing.

## v3.02-beta
This release is about plane and satellite trails that survived cleaning. Every item below was found on a real sequence, fixed, and checked by looking at the cleaned pictures. Tested on four sequences (an aurora sequence, an 80-second desert sequence, a winter preserve sequence and a lakeside tree sequence), not on a fresh camera.
- **Fixed: short plane dashes along the horizon were being thrown away as "ground".** The filter that drops marks outlining trees or a roof edge also dropped any short mark near dark ground that it could not test, and a short plane dash looks exactly like that. On a 572-frame aurora sequence this removed 1,979 pieces in the horizon band before the repair ever saw them. A mark the filter cannot judge is now kept. This problem shipped in v3.0-beta.
- **Fixed: a plane's moving white dashes were dropped as "stars".** A plane's strobe dash is about the size of a star streak, so the star-size rule threw it away and it left a dotted line in the finished star trail. The cleaner now checks the neighboring frames: a star shows up again about a pixel away, and a plane's dash has moved many pixels. A small, non-red piece with no partner nearby in the neighbors is kept and cleaned. On a lakeside sequence this removed a dotted line of 13 dashes. Limits: a dash that moves only a few pixels from frame to frame still looks like a star and is left alone, and where a cleaned dash crosses a bright star streak the streak can show a small gap.
- **Fixed: a plane's small red light could be dropped as a star.** The red-light test judged the middle color of the whole detection outline, which is mostly dark sky around a thin red core. It now also counts clearly red pixels directly, and the later small-piece filter uses the same test. On one sequence a plane's red dotted line (15 frames) left 172 red pixels in the cleaned frames; it now leaves none. The test never makes something that counted as red stop counting. Limit: an unusually orange star could now be kept as a "red light"; none was seen in 35 frames of that sequence.
- **Fixed: a long plane line was cut in the middle.** Where a long plane line was detected as several pieces, the crossing fix treated the line's own pieces as proof that the line was a junction and dropped the glowing part. It now only counts pieces that cross it at a clear angle.
- **Fixed: a long trail with two side branches (an "F" shape) left one branch behind.** A crossing was cut into one thin band per line direction, so two parallel branches shared one band and one was left in the picture. Any long piece of the detector's outline that no band covers now gets its own band.
- **Fixed: a plane streak joined to a long trail was lost.** When the detector outlined a long trail and a bright streak beside it as one shape, one box was fitted along the long trail and the streak fell outside it (8,147 outlined pixels, 462 reached the cleaning mask). A long piece left outside the fitted box now gets a box of its own.
- **Fixed: the first and last frame of a sequence could copy the neighbor's own plane trail back in.** The repair borrows sky from the frames on either side and reaches farther out when both have the trail. The first and last frame have only one neighbor, so that check never ran, and a plane trail in the neighbor was pasted into the frame. They now reach farther out on the same side, or fill with sky.
- **Fixed: the repair could paste back a trail that moves with the stars.** The repair slides the neighboring frame by the star motion, but only checked whether the neighbor's trail sat in the original place, not where it lands after the slide. On 20 test frames of a twilight aurora sequence the plane dashes left behind dropped from 15 to 6 (29 in the original frames).
- **Improved: the run log now says what happened, where, why and with what result.** Every piece the cleaner keeps, drops, thins or adds is logged with its position, the rule that decided and the number it was judged against, so a trail that vanishes can be traced. The log's first record explains each entry in plain words, and a test fails if a new entry leaves out its position. This changes nothing about the cleaned pictures.
- **Build: the Windows build no longer fails after every test passes.** The Windows test step could exit with an error after printing that all tests passed. The test runner now judges the tests by what they printed. This is the only difference from the 3.01 build that never shipped.
- **Smoke tests:** 650 passing.

## v3.0-beta
- **New: a new trail-detecting AI model.** It was trained on a corrected set of labels. The old training data had quietly left out about 4,000 short trails that had been reviewed and marked as real, mostly airplane dashes and pieces of satellite trails, and taught the model to ignore them. The new model was trained with those trails included. On the same set of reviewed tiles, its mask score is 0.82 against 0.56 for the model it replaces. The gap is mostly short trails the old model had been taught to skip, so read it as "finds far more of the short ones", not as an overall accuracy jump of that size. Tested on the reviewed sets we have, not on a fresh camera.
- **Fixed: short airplane dashes and satellite pieces were being found and then thrown away.** The cleaning step dropped any detection under a fixed pixel size, which also removed real short trails, and it was the same on every sequence whatever the stars looked like. It now measures the stars in your own sequence and keeps a detection if it is red, longer than the longest star, or fatter than a star. On 20 test frames of a twilight aurora sequence, 427 trails were kept instead of 217. On a 20-frame check of three other sequences the counts barely changed, which is what we want. Limits: five of our test sequences cannot be measured this way (too few stars) and still use the old fixed size, and one sequence with very large stars would lose about a third of its reviewed trails to the new rule.
- **Fixed: trails the AI found were never repaired if they were small.** The repair step skipped any trail under 500 pixels as "noise", even though the detector had already decided it was a trail. On a full 572-frame aurora sequence that was 3,671 of 10,558 detected trails (35%) left in the picture, and the "Trails Cleaned" count overstated what had been removed. Every trail the detector hands over is now repaired. On 20 test frames, the moving dashes left along the horizon dropped from 22 to 3. Repairing them adds roughly 20% to the time per frame on that sequence.
- **Fixed: a faint satellite trail that showed up in the same place in two frames was thrown out as a fixed object.** The step that removes fixed objects such as rooflines and fence posts needed a match in just one neighboring frame. A satellite train on one path, or a plane crossing the same spot in consecutive frames, looks like that. It now needs a match in at least three neighboring frames. On an 80-second-exposure sequence, 49 trails that had been thrown out as "fixed objects over open sky" now stay in, and a dotted satellite line that survived cleaning is gone. Limit: we did not check every one of the 49, and a fixed object that only appears in one or two frames could now slip through.
- **Fixed: short round plane lights were removed from the cleaning list by a shape test.** A detection that was less than twice as long as it is wide was dropped as "not a trail". Plane lights seen head-on are short and roundish. When the new size rule is active, that shape test is switched off. On the 20 aurora test frames it kept 37 more short trails, mostly dashes along the horizon.
- **Fixed: the red-light test missed small red lights.** It looked at the middle color of everything inside the detection outline, which is mostly dark sky around a thin red core, so a small red plane light did not count as red. It now looks at the brightest part and compares it with the sky just outside the outline, so an orange twilight sky does not make everything look red.
- **Fixed: the Star Trail window could build a trail from old frames.** When a cleaned folder held old TIFF files next to the newest cleaned JPEG files, the window stacked the old TIFFs and showed trails that the latest cleaning had already removed. It now stacks the newest copy of each shot. Nothing is deleted; the older files are left alone. If you have an existing trail built before this version, build a new one.
- **Fixed: crossing trails and trees.** Where two trails cross, the detector no longer boxes the junction as one big square. A mark that only traces a tree line or roof edge is dropped instead of being treated as a trail.
- **Fixed: 32-bit float TIFF frames converted wrongly when evening out bit depth.** They crashed an 8-bit target and went black at 16-bit.
- **Fixed: the hot-pixel repair painted smooth dots on a very noisy ground.** On a high-ISO sequence it repaired thousands of grainy ground spots, and stacking turned the smooth patches into dark dots. If the ground has far more flagged spots than the sky it is left alone, and the Star Log says so.
- **Improved: a Windows crash during the first detection step now explains itself.** The error shows a plain message, and crash reports carry the computer's processor name and its support for the instructions the AI needs. The size filter also no longer treats a file that could not be read as a different size; it retries once and the message says which case happened.
- **Improved: the Star Trail tab.** A brightness slider that works on the midtones, two longer comet tail lengths (Extra Long 150% and Max 200%), a single caption line, and the slider now reads Darker, No change and Lighter. On the Summary tab the Create a Star Trail and Create a Timelapse buttons sit above the share text, with tighter spacing so the text is no longer clipped.
- **Smoke tests:** 609 passing.

## v2.99-beta
- **Fixed: when a cleaning run failed, the message could be a meaningless code line or console hint instead of the real error.** After a failed run the app shows one short reason. It used to take the last line on the computer's error stream, but libraries put harmless warnings and hints there all the time. On a Mac, a drive that disconnected mid-run was reported as `elif mps and getattr(torch, "has_mps"...` (a line of library code), and on Windows as "Press Ctrl-Break to quit". The cleaning engine's own explanation, which says what went wrong and what to do, was thrown away. The app now shows the engine's explanation first, shows a real crash's error line when there was one, and ignores warnings and hints. The crash reports we receive will name the cause too. Found through two crash reports, from a Windows user cleaning 102-megapixel photos and a Mac user whose output drive disconnected.
- **Fixed: cleaning very large photos could run out of memory and stop.** On a 102-megapixel medium-format camera (such as the Fujifilm GFX100), one stage of the detection kept a full-size picture of every detected trail in memory at once. On a busy sky that added up to several gigabytes, and a laptop ran out. For very large frames the stage now handles one trail at a time, which uses about 60% less memory in a test (6.35 GB down to 2.48 GB on a 102-megapixel frame with 40 trails) and gives exactly the same results. Normal-sized photos are unchanged and just as fast. If a computer still runs short, the message now says so plainly instead of a confusing technical error.
- **Fixed: the "remove hot pixels and colored specks" option painted over bits of star trails.** It decided some dots were one-off flecks (a cosmic ray, a single frame's noise) when the sky's rotation did not explain them, and painted those out too. On a dotted trail the beads look exactly like that, so it patched beads and faint pieces of trail that had no speck in them. On a test sequence from a Canon 6D, 938 of 1,706 patches were spots that appear in only a few of the 339 frames checked. It now paints a one-off dot only if it has a strong color, the way a stray red or blue dot does and a star trail does not. The stuck pixels that sit on the same spot in every frame are still all removed (523 of them, unchanged). On that sequence the step now makes 741 patches instead of 1,706, the obvious red and blue dots are still removed, and the beads and trail pieces that had been circled are left alone. A faint whitish one-off speck is no longer removed either; on that sequence about 363 were left and nearly all were barely visible. Tested on one camera and one sky.
- **New: the "remove hot pixels & colored specks" option now finds the obvious one-frame flashes and blinking sensor defects, in the sky and on the ground.** It used to look only for pixels that stay put, so a white, blue, red, orange, yellow or purple dot that appeared in a single frame, or flashed now and then through the night, could stay in the trail. The new step compares every frame with the ones before and after it, and measures the night's own conditions (how fast the sky moves, how busy and how bright it is) instead of using fixed numbers. It leaves alone anything that behaves like a star, a plane or satellite streak, a twinkling star, or a whole-picture lighting event. It only ever removes light, never adds it, and it takes out just the speck's own pixels, so a trail beside a speck keeps its shape. The Star Log now says in plain words what it found and removed, or why it stopped. Limits: a purely white flash on the ground is not handled, a sequence whose sky motion cannot be measured is left alone, and it has so far been tested on about six sequences from four cameras.
- **Improved: the progress bar for "remove hot pixels & colored specks" now moves through every stage.** The option has more steps than before (finding flashes, repairing them, then the same for the ground), and the bar used to sit still during the longest ones. Each step now reports as it goes and owns its share of the bar. The option takes longer than it used to, roughly one and a half to three times as long, because it does more; a 321-frame set went from about 2 minutes to about 3.5 minutes for this step.
- **Fixed: the red close box in the Star Trail & Timelapse window sat hard against the right edge.** It now has a 12-pixel margin. To keep it clear of the preview picture, the window can no longer be dragged narrower than 520 pixels (it was 480).
- **Smoke tests:** 563 passing.

## v2.98-beta
- **Fixed: on Linux, the app no longer tells you to install GPU support that cannot work.** The Linux version runs on the processor only, because the optional GPU download is built for Windows. Even so, a Linux computer with an NVIDIA card was shown an orange "Install GPU support" banner, an amber "GPU: off" badge, and "install GPU support" notes in Settings, in the run log and on the finished-run screen. Installing it downloaded about 3 to 4 GB of Windows files that nothing could ever use, and changed nothing. Linux now says plainly, in all of those places, that a graphics card was found but GPU acceleration is not available on this operating system yet, so there is nothing to install. Windows is unchanged. Reported by Rainer Herkenrath, who has an RTX 5060 and tried Tuxedo OS and Linux Mint.
- **Fixed: a crash on Chinese (and some other non-English) Windows computers when making a star trail, red trail map or the before-and-after video.** The app reads what its helper programs print, and it was doing that with the computer's own text setting, which can't read some folder names and messages. The read failed in the background, and the helper's real error message was lost. It now reads that text in a way that can never fail, and passes the real message along. Reported through a crash report from a v2.97 user.
- **Smoke tests:** 512 passing.

## v2.97-beta
- **New: Frame Range on the Star Trail and Timelapse tabs.** One bar with two grips lets you leave out frames at the start, the end, or both. Drag the left grip inward to cut frames off the start, and the right grip inward to cut frames off the end. The number beside each grip shows how many you are cutting, and the middle of the bar shows how many frames the star trail will use. It is handy when the first or last shots are not the ones you want, such as a car passing at the start or clouds rolling in at the end. At least 20 frames always remain, and the bar will not let you go below that. On the Timelapse tab the size and length estimate follows what you cut, and the bar starts over whenever you switch between Cleaned and Original.
- **The Timelapse tab now opens on Original** whenever your original frames are available, because the originals carry the most movement. Choose Cleaned from the Source menu if you want the cleaned frames instead. The Star Trail tab still opens on Cleaned.
- **The Star Trail and Timelapse window is about 65 pixels shorter.** The big heading at the top of each tab repeated the tab's own name, and a blank line for status messages sat empty above the main button. The heading is gone, and the message line now appears only when there is something to say. The red close button moved a few pixels toward the edge to stay clear of the preview.
- **The Summary tab shows your before-and-after clip as a big picture with a play button.** The words beside it say what it is ("Check out this cool before and after clip") and how to use it: click the picture to play the clip, or click the link to open its folder. It replaces the old text links, and the social-media text sits below it. The logo now sits beside the "Your skies are scrubbed!" heading, the gaps in the text above are a little tighter, and the gray "Thought it'd take… Took…" line moves up to sit just above "Ready for the fun part!".
- **Fixed: the Summary tab could show its text cut off.** The window now measures what its tallest tab needs, and measures again whenever you change its width.
- **Fixed: the speck remover could paint over real stars near the pole, including Polaris.** A bright star near the celestial pole barely moves across a night, so it sits on the same pixels in every frame, and the "remove hot pixels and colored specks" option mistook it for a stuck pixel and smudged it, along with some of the short trails around it. Real stuck pixels are tiny clusters, so anything bigger than that is now left exactly as you shot it. Found on Sean Parker's aurora set, where Polaris turned into a lavender smudge.
- **Fixed: that option no longer leaves gray blotches on tree, cactus and horizon edges.** It sometimes mistook dark scenery on the edge of a silhouette for a speck and filled it with a paler blend. A real speck is brighter than what surrounds it, so a spot that isn't is now left alone. On a test set, 39 of the 75 patches it painted turned out to be exactly that, and they are gone, while the real specks are still removed.
- **Smoke tests:** 504 passing.

## v2.96-beta
- **Fixed: "Remove hot pixels & colored specks" drew a bright yellow outline around the foreground.** On a photo with dark silhouettes against a bright sky, such as cacti against an aurora, the soft edge of every silhouette was mistaken for a ring of specks. The cleanup then painted that ring with one bright colour taken from somewhere else in the picture, even where the sky nearby was red or purple. Any flagged area too big to be a real speck is now left exactly as you shot it. Reported by Sean Parker.
- **Smoke tests:** 478 passing.

## v2.95-beta
- **Fixed: "Remove hot pixels & colored specks" failed on the Star Trail tab and kept the plain trail.** If you painted a foreground mask, the speck step crashed with a "sizes of input arguments do not match" message every time, in both Normal and Comet modes. It now works, and it checks each speck against your frames before removing it. Reported by a user on Windows.
- **Fixed: the app could refuse to open, claiming it was already running.** To make sure only one copy runs, the app claimed a fixed network port, and that port sat in the range your computer hands out at random to other programs. A browser tab or backup tool could take it and lock you out, and reinstalling changed nothing. It now uses a port your computer never hands out, and it asks whoever holds it whether they are really Star Trail CleanR. If it is anything else, the app simply opens. Reported by Steve.
- **Fixed: a misleading message when a drive stopped accepting files partway through a run.** The old message blamed a read-only drive, OneDrive or another app, even when several frames had just been saved to that same folder. It now says whether anything was saved first, and how much free space the drive has, which is what tells a full drive from one that disconnected. The app also checks up front that it can write to your output folder, instead of finding out twenty minutes in. Reported by Sean.
- **Fixed: error messages arrived cut off.** Any error with more than one line reached you as its first line only, ending mid-sentence. You now get the whole message.
- **Fixed: a folder that boiled down to one or two usable frames.** After duplicate copies of a shot are merged and wrong-sized or unreadable files are skipped, too few frames can be left to run. The app now checks the final count and tells you which of those steps removed your frames. Reported by Shawn.
- **The Timelapse tab now opens at 2K.** It is the size most people share, it renders faster and it makes a much smaller file. 4K is still one click away.
- **Smoke tests:** 476 passing.

## v2.94-beta
- **Fixed: a timelapse could stumble, playing one pair of frames out of order.** It looked like the video went forward, then briefly back. Frames are put in shooting order using the time your camera recorded when the shutter fired. When that was missing, the app fell back to the file's own date, which your editor stamps when it finishes exporting the file, not when you took the picture. Those export times can be out of order. The app now uses only the shutter time, and falls back to your filenames, which are almost always right. Frames from a camera that rolled over mid-shoot, or from two cards merged together, are still sorted correctly.
- **Fixed: cleaning to 16-bit TIFF no longer loses when your photos were taken.** The shutter time was being replaced with the date your editor exported the file, so cleaned 16-bit TIFFs could claim to be taken days after the shoot, and the Star Log showed that wrong date. Your capture time is now carried through. Your originals were never affected.
- **Both creator windows now open with the same settings every time.** The Timelapse tab remembered your last choices while the Star Trail tab reset, which meant one window changed under you and the other did not. Both now open at their defaults.
- **Smoke tests:** 457 passing.

## v2.93-beta
- **Fixed: the timelapse could fail with an error on some external drives.** If your photos live on a drive formatted for use with other computers, rather than a Mac-formatted one, macOS quietly stores a small hidden companion file beside each of your images. Those companions carry the same file ending as the photo, so the app counted them as photos: a 399 frame sequence looked like 798, and the timelapse stopped with an error before it began. The app now ignores them, including any already sitting on your drive, so there is nothing for you to clean up. It also no longer creates them in the first place, and a single unreadable file no longer stops a timelapse. Reported by Jon Bertsch.
- **Fixed: the star trail could fail to appear after a run.** The step that saves your star trail at the end of a clean could stop before writing anything, leaving the Star Trail window showing nothing newer than a previous session. This affected the last version only.
- **Fixed: cleaning to 16-bit TIFF now really keeps 16 bits.** The star trail built during a run was being assembled at 8 bits and then saved into a 16-bit file, so it was a larger file holding no more detail. It now keeps the full depth all the way through.
- **You can choose the format of a star trail you build.** The Star Trail window has a Format choice: JPG, 8-bit TIFF or 16-bit TIFF. You can always ask for less than your frames hold, so 16-bit frames can give you a JPEG to post. You cannot ask for more, because there is no more to give: any option your photos cannot fill is greyed out. Left alone it makes the same file it always did.
- **16-bit TIFF output is greyed out when your photos are JPEGs.** A JPEG holds 8 bits and cannot hold more, so saving one as a 16-bit TIFF gives a file about thirty times larger with exactly the same detail in it. If any of your frames are RAW or TIFF the option stays available.
- **Fixed: cleaning the same folder twice in different formats.** If a folder held both a JPG and a TIFF version of every photo, from cleaning it once each way, every photo was stacked twice and the two mixed together incorrectly, which could visibly darken the stars in your star trail. Each photo is now used once. Cleaning to JPG into a folder that already held TIFFs could also produce no star trail at all.
- **Fixed: the arrows beside the star trail preview could disappear.** Stepping across to the second picture removed the first one from the list, leaving you stuck with no way back.
- **The note about the Star Trail window** now sits with the button that starts the clean, rather than up with the file format choice.
- **Smoke tests:** 444 passing.

## v2.92-beta
- **New: watch your star trail draw itself.** The Timelapse tab has a Style choice. "Moving Stars" is the timelapse it has always made, one photo per frame, your night playing back. "Building Trails" keeps every photo as it goes, so the trails grow across the screen and the last frame of the video is your finished star trail. The style is recorded in the filename, so you can make both from the same photos without one replacing the other. Suggested by Jon Bertsch.
- **Fixed: RAW files now report your camera, lens and settings.** If you shoot RAW, the Star Log's Camera Info read "Unknown" for everything, even though your files carried the information all along. We were looking for it in a way that cannot read a RAW file. The camera, lens, date, aperture and ISO now show up the way they always did for JPEG and TIFF. Reported by Kari Tuomi.
- **Releases are less likely to be held up by a hiccup on the build machines.** The step that packages the Mac download occasionally failed for reasons outside the app, and twice that delayed a release. It now retries.
- **Smoke tests:** 356 passing.

## v2.91-beta
- **Cleaning is faster again, on top of the speed-up in 2.90, and the results are identical.** Two more places were doing far more work than they needed to. Repairing a trail measured it by scanning the entire photograph instead of the small part the trail actually occupies, twice over, for every trail in every frame. That step is now about half the time it was. On a 44 megapixel set the whole run went from 20 seconds a frame to 15.
- **If you use a foreground mask, the run is faster still.** The step that learns where your camera's stuck pixels are ran sixty picture-sized filters one after another while the rest of your processor sat idle. They now run together. On a 100 photo set that step went from 18 seconds per group of 20 photos to 9. It only ever ran when you painted a mask, which is why it took a masked sequence to notice it at all.
- **Every cleaned file is byte for byte what the previous version produced.** Both changes were checked by cleaning the same photographs with the old and new versions and comparing the finished files, on two different photographers' sequences.
- **The Star Log now lists the versions of the outside software the app was built with**, next to the Python version. If one of those ever changes how your photos come out, your log is the evidence that finds it.
- **Smoke tests:** 344 passing, and they now run on the machines that build the app rather than only on the developer's Mac.

## v2.90-beta
- **Finding trails is much faster, and the results are identical.** On a set of 20 photos at 44 megapixels the whole run went from 11 minutes 18 seconds to 8 minutes 19 seconds on the same computer. Three things were wasting time. The app was asking the AI for each trail it found in a form eight times larger than it needed, it was rebuilding the same thing a second time later in the run, and one step was measuring across the entire photograph when only a small part of it mattered. All three are fixed. Every cleaned file is byte for byte what the previous version produced, so this is the same work done in less time, not different work. Slower computers gain the most: a Windows user whose run took 22 minutes 55 seconds should see about 17 minutes.
- **It also needs about a gigabyte less memory while finding trails**, which matters most on computers that were already running close to full.
- **Smoke tests:** 337 passing.

## v2.89-beta
- **Fixed: black and white frames stopped the clean with an error.** If your images hold a single channel instead of colour, which is what you get from a telescope's sub-frames converted from FITS, or from a black and white astronomy camera, every batch failed. The repair step compares the three colours at each point to work out where the sky is, and there was only one to compare. Black and white frames now clean normally, and are saved back black and white rather than as a colour file three times the size. Reported by a user working with SeeStar sub-frames.
- **The Star Log now says when stuck-pixel repair cannot run.** That step tells a dead pixel from a star by its colour, one channel far brighter than the other two, which is how it avoids marking your stars. Black and white frames give it nothing to compare, so it cannot run at all, and the log says so rather than quietly reporting that nothing was found. Removing hot pixels and specks from the finished star trail is unaffected.
- **Smoke tests:** 332 passing.

## v2.88-beta
- **Fixed: 8-bit TIFFs could open as a screen of static in Photoshop and Lightroom.** The same files looked perfectly normal in Finder and stacked correctly in StarStaX, which made it a confusing thing to hit. The cause was ours: when your source images came from Lightroom, we copied a setting out of them that describes how Lightroom had compressed its own file, and our 8-bit TIFFs are written uncompressed. Photoshop believed the setting and rebuilt every row of the picture wrongly. Anyone whose cleaned 8-bit TIFFs looked like noise can simply clean the frames again with this version. Your originals were never touched. 16-bit TIFF and JPG were never affected.
- **The run's timing report now lists every step.** It had a fixed list of steps to print, so a step added to the app later did not appear at all, and its time silently landed inside the total for whatever contained it. That made runs look slower than the listed steps could explain, and sent us looking in the wrong place when a user asked why his were taking so long. The report now shows everything that ran and states plainly if any time is unaccounted for.
- **Detection is faster on large images, with identical results.** One step examined each detected shape by scanning the entire photograph rather than just the area the shape occupies. On a 44 megapixel frame with 183 shapes that was billions of needless comparisons. On a test frame that step went from 2.6 seconds to effectively nothing, and the frames it produces are identical, pixel for pixel.
- **Smoke tests:** 325 passing.

## v2.87-beta
- **Fixed: a folder name with accented or non-English letters could stop your star trail from being saved.** The cleaning finished normally and then the export failed at the last step, which is a miserable way to lose a run. Reported by a user in Finland whose folder name contained the letter a with dots above. It now saves correctly, at full quality, whatever your folders are called.
- **The app now tells you which processor is doing the work, and means it.** The Star Log says "Using your NVIDIA graphics card" and names the card, or explains why the card is not being used and what to do about it. Before this, the app only spoke up when something was wrong, so there was no way to confirm your graphics card was actually helping before committing to an hours-long run.
- **And it now reports that honestly.** The GPU indicator beside the version was decided when the app opened, by checking what this part of the app could reach. The cleaning happens in a separate part that chooses for itself and quietly falls back to the processor if the graphics card cannot load the AI model. So the indicator could show green for an entire run that never touched your card. It now comes from the part doing the work, and corrects itself if they disagree.
- **The Star Trail tab says where to go for more depth.** The star trail it builds is a JPG. If you want more room to edit, stack your cleaned frames in your own editor, and choose TIFF when cleaning.
- **Smoke tests:** 315 passing.

## v2.86-beta
- **Fixed: the one-click update on Windows never actually installed anything.** Clicking "update" downloaded the right file and then did nothing with it, so the app stayed on the old version with no error and no explanation. The update feed was pointing Windows at a zip archive, and Windows opens an archive rather than installing it. It now points at the installer itself. This has been broken since the Windows updater first shipped, which is why several earlier fixes to "the Windows updater" never seemed to help: they all fixed the app finding an update, and the part that failed was running it. On Windows the update now opens the normal installer window, which you click through as you would a fresh install.
- **The app can now tell us whether an update worked.** The first time you run a new version, the anonymous report says which version you came from and whether you got there by clicking update in the app or by downloading it yourself. Nothing else is added, and it is still off unless you opted in. This exists because there was no way to tell a working updater from people quietly re-downloading the app, which is how the Windows problem above stayed hidden for months.
- **Smoke tests:** 309 passing.

## v2.85-beta
- **Fixed: a run could fail immediately with "need >= 3 frames", over and over, on a folder that was perfectly fine.** If your folder held images of more than one size, or you set a frame range or a frame limit, the app worked out which frames to use and then handed the cleaning engine a different list, including the very files it had just decided to skip. The engine took the frames it was pointed at, found them the wrong size, discarded them, and stopped with nothing to clean. It now hands over exactly the list it planned, so this cannot happen. If a batch ever does come up short, the message says why instead of quoting a number.
- **Fixed, and this one was silent: frames could be repaired using the wrong neighbours.** The app orders your frames by the time they were actually taken rather than by filename, which matters when a camera rolls over from IMG_9999 to IMG_0001 or you have merged two memory cards. That order was being quietly reverted to filename order before the run started, so each frame was repaired using the frames next to it in the folder rather than the ones next to it in the sky. No error appeared; the results were just worse.
- **The "remove hot pixels and colored specks" option no longer marks your stars.** It used to erase a dot for being the brightest thing in its neighbourhood, which in a star trail is very often just a bright star, and the way it patched the spots left small dark holes in the trails. Both are gone. A speck is removed only when your own frames prove it, in one of two ways: it sits at the same pixel over and over, which is a fault in the sensor, or it appeared in a single frame and never again, which no star can do, because the sky carries a star's light to a predictable place in the very next frame. On a 300 frame test sequence this took the number of repairs from 2,014 down to 829, removed every speck that could be shown to be a single frame event, and left no dark spots behind.
- **Repairs blend in now.** Each speck is painted out using the picture immediately around it, so a trail running through the spot carries on through it, and no repaired spot is ever left darker than the sky around it.
- **Your clean now remembers where your camera's stuck pixels are.** It works this out while cleaning, twenty frames at a time, and the star trail keeps that record instead of throwing it away, so it knows exactly where to look. Folders you cleaned with earlier versions have no record, so the option works it out from the frames, which adds a few minutes.
- **The star trail built from your original frames now appears in the preview.** It was being created and saved correctly, but the left arrow beside the preview never listed it.
- **Speck removal now judges each dot against the sky around it** rather than a fixed brightness number, which was only ever right for a dark sky. On a brighter sky nearly everything cleared that number, so the option repaired far more than it should have. On a test sequence this cut the repairs from 8,720 to 2,620, while a dark-sky sequence stayed where it was.
- **Smoke tests:** 297 passing.

## v2.84-beta
- **The foreground mask can no longer be painted at the wrong size.** In a folder that mixes image sizes, the mask editor used to open on whatever file sorted first, even if the run would later skip that file for being the odd size out, so a correctly painted mask could be refused with "the foreground mask does not match these frames." The editor now paints on a frame of the majority size, the same one the run keeps.
- **A right-shaped mask at the wrong size now just works.** If your saved mask matches the frames' shape but not their exact size, say you re-exported your images larger, the app scales the mask to fit and notes it in the Star Log instead of stopping the run. A genuinely mismatched mask, portrait against landscape, still stops with the same clear message.
- **Smoke tests:** 277 passing.

## v2.83-beta
- **The app now shows you it's using your graphics card, not just when it isn't.** A small indicator next to the version in the header reads "GPU: NVIDIA" or "GPU: Apple Silicon" in green when your graphics card is doing the work, "CPU only" when there's no card to use, and an amber "GPU: off" when your computer has a card that isn't being used, and clicking that opens Settings where one button fixes it. The finished-run summary confirms it too: "Cleaned using your NVIDIA graphics card." Asked for by a Windows tester who wanted to know before committing to an hours-long run, and we agreed.
- **The Star Trail tab gets the same Source choice as the Timelapse tab.** Build your star trail from the cleaned frames (the default) or from the untouched originals, trails and all, for before-and-after comparisons.
- **Your first star trail now appears in the preview.** If the window opened before any trail existed, a newly built one never showed up. It does now.
- **Browse your builds with arrows.** Make more than one star trail or timelapse and left/right arrows appear beside the preview to flip between them, newest first. Clicking, Open, and Play always act on the one you're looking at, and a caption shows each file's name, which records the settings it was built with, now including whether it came from cleaned or original frames.
- **The Summary tab no longer shows a different folder's numbers.** Switching to a new set of images used to leave the previous run's trail counts on screen.
- **The community stats now count star trails created**, the ones deliberately built on the Star Trail tab, powering the new tile on startrailcleanr.com/stats.html. Settings only, sent anonymously, opt-in as always.
- **Smoke tests:** 272 passing.

## v2.82-beta
- **Checking for updates on Windows works now. It never did before.** Since the one-click updater arrived in May, every check on every Windows PC failed with "an error occurred in retrieving update information," and the app wrongly suggested the user's security software was to blame. The real cause was one line of our code handing the update engine a garbled web address. With it fixed, Windows users get the same one-click updates Mac users have had all along. Getting THIS version still takes one manual download (the copy on your PC has the old bug); every version after arrives with one click. If we told you your security suite or VPN was blocking updates: it wasn't, and we're sorry.
- **Every Windows release build now proves a real update check works before it can ship.** The build machine installs the app, checks our live update feed, and the release is blocked if the check fails. This is the test that found the bug; it is now permanent.
- **Smoke tests:** 266 passing.

## v2.81-beta
- **Photos with extra channels now open instead of failing partway through.** A TIFF saved out of Photoshop can carry more than the usual red, green and blue, because saved selections and masks are stored inside the file as extra channels. Those files got as far as the trail detector and then failed. The app now uses the red, green and blue and ignores the extras, noting it in the Star Log, so the clean runs normally. Your photograph is unaffected; only the stored selections are left out, and they were never carried into the cleaned copy anyway. Black-and-white TIFFs saved with transparency now open too.
- **Fewer false crash reports.** The app tries several different readers when opening a photo and expects some of them to turn it down, but those routine refusals were being reported to us as if the app had crashed. They no longer are. A file that genuinely cannot be opened still reports, with the full detail.
- **Smoke tests:** 261 passing.

## v2.80-beta
- **The app can no longer use your graphics card without telling you, or stop using it in silence.** On a Windows PC with an NVIDIA card, several things could quietly send a clean back to the much slower processor, and the only place it was ever mentioned was a line on the Settings tab. Now, if your computer has a graphics card the app is not using, the run window and the Star Log say so in plain language and tell you how to fix it, and the orange banner offering GPU support comes back if support that used to work stops being used (even if you dismissed that banner long ago).
- **A failed GPU support install can no longer cost you the GPU support you already had.** The installer used to delete your working files before downloading the new ones, so a blocked or interrupted download left you with no graphics acceleration and no explanation. The download now goes to a separate folder and only replaces your working copy once it is complete. If anything goes wrong, you are left exactly where you started, and the message says so.
- **The app will not install GPU support it cannot use.** If the exact version this release needs is unavailable, the installer used to substitute an older one, spend several gigabytes downloading it, and report success, while the app quietly refused to load it at every launch. It now stops before the download and explains why.
- **Checking for updates on Windows no longer ends in a dead-end error box.** If your security software or network blocks the updater, you used to get a message from the update engine itself asking whether you were connected to the internet, with nothing you could do about it. Windows now checks quietly and shows one clear message instead, naming the new version when we know there is one and offering a Download Latest button that fetches the installer in your browser. You can install it straight over your current copy; your settings and folders are kept.
- **Update checks now come from our own server.** The service that told the app about new versions was unreachable for some users, whose security software or network blocked it, leaving them stuck on an old version with an error box. The app now reads update information from startrailcleanr.com instead. Existing copies keep working exactly as before.
- **Smoke tests:** 256 passing.

## v2.79-beta
- **Timelapse and video features now actually ship with their video encoder.** A Windows user's error report (thank you, Philip) revealed that no installed copy of the app has ever contained the high-quality video encoder: it was missing from the build recipe on every platform, and only worked in development where it happened to be installed. Effects until now: rendering a timelapse on an installed copy crashed with an error dialog, and the before/after share clip quietly used a lower-quality backup encoder. Both are fixed: the encoder is now bundled on all platforms, and every build is machine-tested to prove the real encoder is inside before it can be released.
- **A missing encoder can no longer crash the timelapse.** Even if something on a user's machine strips the encoder out (some antivirus software does), the timelapse now falls back to a backup encoder and still produces a movie, with a note in the log, instead of a crash dialog.
- **Removed a leftover experimental sky-speck cleanup from star trail builds.** A June experiment that automatically erased stuck camera pixels from the finished star trail turned out to almost never run (the app deleted its defect map before the star trail was built), and in rare cases it could smudge real scenery it mistook for defects. It's gone. Sky speck cleaning is the "Remove hot pixels & colored specks" checkbox in the Star Trail window, which is unaffected; ground cleaning during the run is unaffected.
- **Smoke tests:** 242 passing.

## v2.78-beta
- **The star trail build's progress bar now tracks the whole job.** It used to fill up within seconds (it only followed the frame-stacking step) and then sit at 100% while the finishing steps, sky speck cleanup, trail thickening, and saving, ran silently for most of the build. Now every step reports its progress, the bar's sections are sized by how long each step actually takes on your computer (it learns from your previous build), and it only reaches 100% when the image is written. The label under the bar names the step it's on.
- **Trail Thickness is much faster.** The thickening step was redoing the same work tens of thousands of times; on a full-resolution build it took about 13 seconds and now takes about 1. The result is pixel-for-pixel identical.
- **The Star Trail preview image is centered.** It was hugging the left edge of the window since v2.76; it now centers like the Timelapse preview.
- **Smoke tests:** 242 passing.

## v2.77-beta
- **When something goes wrong after a run, the app now tells you.** A Windows report on v2.76 hit three problems at once with no error anywhere: the Open Cleaned Folder button did nothing, the Star Trail & Timelapse button did nothing, and the before/after video never appeared. Those failures were happening silently. Now: a button that fails shows a message saying what went wrong, the Star Log always reports whether the star trail and video were built (and if not, the reason in plain language), and the full technical details are saved to a small error log file (.star_trail_cleanr/app_errors.log in your home folder) that you can email us. This release makes the problem visible so it can be fixed for real; if you hit it, please send that file.
- **Smoke tests:** 242 passing.

## v2.76-beta
- **Fixed a slowdown on busy skies.** A change back in v2.66 quietly made cleaning runs with lots of trails per frame (a dense Milky Way, a satellite-heavy night) take far longer than they should. This fixes it, so those runs are back to normal speed. If heavy sequences had been crawling for you lately, they're quick again.
- **Tidier preview and summary in the Star Trail & Timelapse window.** The preview now uses a fixed landscape frame, so a tall portrait shot no longer stretches the window (portrait images center with side margins). This also closes an empty gap that could appear on the Summary tab.
- **Smoke tests:** 242 passing.

## v2.75-beta
- **Comet Mode and hot-pixel removal now work together.** Turning on "Remove hot pixels & colored specks" used to quietly cancel Comet Mode, leaving you with a plain trail instead of a comet. Now you get both: the comet fade is kept and the specks are still removed.
- **The finished-run window no longer pops open a Finder folder.** When a run ended, the STC Extras folder used to open on top of the app. It doesn't anymore. The star trail and timelapse tools open as usual, and the Open Cleaned Folder button is there whenever you want the folder.
- **Smoke tests:** 242 passing.

## v2.74-beta
- **Cleaned sky no longer comes out darker than the sky around it.** On open sky, the repair could leave each cleaned spot a few shades dark, showing up as faint dark streaks where trails used to be. The step that rebuilds dark foreground (tree spikes, rocks) under a trail was mistaking ordinary night sky for foreground and pulling it too dark. It now tells them apart, so cleaned sky matches its surroundings. Dark foreground under a trail is still rebuilt as before.
- **Star trails and timelapses now live in one window.** When a clean finishes, a single window opens with three tabs: Summary, Star Trail, and Timelapse.
  - **Summary:** what was removed, the time you saved, a before/after clip to share, and where your cleaned frames are.
  - **Star Trail:** build a normal (lighten) or comet trail, set the comet length and trail thickness, and remove hot pixels and colored specks.
  - **Timelapse:** choose size, frame rate, and smoothing.
- **The star trail and the before/after clip now build automatically during the clean,** ready the moment it finishes. No checkboxes to remember.
- **Timelapse:** added a 6 fps option, and the options lock while a movie renders so they cannot change mid-render.
- **The Settings tab now scrolls,** so nothing is cut off on smaller screens.
- **Fixed:** the Open Cleaned Folder button on the Summary screen did nothing when clicked. It now opens the folder.
- **Smoke tests:** 242 passing.

## v2.73-beta
- **Crossings now pull in real sky instead of a copy of the crossing trail.** When a trail sits on top of trails in *both* the frame before and the frame after (two trails crossing, or one lingering in the same place for a few frames), there is no clean sky right next door. The repair used to fall back on the nearest neighbor even though it still carried the trail. Now it reaches a frame or two further out, where the trail has usually moved off, and borrows genuinely clean sky, slid so the stars still line up. It falls back to the old behavior only when nothing clean is within reach.
- **Smoke tests:** 241 passing.

## v2.72-beta
- **Repairs next to a tree, ridge, or building no longer come out slightly dark.** When a trail passed close to a dark shape (a trunk, a Joshua tree, a rooftop, a ridgeline), the repaired patch of sky could end up a few shades darker than the sky around it. The cause: the step that brightness-matches the fill was reading that dark foreground as if it were sky, so it nudged the whole fill darker. It now measures only the sky when matching, so the repaired patch blends into the surrounding sky. Applies to every frame, including the first and last of a sequence.
- **Smoke tests:** 241 passing.

## v2.71-beta
- **Trees, rocks, and rooflines survive a trail crossing.** When an airplane or satellite trail crossed a dark foreground shape — a Joshua tree spike, a branch, the edge of a building — the repair could erase part of that shape along with the trail, leaving a chewed-up edge. Now the repair takes advantage of the fact that your foreground sits at the exact same spot in every photo (you're on a tripod) while the trail is bright and moving from frame to frame: it rebuilds those dark shapes from the darkest version of each pixel across nearby frames, so the trail disappears and the silhouette comes back sharp. The sky and stars around it are handled exactly as before.
- **Smoke tests:** 241 passing.

## v2.70-beta
- **Timelapse: choose your own smoothing.** The Create Timelapse window has a new Smoothing pulldown: None, 2, 3, 4, or 5 frames (it was previously fixed at 3). Smoothing blends each movie frame with the previous ones; higher values smooth out flicker, but stretch each star into a slightly longer streak. A caption in the window explains this, and your choice is remembered for next time.
- **Timelapse window polish.** The progress bar now clears when a render finishes instead of sitting at 100%, the headline uses the app's blue, and the row titles are bold and right-justified. The Timelapse window's own version is now 1.1.
- **Smoke tests:** 238 passing.

## v2.69-beta
- **Cleaner repair on the first and last photos of a run.** Those two photos only have a neighbor on one side, and until now a trail crossing a tree, rock, or building there could smear the object's edge in both directions: a small light notch bitten out of the object, or a dark smudge pushed onto the sky right beside it. The repair now checks a second nearby frame and keeps everything that isn't moving exactly in place, and it always leaves dark foreground silhouettes untouched (on a tripod, they never move). Middle frames were already protected and are unchanged.
- **Better run diagnostics behind the scenes.** The developer run log now records exactly how every single trail was repaired, so problems like the one above can be found and fixed from the log alone.
- **Smoke tests:** 238 passing.

## v2.68-beta
- **Update checks are steadier, and they never crash.** In rare cases a connection that dropped partway through checking for a new version could crash the app. That is fixed: a failed check now quietly does nothing.
- **A backup way to find updates when GitHub is blocked.** In some countries and on some networks, GitHub (where the app is hosted) is blocked, which used to leave the app unable to check for or download updates at all. Now, if it cannot reach GitHub, the app checks our own server instead. If a newer version is waiting, it lets you know and points you to startrailcleanr.com to download it by hand. Your photos, settings, and folders are all kept.
- **Smoke tests:** 235 passing.

## v2.67-beta
- **A cleaner finish to every run.** The run summary and the timelapse window now lay themselves out neatly: each one centers on its own, and when both are open they sit side by side instead of overlapping.
- **Create a timelapse right from the run page.** A new "Create Timelapse" button now appears on the run page whenever cleaned frames are available, so you can jump straight to a timelapse without going back to the main screen.
- **Smoke tests:** 230 passing.

## v2.66-beta
- **Cleaner repair where a trail crosses your foreground.** When a plane or satellite trail passed in front of a tree, a hill, a building, or right along the horizon, the old repair could leave a dark notch, a bright smudge, or a small step in the silhouette edge. The repair was rebuilt to handle these crossings far better: it keeps the still parts of your scene (the ground and foreground) exactly in place and slides only the sky to follow the stars, so foreground edges stay clean and the stars stay where they belong. Black holes and bright patches at foreground crossings are gone, and it works the same whether your foreground is dark or bright.
- **Better stuck-pixel cleanup.** Hot or stuck sensor pixels are now caught even when they first show up partway through a sequence, the app builds the list up across the whole run instead of locking it in on the first batch. Ground stuck pixels are patched as it goes, and sky stuck pixels are cleaned once at the end on the finished star trail, with a fill that won't smear your thin trails.
- **Smoke tests:** 230 passing.

## v2.65-beta
- **Windows: a way out when the in-app updater is blocked.** On some Windows machines a security suite, VPN, or firewall blocks the updater's connection, so "Check for Updates" failed with a brief error and left you with no obvious next step. Now, when that happens, Star Trail CleanR explains the likely cause in plain language and gives you a one-click "Download Latest" that opens the right installer in your browser, so a blocked update is never a dead end. The normal one-click update is unchanged for everyone else.
- **Special Thanks now lives on startrailcleanr.com.** The About tab's contributor link and a new FAQ entry, "Who helped make Star Trail CleanR?", open the Special Thanks section on the new website.
- **Smoke tests:** 228 passing.

## v2.64-beta
- **New: turn your frames into a timelapse video.** A "Create a Timelapse Video" checkbox on the main screen pops a Timelapse window at the end of a run, and a new "Create Timelapse" button lets you make one any time a folder already has cleaned frames, no re-cleaning needed. You choose the source (your cleaned frames or the original ones), the size (4K, 2K, or 1080p), the frame rate (12 to 60 fps), and the format (.mp4 or .mov). It shows a size estimate and a free-space check, renders with a live progress bar, and the Render button turns into Stop so you can cancel mid-render. Videos use the same grain-and-bitrate recipe as the before/after share clip, so they hold up if you upload them to Facebook or YouTube. Output lands in the STC Extras folder.
- **Mixed portrait and landscape frames are caught before a run starts.** If a folder had some sideways shots mixed in with level ones, the app used to run a long way in and then stop with an error. It now spots the mismatch up front and tells you plainly how many frames are portrait, so you can pull them out or continue with just the matching ones. (Portrait and landscape each need their own foreground mask, so they have to be cleaned as separate folders.)
- **Renamed the shared outputs** for clarity: the cleaned star trail, the before/after video, and the red trail map now start with "STC_".
- **Anonymous usage data** (opt-in, same toggle) now also notes timelapse settings like size and frame rate, so community stats can include timelapse use. Never your images, file names, or any personal info.
- **Smoke tests:** 228 passing.

## v2.63-beta
- **Frames are now ordered by their actual capture time, not their file names.** If your camera's file numbers rolled over mid-shoot (for example IMG_9999 wrapping back to IMG_0001), or you combined frames from two memory cards, the old name-based order could put a jump in the middle of your star trail and make the cleanup borrow from the wrong neighboring frames. The app now reads each photo's timestamp and processes them in true shooting order. If a folder's photos don't carry timestamps, it falls back to the old name order, so nothing changes for those.
- **Smoke tests:** 216 passing.

## v2.62-beta
- **The time estimate is clearer.** The number up top is now labeled "Initial Estimate," the single best guess made when a run starts, and it stays put. A new "Updated Estimate" sits next to the elapsed and remaining times and refreshes as the run goes, so the figures never contradict each other on a long job.
- **The Star Log stays clean.** Technical warnings from the detection engine no longer appear in the run log on screen, where they looked alarming but meant nothing you needed to do. Only plain, readable status shows now. The full technical detail is still written to the saved log file for troubleshooting.
- **New: optional anonymous usage data, to power community stats.** Star Trail CleanR can now send a small anonymous summary at the end of a run, so we can show community totals on startrailcleanr.com like how many trails have been removed and how many hours saved across everyone using the app. It is strictly opt-in and anonymous: a few counts plus your camera and lens settings read from the photo's own EXIF, and never your images, file names, folders, or any personal information. The first-launch prompt and the Settings toggle now cover both crash reports and this usage data in one choice, so you will see the updated prompt once.
- **Smoke tests:** 211 passing.

## v2.61-beta
- **Fixed the "quit unexpectedly" crash for good.** v2.60 stopped the background star-trail builder when you closed the app, but only the one from the current run. If you ran a clean and then started another, the first run's builder got left behind, and that leftover is what crashed the app the next time you closed it. The app now tracks every builder it starts and stops all of them, both when a new run begins and when you close the app. Your files were never at risk; this was always a quit-time crash, after your cleaned frames were already saved.
- **Your computer no longer falls asleep mid-run.** On a laptop running on battery, the system could idle-sleep partway through a long run and freeze it, sometimes for over an hour, making a 20-minute job look like it took two. The app now keeps the system awake while it cleans. The screen can still dim and sleep to save battery; only the machine itself stays up. Works on Mac, Windows, and Linux.
- **Smoke tests:** 206 passing.

## v2.60-beta
- **Fixed a crash when quitting the app.** Closing Star Trail CleanR could pop "Star Trail CleanR quit unexpectedly" right as it exited. The background helper that builds your star trail and share video *during* a run wasn't being told to stop when you closed the app, so the shutdown collided with it. The app now stops every background task cleanly before it closes. Your files were never at risk — this happened only on the way out, after your cleaned frames were already saved.
- **The FAQ reads as plain questions now** — "How do you find trails in my photographs?", "How do you remove the trails you find?", "What is the workflow?", "What are known limitations?" — with the workflow steps spelled out more clearly. Small label cleanups too (the output setting now reads "JPG quality").
- **Smoke tests:** 203 passing.

## v2.59-beta
- **Your star trail and share video are ready the instant cleaning finishes.** They used to be built in a second pass after the run, which could add minutes on a big job. Now they're assembled in the background *while* your frames are being cleaned, so by the time the run ends they're essentially done — the app finishes them in a second or two and opens the folder with both inside. "Cleaning Complete" now waits for them, so when it says done, everything is actually there.
- **No more stacked update prompts.** If both a new app version and a new Trail DetectoR were available, you could get two orange notices at once with two Download buttons — confusing, and a couple of Windows users hit a dead-end first press. The app update now takes priority (it already includes the newest detector), and when an app update quietly brings a new detector, the app tells you once on the next launch.
- **"Preview Star Trail After Cleaning."** The Output Options star-trail checkbox is renamed to say what it actually does.
- **"Open Me First" instructions in the download.** Mac and Windows each get a short text file explaining how to get past the first-launch security warning, so new users aren't stuck.
- **Smoke tests:** 203 passing.

## v2.58-beta
- **The one-click updater no longer crashes.** Starting in v2.56, the app could quit the moment the updater went to show its window, whether you clicked the update notice or Check for Updates. It was an internal type mismatch in a macOS hook added that version. The hook is removed and the updater shows and installs normally again. Note: if you are on v2.56 or v2.57, you will need to download v2.58 from the website by hand this one time to get past the crash. From v2.58 forward, in-app updating works on its own.
- **The in-app update notice is reliable now.** The orange "new version available" banner could silently fail to appear on some machines, leaving you with no idea an update was waiting. Its check confirmed the secure connection to GitHub using the computer's own certificate store, which the installed app cannot always reach (a VPN, a work network, or certain security settings can block it), and when it failed there was no visible sign. The app now carries its own certificate bundle, so the update check, and the AI model update notice, work reliably no matter how the machine is set up. If your update banner was not showing, this is why.
- **Main screen refresh.** The numbered step titles are now blue to match the FAQ tab, the spacing between steps is more even and roomier, and the intro line under the headline is solid black for stronger contrast. Step 3 now reads "Create a Foreground Mask."
- **Cleaner punctuation across the app text.**
- **Smoke tests:** 193 passing.

## v2.57-beta
- **New: a one-click finished star trail.** A new "Quick and Dirty Star Trail" option in Output Options stacks your cleaned frames into a full-resolution star trail image (`cleaned_star_trail.jpg`) the moment a run finishes — the trail-free composite you'd normally build in StarStaX, made for you automatically. It's a fast lighten-blend (brightest pixel wins), not a polished comet-mode stack, so it's a quick share-ready result, not a replacement for your final edit.
- **The time estimate is smarter and shows up immediately.** "Estimated Time" now appears the moment a run starts instead of waiting for the first frames to be measured, and it accounts for your file type — RAW and 16-bit TIFF take longer to load than JPG, and the estimate now knows that. It also learns your computer's speed from your last run, so repeat runs are tuned to your hardware. It's still a ballpark — a sky full of trails takes longer than an empty one, and we can't know that in advance — but it's a much better first guess.
- **Bigger, cleaner text on the FAQ, About, and Settings tabs.** The body text is a notch larger and the headings, spacing, and margins now match across all three tabs, so they read consistently.
- **"View Star Log" now opens the folder** that holds the log, alongside your run's other files (masks, the star trail, any share video), instead of just opening the log file by itself.
- **When you make share outputs, the folder opens once** — after the last one finishes — instead of popping open for each.
- **Smoke tests:** 189 passing.

## v2.56-beta
- **Star Trail CleanR now creates a shareable before/after comparison video.** After a cleaning run, the app can generate a short looping video with a wipe slider that reveals the before and after side by side. It opens in a folder when it's done. The option is in Output Options.
- **Trail DetectoR v5 is now the detection engine.** Trained on a broader dataset that includes GoPro and action-cam footage, tighter satellite crossings, long-exposure trails, and hard cases the previous version missed. Handles more cameras and trail shapes with fewer blind spots.
- **The comparison video is encoded specifically to survive Facebook's compression.** Facebook re-encodes every video upload through its own pipeline, which is brutal on dark, star-filled skies — banding in the gradients, smeared stars. The clip is encoded to fight that: a fixed high bitrate, dark-scene quantization, and fine grain baked in to protect the sky gradients. Preview quality on Facebook is still lower (that's Facebook's preview, not the file), but the HD view is clean.
- **The update notice now shows reliably inside the app window.** When a new version is available, the native prompt could open behind the main window where you'd never see it. The in-app banner is now the primary notice — it lives inside the window so it can't hide — and it remembers the last update it found so it shows instantly even if the internet check is slow.
- **A spinning indicator in the title bar shows when cleaning is running,** so you can see the app is still working even if you switch to another tab.
- **Run artifacts moved to the cleaned folder.** The Star Log, detection data, and related files now live inside the `cleaned/` output folder (in `STC Extras/`) instead of next to your original photos. Existing folders with the old layout are found automatically.
- **Smoke tests:** 182 passing.

## v2.55-beta
- **RAW photo sets clean reliably now (Canon, Nikon, Sony, Fuji, and more), and the cleaned files keep their capture date.** A run on RAW files could start and then stall partway, with the app stuck open in the Dock and refusing to relaunch. The cause was the detection engine reaching out to the internet mid-run to download a missing add-on the instant it met a file it couldn't read, which only ever happened with RAW. That download is now forbidden outright, so RAW runs finish cleanly. On top of that, each cleaned RAW frame now carries its own capture date and camera, read from the preview built into every RAW file, the same way JPEG and TIFF sources already did. Reported by a tester whose Canon R5 CR3 sets stalled at the end of Step 1.
- **16-bit TIFF output now keeps the capture date too.** Saving to 16-bit TIFF was silently dropping the date and camera for every source, not just RAW, even though that is the format we recommend for preserving full quality. 16-bit TIFF files now carry the capture date, camera, and software stamp like every other format.
- **Smoke tests:** 173 passing.

## v2.54-beta
- **GPU support installs again on Windows.** The one-click GPU install had been failing for every Windows NVIDIA user with a "404 Not Found" error: the download pointed at a file that the PyTorch project never published for the version this build carried. The build is now locked to a version whose files are confirmed to exist, and every future release is automatically blocked from shipping unless its GPU download links are verified live first, so this cannot silently break again. The installer also got smarter on its own: if a file ever disappears from the main server in the future, it falls back to the newest version that does exist and also tries the backup server, instead of giving up on the first error.
- **Silent crashes now leave a trail we can follow.** Some crashes kill the whole app instantly with no error message and no crash report (most often the operating system force-quitting the app when the computer runs critically low on memory). The app now keeps a running flight-recorder log on disk while it cleans: every frame, every stage, and how much memory was left at that moment. If a run ends in one of these silent kills, the very next run automatically folds those last recorded steps into the Star Log, so a single emailed log pinpoints exactly where and why the crash happened.
- **Smoke tests:** 173 passing.

## v2.53-beta
- **RAW photo runs no longer die partway through on ordinary machines.** The pre-run memory check was counting RAW frames at half their true size (a RAW file decodes to a 16-bit image, twice the weight of a JPG at the same resolution), so the app could bite off a bigger batch than the computer could hold and the run would stall with an error mid-way. RAW frames are now counted at their real size, so the app picks a batch that genuinely fits. Reported by a tester running 20 Canon CR3 files.
- **One dotted trail no longer comes out wearing several overlapping detection outlines.** Airplane trails that show as a row of dashes (blinking lights) could fool the crossing detector into seeing two trails where there was one, splitting a single trail into stacked near-parallel pieces. Two new sanity checks fix this: pieces produced by a split must actually point in different directions, and a "second trail direction" inside a blob must carry real evidence, not just a few stray traces across the dashes. Real crossings are provably untouched, including the hardest multi-trail tangles.
- **Detections the false-positive filter rejects now stay rejected everywhere.** Previously a rejected detection was erased from the painted mask but still got cleaned by the repair step and still appeared in exported detection data. The rejection now removes it from both, so the app no longer spends time repairing spots it already decided were not trails.
- **Smoke tests:** 169 passing.

## v2.52-beta
- **Folders with simple numbered names now process in the right order.** If your frames are named without leading zeros (1.jpg, 2.jpg ... 900.jpg, as GoPro and some cameras and phones do), Star Trail CleanR was reading them in text order (1, 10, 100 ... 2, 20), which scrambled the sequence. That made repairs borrow from the wrong neighboring frames and put the final stack out of order. Frames are now sorted by their actual number, so 2 follows 1 and 10 follows 9. Your files are never renamed or changed; only the reading order is fixed. Folders with zero-padded names (IMG_0001, DSC_0001, and similar) were always correct and are unaffected.
- **The low-memory warning no longer cries wolf.** Before a run, the app warned about memory whenever things were tight, even when you actually had more free memory than the job needed. It now only warns when your free memory is genuinely below what the run requires, and a tight-but-sufficient computer simply runs at a smaller batch size with no interruption.
- **Windows auto-updates get the same safety net as Mac.** Every Windows build is now launch-tested before release to confirm its updater actually starts, so a broken updater can't ship unnoticed.
- **Smoke tests:** 169 passing.

## v2.51-beta
- **Automatic updates on Mac actually work now.** The app's built-in one-click updater has been silently failing to start in every Mac version to date — one missing component killed it during launch, with no error shown anywhere. That's why updates never installed themselves and the Check for Updates button could do nothing. The component is fixed, and we watched the full loop run for the first time: open the app, get the native "new version available" window, click Install, and the app updates itself and relaunches. From this version forward, that's how updating works.
- **A broken updater can never ship again.** Every Mac build is now launch-tested automatically before release: the build system starts the freshly built app and verifies the updater engine actually comes alive. If it doesn't, the release fails and never reaches anyone.
- **One update notice, not two.** With the built-in updater now working, its native window handles new-version notices by itself. The orange in-app banner steps back to being the backup: it only appears if the built-in updater isn't available (and on Linux, which updates via the website).
- **No more silent update failures anywhere.** If the updater can't run — most often because the app isn't in the Applications folder — the app now says so plainly and opens the download page instead of doing nothing. Update checks also keep a small diagnostic log, so if anything ever goes wrong again, one file tells the whole story.
- **Main page polish.** The spacing above the folder field now matches the other steps, the blue frame count sits centered over the buttons, a clearer welcome line, and image dimensions read "(6,000 x 4,000px)".
- **FAQ and About refreshed.** The Star Bridge description now matches how the repair really works (color-matched borrowing from the best neighboring frame), the Trail Detection description no longer overpromises, and the About tab gained an Instagram link.
- **Smoke tests:** 164 passing.

## v2.50-beta
- **Tangled crossings now get cleaned.** When three or more trails crossed through the same spot (an airplane crossed by satellites, for example), the app could fail to separate the tangle and would then discard the whole detection as a suspected false alarm — leaving every trail in that crossing untouched in the cleaned photo. Now, when a tangle can't be separated into individual trails, the app recognizes it as a genuine crossing, keeps the AI's detection exactly as found, and repairs all the trails through it. Simple two-trail crossings were always handled and are unchanged.
- **Mac installing and updating made foolproof.** Three related fixes for a problem where macOS silently disables the app's built-in updater if the app isn't properly installed in the Applications folder — which left some users stuck downloading every release from the website by hand:
  - The downloaded disk image now shows the app next to an Applications-folder shortcut, the standard "drag here to install" layout, instead of a lone icon.
  - If the app is launched from the disk image or another temporary location, it now tells you right away that automatic updates are off and how to fix it (drag the app into Applications).
  - The Check for Updates button never silently does nothing anymore. If the built-in updater isn't running, the app explains why and opens the download page instead.
- **Smoke tests:** 164 passing.

## v2.49-beta
- **Folders that mix file types now clean instead of stopping with an error.** If your folder holds both 8-bit and 16-bit versions of the same shots (a common export leftover), the app used to halt and ask you to move one set out. Now it checks every frame up front, picks the depth most of the sequence uses, quietly evens out the odd frames to match, and just cleans. Your originals are never touched, and a one-line note in the run header tells you it happened.
- **Repaired spots now match the sky around them, always.** Three related fixes to how trail gaps are filled:
  - The first and last frames of a run no longer show faint bright or dark rectangles where trails were removed. The sky's brightness drifts slightly at the very start and end of a night, so patches borrowed from a neighboring frame could sit a few shades off. Every patch is now matched to the sky immediately around it before it's pasted.
  - Repairs near changing light — a wildfire glow, drifting smoke, twilight gradients — no longer leave off-color rectangles. When the light genuinely changes between frames, the app now borrows from whichever neighboring frame matches the local color best, and color-corrects every borrowed pixel to the frame being repaired, so a patch can never show a color that wasn't really there.
  - The last-resort fill (used when no clean neighbor exists, e.g. a slow satellite covering the same spot for three frames) now uses real neighboring sky with the same color matching, instead of a synthesized patch that could look speckled on smooth twilight skies.
- **Faint stars survive repairs better.** Repairs used to blend two neighboring frames together, which dimmed the faintest borrowed stars toward the sky. Repairs now borrow from a single neighbor shifted precisely into place, so borrowed stars keep their full brightness.
- **Smoke tests:** 164 passing.

## v2.48-beta
- **Updates now install themselves with one click, the way they're meant to.** When a new version is available, the in-app update notice downloads it, installs it in place, and restarts Star Trail CleanR for you, on Mac and Windows. It no longer sends you to the website to download and reinstall by hand. (Linux still uses the download page, since it has no built-in installer.)
- **The app now checks for a new version the moment you open it, every time.** Previously the built-in installer only checked on a once-a-day schedule, so a new release could take up to a day to show up. Now it checks on launch and offers the update right away when there's something new.
- **Auto-updates are reliable again.** The behind-the-scenes step that publishes updates to people who already have the app had stopped running, so recent versions weren't reaching existing installs automatically. Publishing now happens automatically on every release, and the release fails loudly if it doesn't go through, so updates can't silently stall again.
- **Smoke tests:** 148 passing.

## v2.47-beta
- **Trail gaps are now filled with matching sky color instead of black.** When a trail is removed, the app rebuilds that spot using the real sky and stars from the frames just before and after. In the few places it can't borrow a clean view — most often where a slow satellite sits on almost the same pixels for three frames in a row — it used to drop in a small black patch. Black disappears in a finished star-trail stack, so you'd never see it there, but it showed up as a dark mark in the individual cleaned frames and flickered through any timelapse made from them. Those spots are now painted with the surrounding sky's own color and grain, the real stars around the gap are kept, and the edges are softly blended so the patch melts into the sky instead of punching a black hole. The main repair (borrowing real sky and stars from neighboring frames) is unchanged.
- **Each cleaned frame now keeps its own capture date and time.** The capture timestamp was being copied from the first photo in each batch of 20 onto all 20 frames, so most cleaned files showed the wrong time and the times jumped every 20 frames. Now every cleaned frame carries its own original date, time, exposure, lens, and GPS exactly as the camera recorded them. (Your filenames were always correct — this only affected the time stored inside the file. Applies to RAW, JPEG, and TIFF.)
- **The run-log link now reads "View Star Log (with run detail)"** so it's clearer what it opens.
- **Smoke tests:** 148 passing.

## v2.46-beta
- **Photos shot in portrait (or with the camera turned) no longer come out rotated.** If your camera recorded an orientation tag, the cleaned files were being rotated an extra 90 degrees, so a portrait shot came out sideways. The app now turns every frame upright internally and saves the cleaned files in the same orientation as your originals, for every format. Landscape photos on a tripod were never affected. If you already cleaned a portrait set, just re-run it to get correctly-oriented files.
- **Smoke tests:** 148 passing.

## v2.45-beta
- **You can now pick a clearer photo to trace your foreground mask against.** The mask painter used to always show the first photo in the folder, which sometimes isn't the easiest one to see the skyline in (clouds, headlights, or a bright glow right along the horizon). A new "Skyline hard to see?" control with left/right arrows sits in the green banner at the top, letting you step through your photos and trace against whichever one shows the ground most clearly. It only changes the background picture you're looking at; the mask you paint is shared by every frame, and your painting, zoom, and pan are kept as you switch. (Single-photo folders don't show the arrows.)
- **Smoke tests:** 148 passing.

## v2.44-beta
- **RAW files are now supported.** Drop in a folder of camera RAW files (Canon CR2/CR3, Nikon NEF, Sony ARW, Fujifilm RAF, Adobe DNG, and most others) and Star Trail CleanR processes them directly. No more converting to JPEG or TIFF first. Every frame in the sequence is developed the same way (fixed brightness, the camera's own white balance) so your final stack stays even. Your output choice is unchanged: pick 16-bit TIFF to keep the RAW's full quality, or JPEG for smaller files.
- **If a folder holds both a RAW and a JPEG/TIFF of the same frame**, Star Trail CleanR asks once which to process (RAW by default). A frame that exists in only one format is always kept.
- **RAW works everywhere:** the folder picker, the foreground mask painter, and the previews all read RAW files.
- **Clearer message when a RAW can't be read.** If a RAW file can't be decoded (a very new or unusual variant, or a damaged file), the app now says so plainly and points you to exporting that sequence as 16-bit TIFF or JPEG.
- **Smoke tests:** 148 passing.

## v2.43-beta
- **Very small images are now caught up front instead of crashing.** If you point Star Trail CleanR at downsized previews or web-sized exports (anything under 1280 pixels on the shorter side), it now stops with a clear message asking you to use your full-size originals, instead of failing partway through with a confusing error. Trail detection needs full-resolution frames, so these were never going to give good results anyway. Real camera files are far larger and are completely unaffected.
- **Folders that hold both a JPG and a TIFF of the same photo no longer crash the last batch.** When both versions of a frame were present, the app counted them twice while planning the run, then removed the duplicates later, which could leave the final batch too short and stop with an error. Duplicates are now removed once, up front (keeping the TIFF), so the count is honest, the batches split cleanly, and no frame gets cleaned twice.
- **The up-front "Estimated Time" no longer shows a wildly wrong number.** It used to freeze a first guess based on your previous run, which could read hours off when this run was much faster (for example switching from large TIFFs to quick JPEGs). It now shows "estimating" briefly, then settles on a figure based on the actual measured speed of this run, so the headline matches the live time-remaining.
- **Fewer false internal error reports.** Silenced a harmless font-related message from a background library that was being mistakenly logged as an error. No effect on your runs.
- **Smoke tests:** 143 passing.

## v2.42-beta
- **Large-image runs no longer run out of memory.** On computers with limited RAM, large photos (especially 16-bit TIFFs) could need more memory than the machine had, and the operating system would kill the run partway through with a confusing error. Star Trail CleanR now checks your photos' size and bit depth and your free memory before each run, and automatically processes fewer images at a time when needed so the run fits in memory and finishes. It always picks the largest amount that fits, which is no slower. If a computer is too tight even at the smallest setting, it tells you plainly to close other programs and try again, instead of crashing.
- **New "View Star Log" link.** After a run finishes, is stopped, or hits an error, a "View Star Log" link appears next to the Star Log on the run screen. Click it to open that run's full log, everything that scrolled by plus a run summary, in your text viewer. Handy for your own records or for emailing if something goes wrong.
- **A cancelled run now saves an honest log.** If you stop a run partway, the saved log shows the real progress made so far (frames cleaned, trails found, and time elapsed) and clearly notes the run was cancelled, instead of reporting all zeros.
- **Smoke tests:** 133 passing.

## v2.41-beta
- **The foreground mask now keeps the AI from looking at the ground at all.** Until now the mask only skipped fully-covered areas and cleaned up afterward, so the AI could still detect trail-shaped things on hills, buildings, or equipment wherever they poked into a partly-sky region. Those false hits were removed from the final result but still showed in the mask viewer, which made it look like a mask had fired on the ground. Now the masked foreground is hidden from the AI before it ever looks, so it never detects on the ground in the first place. Your cleaned images are unchanged for real sky trails; the difference is fewer false detections and a mask view that matches what actually gets repaired.
- **Faint "phantom" lines over empty sky are removed.** The AI sometimes drew a thin, dotted line shooting off a real trail into blank sky where nothing is actually there. These are now spotted (thin, faint, with no real streak underneath) and removed before repair, while real trails and real bright crossings are kept. As a bonus this also cleared up some false bridges, since those stray thin pieces were what the bridge step was wrongly grabbing onto.
- **Mixed portrait and landscape batches now stop with a clear message** instead of a confusing error. One foreground mask can't fit both orientations, so run each orientation as its own batch. An empty foreground mask (nothing painted) is now treated as no mask and simply runs.
- **The up-front "Estimated Time" now shows hours** (for example 1h 7m 50s) instead of running the minutes past 60, matching the live time-remaining line.
- **Smoke tests:** 133 passing.

## v2.40-beta
- **Split trails now reconnect even when the AI can't see the gap.** When the AI breaks one trail into two pieces with an empty stretch in the middle, the app already had a bridge that checks six things (matching angle, matching width, the pieces line up, the gap straddles a tile boundary, etc.) to confirm the two pieces are really one trail. Until now, after those checks passed, it would only join the pieces if a fresh look from the AI re-detected something in the gap. On darker, low-contrast sequences the AI sometimes can't see that middle stretch at all, so the trail stayed broken. Now, once the six checks confirm it's one trail, the pieces are joined regardless, the checks are the decision. The result is fewer broken trails in the cleaned output, especially on faint sequences. Trails that aren't really one piece (and static foreground objects) fail the six checks and are left alone, so nothing gets joined that shouldn't be.
- **Smoke tests:** 133 passing.

## v2.39-beta
- **Diagonal and curved trails now get a tight outline.** The fitter that handles long and curved trails was measuring a trail's thickness as its up-and-down height in each slice of the image. On a steep diagonal or a curve that reads far thicker than the trail really is, so those outlines ballooned into wide bands. It now measures thickness straight across the trail at its true angle, so the outline hugs the trail no matter which way it runs. Straight trails are unchanged.
- **One outline per trail.** When the AI produced extra overlapping pieces sitting on top of a trail another outline already covered, those redundant pieces are now folded in. Each trail shows a single clean outline and gets repaired once instead of several times, which means cleaner repairs and a little less work per frame. Crossing trails and genuinely separate trails are untouched.
- **More reliable gap bridging.** When one trail gets split into two pieces, the step that reconnects them was wrongly rejecting some clearly-straight trails (it judged alignment from the far center of each piece, which exaggerates a tiny angle difference on a long trail). It now judges alignment right at the gap, so straight trails reconnect properly.
- **Smoke tests:** 133 passing.

## v2.38-beta
- **Tighter trail outlines.** The detection outlines now hug each trail more closely, grabbing about 24% less surrounding sky. The thickness (across the trail) and the length (along it) are tuned independently, and both scale with your image so they behave the same at any resolution. The result is a cleaner repair with less chance of disturbing nearby stars.
- **New run stats.** The Run screen now shows two live figures under the trail counter: the average number of trails per frame and the average seconds per frame, so you can see how busy your sky is and how fast the run is going.
- **Slightly faster repair.** A redundant step was removed when repairing each trail, trimming a little time off every frame.
- **Smoke tests:** 133 passing.

## v2.37-beta
- **Faster detection.** The step that fits trail outlines now works on a small cropped region around each detection instead of scanning the whole image for every detection. The results are identical, but that step runs about 3x faster, shaving roughly a minute off a typical run.
- **Clearer progress.** The Run screen now names exactly which frames are being detected and repaired, with the whole-job total, for example "Detecting frames 21-40 (of 450)". The numbers no longer get cut off on large jobs and the progress bars stay put.
- **Smoke tests:** 133 passing.

## v2.36-beta
- **Improvement: Detection is significantly faster on images with a visible horizon or foreground.** Star Trail CleanR now skips AI inference on tiles that are entirely in the foreground — trees, buildings, ground — where trails can never appear. On sequences with a clear horizon in the lower third of the frame, this cuts the detection time per frame by 30 to 60 percent. Sequences that are mostly sky (very low horizon) are unaffected.
- **Improvement: Trail-crossing detection is faster.** The step that separates two crossing trails from a single merged detection now runs 4x faster. It uses a cropped region instead of scanning the full frame, and processes pixels as a batch instead of one at a time.
- **Improvement: Elongation filtering is faster.** The step that rejects blob-shaped detections that are too round to be a trail now runs 2x faster using the same cropping approach.
- **Fix: Gap between trail fragments at tile boundaries is now reliably bridged.** The angle tolerance was tightened and two new geometric checks were added — one confirming the gap closes in the direction the trail is traveling, and one confirming the gap actually straddles a tile boundary. Fixes cases where a trail split at a corner would not be re-joined.
- **Improvement: Time estimate now shows hours, minutes, and seconds** instead of rounded minutes only.
- **Smoke tests:** 133 passing.

## v2.35-beta
- **Improvement: Running time estimate and elapsed time are now shown in minutes and hours only.** The "Time remaining" and "Time elapsed" displays in the Run screen no longer show seconds. Short jobs show "5 min"; longer jobs show "1 hr 46 min".
- **Improvement: Folder selection now shows image dimensions.** After you select a folder, the frame count label now includes the width and height of your images, for example "206 frames found (6,720px x 4,480px)".
- **Improvement: In-depth plain-English documentation added to all pipeline modules.** Each major source file now has a full description of what it does, why, and how the key steps work. Intended for anyone reading the code for the first time.
- **Smoke tests:** 133 passing.

## v2.34-beta
- **Improvement: Static false-positive suppressor is significantly faster.** The suppressor now pre-computes per-component bounding boxes for every frame before comparing, then works entirely within each component's bounding box instead of scanning the full image. On a 40-frame batch of 6000x4000 images, the suppressor step dropped from 36 seconds to under 6 seconds.
- **Smoke tests:** 133 passing.

## v2.33-beta
- **Fix: Download button in the update banner now opens the browser on Windows.** The button was silently doing nothing on Windows due to a platform compatibility issue. It now uses the same method as the pre-launch update prompt, which works correctly on all platforms.
- **Smoke tests:** 133 passing.

## v2.32-beta
- **Fix: Two parallel airplane trails in the same frame are no longer merged into one fat polygon.** When two trails run close together (roughly 40 pixels apart), the grouper was treating them as one trail because their detection masks touched. The merging threshold has been tightened so each trail gets its own polygon.
- **Fix: Curved trails are now traced with multiple fitted segments instead of one straight rectangle.** When a trail curves significantly across the frame (spanning more than 1,500 pixels with at least 5 degrees of angle change), Star Trail CleanR now divides it into overlapping strip segments and fits each one separately. This prevents the single-rectangle fit from cutting across stars on either side of the curve.
- **Smoke tests:** 133 passing.

## v2.31-beta
- **Fix: GPU installation no longer fails with a misleading error on networks that block pytorch.org.** When pytorch.org returns a 403 Forbidden error, Star Trail CleanR now automatically retries the download from a backup server. If both servers are blocked, the error message now explains the situation clearly and suggests connecting to a VPN, with a More Info button linking to step-by-step instructions.
- **Fix: GPU installation error dialog no longer gives wrong advice.** The previous dialog told users to check their internet connection and free disk space regardless of what actually went wrong. The message now shows only the specific reason for the failure.
- **Fix: Batch processing no longer drops the last frame of each batch.** A frame-counting bug was causing the final frame in every batch to be skipped during the trail cleaning pass.
- **Fix: Mask output folder moved.** Detection masks now save to the `cleanr_workspace` folder inside your image folder instead of the `cleaned` folder, keeping all intermediate files in one place.
- **New: Static false-positive suppressor.** Detections that appear in the same location across multiple frames are now automatically suppressed. Stationary bright objects — hot pixels, fixed reflections — that the AI occasionally mistakes for trails are filtered out before repair, so they are no longer blacked out.
- **Improvement: Suppressor now also vetoes detections with bright, non-moving pixels.** A detection where the brightest pixels are fixed across frames, or where the centroid does not move between frames, is treated as a static artifact and skipped.
- **Improvement: Edge rescue is more aggressive.** Trails that pass within 20 pixels of the image edge (up from 5) are now pulled in from the edge and included in the detection.
- **Improvement: Trail grouper minimum area raised.** Small stray detections below 1000 pixels are no longer grouped with larger trails, reducing polygon noise on faint detections.
- **Smoke tests:** 133 passing.

## v2.30-beta
- **Fix: App no longer hangs on first launch on Windows.** A crash-reporting consent question was appearing hidden behind the startup screen, leaving the app waiting for an answer no one could see. The app now loads fully first, then asks the question after the main window is open.
- **Fix: Version history link in About now shows the complete history.** The link was pointing to a branch that only had history up to v1.995.
- **Fix: Trail repair no longer causes solid black rectangles on multi-frame trails.** An offset bug was applying neighbor masks at the wrong positions, causing large areas of sky to be blacked out instead of repaired.
- **Fix: Polygon centering on trails that cross tile boundaries.** When a trail crossed a tile seam, the detection polygon was landing between two detection bands instead of on the actual trail pixels. Polygons now center on the real trail pixels regardless of how the trail was split across tiles.
- **Fix: Polygon length no longer clips when one detection is near the size threshold.** A detection just barely pruned by the width filter was excluding its pixels from the polygon extent calculation, chopping the end off the polygon. All detections now contribute to the polygon length.

## v2.29-beta
- **Fix: Download button in the update banner now links to the correct file.** The Mac download URL was pointing to a .zip that does not exist on the release. It now correctly links to the .dmg installer.

## v2.28-beta
- **Fix: Trail repair no longer blacks out entire components on multi-frame trails.** When a trail spans adjacent frames, the repair now uses sky pixels from all neighbor frames and blacks out only the pixels where a neighbor's own trail mask overlaps. Previously, any mask overlap above a threshold caused the entire component to be skipped and filled with black.
- **Fix: Red nav-light trails with diluted color are now detected correctly.** The red channel check now uses the brightest pixels in the detection mask instead of the average. Masks that include surrounding dark sky were dragging the mean down and causing real nav-light trails to be filtered out.
- **Fix: Splitting a combined trail blob no longer discards a valid single-trail detection.** When two parallel trails overlap in a tile seam zone, the splitter now checks whether both halves are trail-shaped before committing to the split. If one half is a fat blob, it reverts to the original detection.
- **Fix: Polygon tips are now tighter and polygon width is closer to the actual trail.** End-cap padding and perpendicular width were both trimmed to reduce overshoot into surrounding sky.
- **Fix: Short diagonal trails are no longer dropped.** The minimum aspect ratio gate was lowered so trails at wider angles pass through.
- **New: TileFixR Cleaned mode.** A new radio button in TileFixR lets you switch to a view-only mode showing the cleaned tiles with mask contours overlaid. No editing is possible in this mode.
- **Smoke tests:** 133 passing.

## v2.27-beta
- **New: Trail DetectoR v4 is now built in.** The AI model has been retrained on a larger, more diverse dataset. It finds more trails, especially faint ones and those near the edges of the frame. Detection accuracy (mAP50) improved from 0.805 to 0.859.
- **Fix: Trails at tile boundaries are no longer missed.** Star Trail CleanR divides each frame into tiles for processing. A suppression bug was causing detections near tile seams to cancel each other out, leaving gaps in the mask. This is now fixed.
- **Fix: Crossing trails are now detected separately more reliably.** When two airplane trails cross at a shallow angle, they can appear as one connected blob. The splitter that handles this case now works correctly for crossing angles and complex intersections that previously caused one trail to be missed entirely.
- **Fix: Closely spaced parallel trails are no longer merged into one polygon.** Two trails flying close together now each get their own mask instead of being combined.
- **Fix: Small red airplane nav-light blobs are no longer filtered out.** Short red trail segments — typical of a flashing port nav light — were being blocked by a size gate. They now pass through regardless of length as long as the underlying pixels are red.
- **Fix: Run screen now shows the dataset folder and its parent.** When your images are in a folder with a generic name like "TIFF," the run screen now shows "Dataset Name/TIFF" so you can see at a glance which set is being cleaned.
- **Fix: Mask painter always opens in Paint mode.** Previously, if you switched to Erase mode and closed the foreground mask editor, it would reopen in Erase mode next time. It now resets to Paint mode on every open.
- **Smoke tests:** 133 passing.

## v2.26-beta
- **Fix: 8-bit TIFF files are now uncompressed.** Same fix as v2.25-beta for 16-bit — all TIFF output is now uncompressed and compatible with Sequator and other stacking apps that require uncompressed TIFF.
- **Smoke tests:** 133 passing.

## v2.25-beta
- **Fix: 16-bit TIFF files are now uncompressed.** Some stacking software (including Sequator) requires uncompressed TIFF and would reject the files Star Trail CleanR produced. The 16-bit TIFF option now writes uncompressed files, which are compatible with all stacking apps. Files will be somewhat larger on disk.
- **Smoke tests:** 133 passing.

## v2.24-beta
- **New: A fitted polygon layer now sits on top of the YOLO detection.** After the AI finds a trail, Star Trail CleanR fits a tight rectangle to the detected trail pixels — closer-fitting ends, more accurate width, and fragments from the same trail joined into one shape. The repair now works from this fitted polygon instead of the raw AI mask blob, which reduces bleed into surrounding sky.
- **Fix: Repair no longer imports trail from a neighboring frame.** When Star Trail CleanR fills a masked area using pixels from the frames before and after, it now checks whether those imported pixels are themselves trail-bright. Any that are get zeroed out instead of pasted in, leaving clean sky.
- **Fix: GPU error message now says to reboot instead of "Clear GPU Support Files."**
- **Fix: Frame limit field now accepts any number you type, not just preset values from the dropdown.**
- **Smoke tests:** 133 passing.

## v2.23-beta
- **Fix: App no longer crashes on image sets that include TIFF files with an embedded alpha channel.** Some software exports TIFFs with a transparency layer that Star Trail CleanR doesn't need. The app now strips the alpha automatically and notes it in the Star Log, so the run continues without interruption.
- **Smoke tests:** 133 passing.

## v2.22-beta
- **Fix: App no longer crashes on incompatible NVIDIA GPUs (Windows).** Some GPU cards aren't supported by the PyTorch CUDA build we ship. Previously this caused a crash on startup. The app now tests CUDA before committing to it, falls back to CPU automatically, and shows an honest status in Settings: "NVIDIA GPU detected but your card isn't supported by the current GPU pack — running on CPU." When a compatible GPU pack becomes available, the app picks it up automatically on next launch with no action required.
- **Smoke tests:** 132 passing.

## v2.21-beta
- **Fix: Finder Comments now write correctly on Mac.** Cleaned files now show the Star Trail CleanR stamp in the Comments field in macOS Get Info. The previous approach was unreliable; it now uses the same mechanism Finder uses internally.
- **Fix: Friendly message when fewer than 3 frames are selected.** Instead of crashing silently, the app now shows a clear dialog explaining the minimum and noting that Star Trail CleanR works on individual frames before stacking, not a finished star trail image.
- **Tweak: "Warming up the AI trail detector" wording cleaned up.** Removed the word "Still" from the fallback warmup message in the Star Log.
- **Smoke tests:** 132 passing.

## v2.20-beta
- **New: Run details appear at the top of the Star Log when a run starts.** The log now shows which AI model is running, which processor (Apple Silicon, CPU, or GPU), the output format, and whether Second ScrubbeR is on — so you have the full picture without digging through Settings.
- **New: The "Email Me" support link includes your Star Log, version, and OS automatically.** Clicking the link opens a pre-filled email with the last 1,500 characters of your Star Log, your app version, and your OS. Much easier to get the right information for a bug report.
- **Fix: Low memory warning now leads with the right advice.** The warning now tells you to close other open programs first, then reduce the number of images only if that isn't enough. The old message led with reducing frames, which most people don't want to hear.
- **Smoke tests:** 132 passing.

## v2.19-beta
- **Fix: Saving as 8-bit TIFF no longer crashes when source files are TIFFs.** The error (RuntimeError: Error setting from dictionary) happened because reading EXIF from a TIFF source pulled in image-structure tags that the TIFF writer already owns internally. The fix strips those tags before writing and adds a safety-net fallback — the same multi-step approach used for JPEG EXIF since v2.09. Camera metadata (make, model, lens, ISO, GPS, date) is preserved intact.
- **New: Low disk space warning before a run starts.** Star Trail CleanR estimates how much space the cleaned output will need based on your first source frame, checks the output drive, and warns you if it looks tight. You can cancel and pick a different output folder, or continue anyway.
- **Splash screen status text is larger and easier to read.**
- **Smoke tests:** 132 passing.

## v2.18-beta
- **Fix: Progress bar stays "Cancelled" after you cancel a run.** Previously the bar could flicker back to a stale percentage while the subprocess was finishing up. It now locks the moment you click Cancel.
- **Fix: GPU installer now shows which files blocked cleanup.** If a previous GPU install left locked files behind, the error message now names the specific files Windows couldn't remove instead of giving a generic message.
- **Fix: Background worker no longer hangs if a dialog is force-closed.** Two dialogs (mixed-resolution warning, unreadable file prompt) waited indefinitely for user input with no timeout. They now release the worker after 5 minutes if no response, stopping the run gracefully.
- **Smoke tests:** 132 passing.

## v2.17-beta
- **GPU installer now shows download progress on the Main screen (Windows).** When you click Install from the orange banner, the banner transforms in place to show a live download progress bar. No need to switch to the Settings tab to see what's happening. Settings still shows progress too for users who install from there.
- **Fix: Orange GPU banner no longer reappears after a successful install.** After installing GPU support and restarting, the "NVIDIA GPU detected" banner now stays gone — it only appears when GPU support genuinely isn't installed yet.
- **Smoke tests:** 132 passing.

## v2.16-beta
- **Fix: GPU installer no longer crashes on large downloads (Windows).** The progress signal used a 32-bit integer that overflows at 2.1 GB. The PyTorch CUDA wheel is 2.75 GB, so the app crashed every time partway through the download. Fixed — the installer now completes the full download without crashing.
- **Smoke tests:** 132 passing.

## v2.15-beta
- **Fix: Finder Comments now actually appear on Mac.** Cleaned files have always been stamped with the Star Trail CleanR version and website in the EXIF Software tag. The Finder Comments field (Get Info) was supposed to show the same stamp but was always blank. The previous code wrote plain text, which Finder ignores — the fix writes the binary plist format Finder expects.
- **Settings tab spacing fixed.** Each section had a large blank gap below its heading. Replaced the fixed-height text boxes that caused it with auto-sizing labels — spacing is now even across all four sections.
- **Checkbox alignment.** Second ScrubbeR and Crash Reporting checkboxes now have matching left indent.
- **Second ScrubbeR locks during a run.** The checkbox grays out and shows a message while a run is in progress so you can't change it mid-job.
- **Tabs now fill edge to edge.** The four tabs stretch evenly to fill the window width. The first tab no longer disappears when the window is narrow.
- **GPU installer cleanup is more reliable (Windows).** Before installing GPU support, leftover files from a previous attempt are cleared with a 3-attempt retry loop that handles read-only files and Windows antivirus locks. If cleanup still fails, the error now tells you exactly what to do.
- **New: Clear GPU Support Files button (Windows).** In the GPU Acceleration section of Settings — removes all GPU support files so you can start a clean install. If it can't delete everything, it shows you the folder path to delete manually.
- **Smoke tests:** 132 passing.

## v2.14-beta
- **Settings: Crash Reporting toggle.** A new Crash Reporting section in Settings shows whether anonymous crash reporting is turned on or off, and lets you change it at any time. The choice you made at first launch is reflected immediately.
- **Smoke tests:** 132 passing.

## v2.13-beta
- **Fix: GPU support retry now works after a failed install (Windows).** If the first GPU support installation attempt failed partway through, clicking Install again would hit a "Permission denied" error because Windows locked the partially-extracted files. The installer now clears any leftover files before each attempt, so retrying always starts clean.
- **Clearer GPU installation error messages.** A Windows permission error now explains what happened and what to do ("Try clicking Install again"), instead of incorrectly suggesting an internet or disk space problem.
- **Cleaned output files now appear in macOS Finder Comments.** After cleaning, each output file's Finder Comments field (visible in Get Info) shows the Star Trail CleanR version, Trail DetectoR version, and website — the same stamp already written to the EXIF Software tag. Skipped if the file already has a comment. Mac only.
- **Settings polish.** GPU Acceleration section no longer shows a redundant description sentence — the status line below it says the same thing. Mac Intel and Linux users see "CPU processing only — GPU acceleration not available on this device" instead of the ambiguous "CPU — no GPU acceleration."
- **FAQ wording.** "The result is a clean set of frames you can stack into a perfect star trail composite" softened to "...star trail composite. (That's the goal, anyway.)"
- **Smoke tests:** 132 passing.

## v2.12-beta
- **In-app GPU support installer (Windows).** When Star Trail CleanR detects an NVIDIA GPU and GPU support is not yet installed, a prompt appears offering to install it automatically. Clicking Install downloads approximately 3-4 GB from pytorch.org, extracts it into a permanent folder the app installer never touches, and asks you to restart. After restarting, the trail detector runs on your GPU automatically. This is a one-time setup — every future app update picks up GPU support without needing to reinstall it.
- **Fix: GPU support button now works.** The "Install GPU Support" button in Settings (and the banner that appears when an NVIDIA GPU is detected) previously opened the GitHub releases page, which had no NVIDIA download on it. The button now launches the in-app installer described above.
- **Smoke tests:** 132 passing.

## v2.11-beta
- **Settings polish.** "Compute Device" renamed to "GPU Acceleration." "Second Scrub" renamed to "Second ScrubbeR" throughout Settings. "Trail Detector" updated to "Trail DetectoR" in the header, run log, and Settings.
- **Second ScrubbeR trail count fix.** Trails found during the Second ScrubbeR pass are now included in the Trails Detected counter in the upper right. Previously only first-pass trails were counted.
- **Smoke tests:** 132 passing.

## v2.10-beta
- **New: Second Scrub option in Settings.** Runs the trail detector a second time on each frame after rotating it 180 degrees, then merges any newly found trails into the repair pass. Catches trails the first pass tends to miss, especially those at angles the detector underweights. Detection takes roughly twice as long — repair time is unchanged. Turn it on in Settings. Works on CPU and GPU builds. If the second pass fails for any reason, the run continues normally on first-pass results with a warning in the log.
- **Smoke tests:** 132 passing.

## v2.09-beta
- **Crash fix: large camera EXIF no longer kills the save step.** Some cameras (especially Sony and certain Canon bodies) write very large blocks of manufacturer-specific data into their EXIF. When that data was close to JPEG's built-in size limit and we added our Software stamp on top, the save failed with a crash. The fix trims only the unreadable manufacturer blob if needed — all the meaningful metadata (camera model, lens, f-stop, shutter speed, ISO, timestamps, GPS) is preserved. If somehow even that isn't enough, the file saves cleanly without EXIF rather than crashing. Original source files are never affected.
- **Smoke tests:** 132 passing.

## v2.08-beta
- **GPU pack survives updates (Windows).** NVIDIA GPU users previously had to redo the 4 GB CUDA swap after every Star Trail CleanR update, because the installer overwrote the app folder. The GPU files now live in a permanent folder the installer never touches. Set it up once, and every future update continues to use your GPU automatically. If a future release requires a different PyTorch version, the app detects the mismatch, falls back to CPU, and tells you exactly what to do in Settings.
- **Smoke tests:** 132 passing.

## v2.07-beta
- **Trail counter now updates live during detection.** The trails-detected count on the Run page now ticks up frame by frame as the AI scans each image, instead of jumping at the end of each batch after repair. The counter shows in blue while the run is active and turns green when the run finishes.
- **Run log renamed and expanded.** The file saved to your `cleanr_workspace` folder after each run is now named `star_trail_cleanr_log_date_time.txt` (previously `run_summary_...`). It now includes a Camera Info section near the top — camera make and model, lens, date and time the sequence was shot, f-stop, and ISO — pulled automatically from your image files' EXIF metadata.
- **TIFF output now carries full camera metadata.** When cleaning TIFF source files and saving as JPEG or TIFF, the output now correctly inherits the original camera data (make, model, lens, exposure, GPS, etc.). A gap in how the app read EXIF from TIFF files meant this metadata was being lost on TIFF inputs; JPEG inputs were unaffected.
- **Crash fix: corrupt or missing mask file no longer kills the run.** One tester's run failed immediately on batch 1 with no useful error message because a foreground mask file had become unreadable since it was saved. The app now catches this before the run starts and shows a clear dialog: proceed without the mask, or cancel and re-draw it.
- **Settings tab: Compute Device section.** A new section in the Settings tab shows what the AI trail detector is running on — Apple MPS on Apple Silicon Macs, NVIDIA CUDA on the GPU build, or CPU otherwise. Lets you confirm at a glance that GPU acceleration is active.
- **NVIDIA GPU detected: upgrade path now built in.** Warren Hatch confirmed the NVIDIA-Accelerated Build cuts processing time in half on large files. When the app detects an NVIDIA GPU on Windows but you're running the standard build, a Download button now appears in Settings (and in the startup banner) linking directly to the NVIDIA-Accelerated Build. The banner text has been updated to reflect this — it no longer says "coming in a future update."
- **Smoke tests:** 132 passing.

## v2.06-beta
- **Settings tab.** A new Settings tab sits between FAQ and About. The first setting is a "Check for Updates" button that triggers the native update dialog on Mac and Windows (or opens the website on Linux). GPU settings will be added here in a future release.
- **Run summary always fires.** Running a clean batch with no trails found used to produce no end-of-run popup. Now the summary appears regardless.
- **Switching macOS Light/Dark mode no longer cancels a running batch.** The mode switch triggers an app relaunch to rebuild the themed UI; that relaunch now waits until any active run finishes.
- **No startup splash on theme-switch relaunch.** When the app relaunches after a Light/Dark mode switch, it skips the startup splash since the app was already open and imports are cached.
- **Warmup phrases no longer repeat back to back.** The Star Log warmup rotation (shown while the trail detector loads) could show the same phrase twice in a row across consecutive batches. It now always advances to the next phrase.

## v2.05-beta
- **First release with delta updates.** Past releases forced every user to redownload the entire ~600 MB app on every update, even when only a few Python files actually changed. v2.05-beta is the first release published with binary delta files alongside the full bundle. Users on a recent prior version (currently v2.04-beta) only download the bytes that actually changed since their version, typically a small fraction of the full 600 MB. Sparkle handles the delta application transparently. New first-time installs still download the full bundle. Mac only — WinSparkle has no delta-update support, so Windows continues to ship the full bundle each release.
- **Update popup no longer hides behind the splash screen.** v2.03-beta exposed a layering issue: when the startup splash was still on screen and Sparkle's "update available" popup appeared, the popup landed *behind* the splash because the splash claims stay-on-top. v2.05-beta wires a Sparkle delegate that fires the moment a valid update is found, dismissing the splash early so the popup is the only thing on screen.
- **No functional changes** to trail detection, repair, output, or other behavior.

## v2.04-beta
- **Auto-update install no longer fails with "improperly signed and could not be validated."** v2.03-beta finally got the update popup working (the App Translocation fix landed), but clicking Install produced an "Update Error" dialog. Sparkle's logs revealed the new app's outer code-sign seal was broken: PyInstaller ad-hoc-signs the bundle on Apple Silicon, then the build script copies in `Sparkle.framework` and patches the Info.plist, both of which invalidate the seal. Sparkle 2.x has a strict safety check — if the new bundle claims to be code-signed but the signature is corrupt, the update is rejected outright. v2.04-beta re-applies a fresh ad-hoc signature on the outer `.app` after all build modifications, so the seal is intact when Sparkle inspects it.
- **No functional changes** to trail detection, repair, output, GUI, or other behavior. v2.04-beta is the second half of the auto-update fix that started in v2.03-beta.

## v2.03-beta
- **Mac builds now ship as DMG instead of ZIP.** Diagnostic logging in v2.02-beta confirmed the v2.0/v2.01/v2.02 auto-update silent-fail was caused by macOS App Translocation: when a `.app` is unzipped from a downloaded `.zip` and launched without first being moved to `/Applications`, macOS runs the app from a randomized read-only path under `/private/var/folders/.../AppTranslocation/...`. Sparkle correctly detects the translocation and refuses to operate (it can't write back to a read-only path to install an update). The fix is the canonical macOS install flow: ship a `.dmg`, user mounts it, drags the app to `/Applications`, launches from there. macOS does not translocate apps installed from a DMG into a known location. v2.03-beta is the first release that uses DMG end-to-end.
- **First real chance for the auto-update flow to work.** v2.0-beta installed the Sparkle infrastructure but couldn't deliver an update because of translocation. v2.01-beta and v2.02-beta hit the same wall. v2.03-beta breaks the cycle. v2.02-beta users (installed from `/Applications`) launching the app should see the native update popup advertising v2.03-beta within seconds.
- **No functional changes** to trail detection, repair, output, GUI, or other behavior.

## v2.02-beta
- **Diagnostic logging for the auto-update flow.** v2.01-beta was supposed to be the first auto-update test (v2.0-beta installs would see a popup advertising v2.01-beta and install it in-app). The popup never appeared. PyInstaller's `--windowed` mode on Mac swallows Python stderr, so the silent-fail mode was invisible. v2.02-beta adds step-by-step file-based diagnostic logging to `~/.star_trail_cleanr/sparkle_debug.log` covering every stage of Sparkle initialization (framework path lookup, PyObjC import, `objc.loadBundle`, the `SPUStandardUpdaterController` init call, exceptions, and update-check invocations). Read the file after launching to see exactly which step failed.
- **Splash status text refinements.** The splash now shows three messages instead of four: "Initializing…" → "Checking for updates…" → "Warming up the trail detector…". Dropped the "Loading components…" message because the phase it described (Sentry SDK init) finishes in 100-300 ms, faster than the eye can read.
- **Mask painter banner copy update.** Added the *why* to the masking instruction: "You're just marking areas where you know trails won't appear, **so the AI doesn't try to 'fix' the ground.**"
- **No functional changes** to trail detection, repair, or output.

## v2.01-beta
- **First real test of the auto-update flow.** v2.0-beta installed Sparkle (Mac) and WinSparkle (Windows) but the appcast feed was empty, so no update dialog ever fired. With v2.01-beta tagged and signed, the feed now advertises v2.01-beta as the newest version. v2.0-beta installs running the app should see a native update dialog on next launch (or within 24 hours if already running) saying v2.01-beta is available. Click Install, the app downloads only the changed parts, and restarts itself into v2.01-beta. **If it works as designed, every future release from here is in-app.** If anything misbehaves we'll catch it in Sentry or your support inbox and fix it.
- **Startup splash screen.** First launches used to show a frozen-looking GUI for a few seconds while the app warmed up (PyTorch imports, model paths, theme detection, Sparkle init). Now you see a splash window with the STC logo, tagline, `#StarTrailCleanR`, and an animated progress bar while the app loads. Brand-navy bars top and bottom match the main app banner. Stays visible for at least 5 seconds, longer if startup runs longer.
- **UI polish on Setup and Run pages:**
  - Run page community panel (the share-message + email link box on the right): now sits roughly vertically centered in its column at any window height, instead of pinned to the top.
  - Setup page "N frames found" label: moved to its own row above the input field, width-matched to the Browse + Open Folder buttons. Stays centered above them as the window resizes. Replaces the prior fixed-padding workaround that drifted off-center when the window grew.
- **No functional changes** to trail detection, repair, or output. Pure UI polish plus the auto-update test payload.

## v2.0-beta
- **First release with auto-update infrastructure built in.** The app now ships with Sparkle (Mac) and WinSparkle (Windows) embedded. The intent: when a future release is published, the app fetches a small XML feed in the background and pops a native update dialog asking if you want to install. **This is a beta, the auto-update flow has not yet been exercised end-to-end with real artifacts.** The first real test happens when the next release after v2.0-beta ships and v2.0-beta users see (or don't see) the popup. If it doesn't work, we fix it; if it does, every future release is in-app from v2.0-beta forward. Linux stays on the current notification-banner approach for now.
- **Maximized window now uses the extra space.** v1.995 unlocked the height; v2.0 lets the content grow into the unlocked space: the Star Log on the Run page gets taller, the Setup tab's scroll area expands. Buttons, banners, and headers stay their normal sizes.
- **One last manual install.** Existing v1.x users download v2.0-beta from the GitHub Releases page one more time. From there, the app starts checking for updates on its own. Whether the auto-install actually delivers the next release cleanly is what this beta is for.
- **Polish:** the rotating astro phrases during the AI warmup no longer cycle back to "Studying your stars" looking like the run restarted; long warmups settle on a steady "Still warming up the AI trail detector" line. The `#StarTrailCleanR` hashtag in the Run-page sharing message is now bold.
- **Smoke tests:** 132 still passing, plus the bundled-app smoke that runs the actual frozen binary on synthetic frames on Mac Apple Silicon, Mac Intel, Windows, and Linux.

## v1.995-beta
- **Fix: maximize now fills the whole screen on Windows.** Warren reported that clicking maximize only filled the top portion of his monitor with empty desktop below. Root cause: yesterday's run-screen layout work locked the window's minimum and maximum height to a single value so Run tab content would match Setup tab perfectly. That same lock prevented Windows from growing the window vertically on maximize. Removed the maximum-height lock; the minimum stays in place so the Setup tab can never clip below the Clean My Stars button. Trade-off: if the window is noticeably taller than the Setup tab's natural height, the Run tab may show empty space at the bottom — a smaller cost than not filling the screen.
- **Fix: displayed output folder uses consistent forward slashes on Windows.** Same Warren screenshot caught a path-separator inconsistency: the auto-output field showed "L:/for Bruce/Camera 1\cleaned" — forward slashes from Qt's file picker, then a backslash where the GUI appended "cleaned". Two conventions in one path. Now consistent forward slashes regardless of how the input folder arrived (browse picker, hand-typed, or pasted from elsewhere).

## v1.994-beta
- **Smaller download.** Roughly 150 MB stripped from the installer through a five-round bundle audit. No functional changes vs v1.993 — trail detection, repair, output formats, run summary, mask editor are all identical. Targets removed: Qt SDK developer tools that ship inside PySide6 (Assistant, Linguist, Designer, qmlls, qmlformat, qmllint, etc. — they're utilities for *building* Qt apps, not running them); Qt's multimedia plugin folder plus the ffmpeg video/audio codec libraries that backed it (we don't process video); the OpenCV video stack, swapped from opencv-python to opencv-python-headless (same OpenCV, no GUI/video bits we never used); and a handful of orphan Python packages the bundler was pulling in transitively (pip, astropy_iers_data, fontTools, on top of the previous round's matplotlib, pandas, lxml, openai, anthropic, imgviz, labelme). UK testers and others on slow connections feel this most.
- **Why now: prep for v2.0.** The v2.0 auto-update story (in-app Sparkle/WinSparkle updates with delta downloads) is the next milestone. Smaller bundle equals smaller deltas equals faster updates for everyone from v2.0 onward, plus a smaller first install for new users in the meantime.

## v1.993-beta
- **Customer experience lens: TIFFs the worker can read should never trigger a "files have a problem" dialog.** v1.992 added a pre-flight modal that surfaces frames being skipped before a run starts. Useful when something is genuinely wrong, but it was firing on TIFFs that Pillow couldn't parse (BigTIFF, unusual compressions, multi-IFD layouts) even though our worker could process them perfectly. The GUI's scan stage now mirrors the worker's reader ladder: tries Pillow first, falls back to tifffile for TIFFs Pillow can't read. Customers with TIFFs from Photoshop's "Save with Layers" mode, scientific-camera converters, or BigTIFF files now have those frames silently process instead of seeing a confusing dialog.
- **Run-summary log gets head+tail trimming for very large runs.** v1.992 appended the full Star Log to the saved summary text file so a single file is enough to diagnose any run question. For typical runs (50-500 frames) the log is 5-50 KB and passes through whole. For very large runs (1000+ frames) the log can grow into hundreds of KB of repetitive per-frame progress lines, which makes the summary hard to scroll. v1.993 keeps the first 50 and last 100 lines (where the diagnostically interesting content clusters — resolution headers, skipped-files notice, errors, completion summary) and elides the repetitive middle with a clear "X lines elided" marker so readers know it was trimmed and roughly how much. Small runs still pass through whole; the trim only kicks in past ~170 lines.
- **Smoke tests:** +1 structural check that the GUI scan keeps the tifffile fallback in place. Total smoke suite: 132 tests.

## v1.992-beta
- **No more silent frame drops.** A Windows tester pointed the app at a folder of 94 TIFFs and only 51 processed; the other 43 vanished without an error message. Root cause: when Star Trail CleanR scans a folder, it picks the dominant image resolution and silently filters out anything that doesn't match. Useful when needed (one bad portrait-orientation frame mixed in), but invisible to the user. v1.992 makes this visible. Before the run starts, if any frames will be skipped — different resolution, unreadable header, anything — a popup shows up listing exactly what's in the folder ("51 frames at 5568×3712, 43 at a different size") with the first few skipped filenames as examples. User can Continue or Cancel and check the folder first.
- **Run summary now records what got skipped.** The plain-text run summary (saved into your input folder's `cleanr_workspace`) now includes a Frames skipped line broken down by reason, so anyone reviewing a run after the fact can see exactly what processed and what didn't, even if they dismissed the popup at the time.
- **Run summary now includes the full Star Log.** Everything that scrolled in the live run window is appended to the bottom of the saved summary text file. One file is now enough to diagnose any run question — no need to ask testers for screenshots of the log scroll. If a future run drops frames or hits a bad file, the saved summary captures the whole story.
- **Cancel-from-modal exits cleanly.** Cancelling the new pre-flight modal aborts the run before any subprocess starts; the GUI surfaces a "Run cancelled" message and returns to the start page. Same plumbing pattern as v1.99's bad-file modal.
- **Smoke tests:** +3 covering the new signal/slot wiring, that the run summary surfaces skipped counts, and that the saved summary appends the full Star Log. Total smoke suite: 131 tests.

## v1.991-beta
- **International users with accented folder names: every read AND every write now handles your paths.** A Slovak tester's run died on the very first frame because the input folder was `C:\Users\magio\Desktop\Štrba\svetlá\` and Windows' OpenCV uses old file APIs that can't open files whose path contains non-ASCII characters (Slovak `Š`, `ľ`, `á`; same problem hits Czech, German, French, Cyrillic, CJK, every European language with diacritics, and CJK languages). The bug fails BEFORE OpenCV even tries to decode the image, which means our v1.99 fallback ladder (cv2 → tifffile → retry) couldn't help — every retry hit the same Unicode-path failure. v1.991 adds Pillow as a third fallback in the chain for reads, AND adds a Pillow fallback for writes (cv2.imwrite has the same Windows Unicode-path bug). Pillow uses Python's normal file APIs which handle Unicode correctly on every platform, so it transparently rescues affected reads and writes. The popup never fires for affected users — the run just works.
- **Reads covered:** main frame load, JPEG EXIF-rotation re-read, hot-pixel-map read, foreground-mask read, mask-painter image and mask loads. All routed through the same fallback ladder (cv2 → tifffile for TIFFs → Pillow → retry).
- **Writes covered:** hot-pixel map, saved trail-detection masks (when "save masks" is on), and the foreground-mask the user paints in the mask editor. All routed through a new Unicode-safe writer (cv2 first, Pillow fallback on failure).
- **PIL fallback now applies EXIF rotation when the caller asks for color.** `cv2.imread` with `IMREAD_COLOR` honors EXIF Orientation on rotated JPEGs; `IMREAD_UNCHANGED` does not. Our PIL fallback matches that behavior using Pillow's `ImageOps.exif_transpose`, so rotated JPEGs from phones/cameras are oriented correctly even when PIL rescued the read instead of OpenCV.
- **Smoke tests:** 7 new tests lock in the rescue behavior for both reads and writes (PIL fallback on JPEG read, grayscale and uint16 write paths, structural checks that every production cv2.imread/imwrite call site routes through the wrapper). Total smoke suite: 128 tests, still under two seconds.

## v1.99-beta
- **One bad image file no longer kills a whole run.** A Windows 11 tester (Warren) was 113 frames into a 266-frame run when batch 7 hit `_DSC0180.tif` and the worker died with a wall of OpenCV TIFF decode errors. The whole batch was lost and the run had to be cancelled. Now: an unreadable file is handled gracefully. The worker tries a second image-decoding library (tifffile, the scientific TIFF library) when OpenCV refuses, and retries up to three times across roughly four seconds (covering brief external-drive hiccups, USB sleep wake-ups, and similar transient I/O blips). Most files in the "OpenCV can't read this" bucket are recovered silently and the user never sees a thing. If all three attempts still fail, instead of crashing, Star Trail CleanR pauses the run and shows a popup naming the bad file with two clear choices: "Skip this frame and continue" (output gets a one-frame gap) or "Stop Run" (graceful exit, partial output preserved). After the first "skip and continue," a second unreadable file auto-stops the run with a final "multiple unreadable files" notice, in case something is wrong with the source folder more broadly. The notice suggests exporting the whole sequence to JPEGs as the simplest workaround.
- **Per-file diagnostic data flows to Sentry for opted-in users.** When the popup fires, a structured warning event is also sent to crash reporting (only if the user opted into crash reports), with the file path, file size, file extension, OS, and the exact error each reader returned. All events are fingerprinted into one Sentry issue so a tester with many bad files doesn't flood the inbox. The popup itself tells the user the diagnostic data has already been sent automatically — but only when crash reporting is actually on; the line is dropped for users who opted out so the message is never untrue.
- **Fix: Windows 11 testers no longer get tagged as Windows 10 in support emails.** Python's `platform.release()` returns the literal string "10" on both Windows 10 and Windows 11 because Microsoft kept the kernel version at 10.0. The support email body, the run summary written to disk, and the Sentry crash-report tag all relied on that string and so all reported "Windows 10" for Windows 11 users. The fix reads the build number from `platform.version()` instead — build 22000 and above means Windows 11. Three call sites updated, with regression tests so this can't quietly come back.
- **The bad-file popup's mailto link carries a pre-filled subject** so the support inbox can filter "unreadable file" reports cleanly.
- **Smoke tests expanded.** Two new test files lock in the v1.99 contracts: the robust image-read fallback ladder (cv2 success, tifffile rescue when cv2 fails, tuple-form diagnosis on hard failure, grayscale handling, and that the worker still uses the wrapper at every production call site) and the Windows 11 build-number detection (release-string mapping, malformed-input fallback, and that the helper is wired into both the support email and the run summary). Total smoke suite is now 121 tests, still under two seconds end-to-end.

## v1.98-beta
- **Fix: v1.97 crashed on launch for fresh installs.** First-time users (and anyone who'd cleared their saved window position) saw the app die before any window appeared, with a "name 'screen' is not defined" error. The first-launch code branch tries to size the window to 90% of the available screen, but one line that's supposed to look up the active screen was missing — so the very next line referenced something that didn't exist. Added the missing lookup. The crash only fires when there's no saved window geometry, which is why CI smoke and existing installs were unaffected; first reports came in the moment a fresh install of v1.97 launched.

## v1.97-beta
- **Fix: cleaning runs no longer crash when the output folder isn't writable.** A Windows tester running 16-bit TIFF output hit a "PermissionError: [Errno 13] Permission denied" mid-run, mid-stack, with no clear explanation. Common causes: the chosen output folder is on a read-only drive, lives inside a OneDrive synced location that holds a sync lock, has a file open in another app (Photoshop, Lightroom, File Explorer's Preview pane), or is restricted by Windows Defender. Two safety nets now: (1) when you click Clean My Stars, the app first tries to create + write a small probe file in the output folder. If that fails, a clear popup tells you Star Trail CleanR cannot write there and suggests picking a different folder, before any work starts. (2) If a write fails mid-run anyway (an app grabs a file lock partway through, OneDrive interferes after the run is going), the worker now exits with a plain-English error message naming the output folder and likely causes, instead of dropping a Python traceback into the log.
- **Star Log header above the run log.** The cleaning page now shows a centered "Star Log" title over the scrolling run log on the left side. The redundant centered status line that used to echo the most recent log entry has been removed (it was just repeating what the log already showed).
- **Warmup heartbeat: astro phrases during the silent AI-load gap.** First-batch cleaning has a 15 to 30 second window after frames finish loading where nothing visible was happening because the AI model is loading and warming up. The Star Log now streams a rotating set of astro phrases ("Studying your stars," "Hunting for trails," "Sweeping the sky," and others) every 2 seconds with animated dots, so the run never looks frozen. The heartbeat starts the moment frame loading finishes and stops as soon as the first frame is detected.
- **Painted X close button.** The red close button's X glyph drifted off-center because font metrics for the multiplication sign character vary by platform. The X is now drawn directly with two diagonal lines, perfectly centered at any size, on every OS.
- **Email moved to a per-app alias.** Every public email link in the app and on the GitHub README now uses bruceherwig+startrailcleanr@gmail.com. Routes to the same inbox but tags the source so app-related mail is easy to filter.
- **About tab and README copy refresh.** Tighter wording about the Claude Code partnership, switched the project framing to "my free gift" instead of "a free gift," replaced the closing line of the Acknowledgments section with a plain "Thank you, all of you," and dropped em dashes from the FAQ workflow steps and other public-facing copy.
- **Project site link added.** "Project site: StarTrailCleanR.com" now sits at the top of the Links list in both the About tab and the GitHub README.
- **Photos for sale link goes straight to the shop.** Visible link still reads "bruceherwig.com" but it now opens the Square shop's astrophotography category directly.
- **Run-complete summary: "across N twinkling frames."** Small whimsy add to the post-run dialog's trail-count line.
- **Sentry crash-report test coverage tightened.** Added regression tests that pin down the GUI's crash-report payload (stdout preview, stderr preview, OS tag, stdout-line buffer) so they cannot silently regress in a future refactor.

## v1.96-beta
- **Fix: TIFF 16-bit output finally works in the shipped app.** v1.91-beta added the fix that was supposed to make 16-bit TIFF output stop crashing, and the source code change was correct. But every release since (v1.91, v1.92, v1.93) shipped a frozen bundle that was missing the tifffile library entirely, so the moment a user picked "TIFF 16-bit" as their output format they hit "ModuleNotFoundError: No module named 'tifffile'" and the worker died. Root cause: the build script told the bundler to include tifffile, but the build server itself didn't have tifffile installed in the first place, so the bundler had nothing to include. Fixed by installing tifffile (and scikit-image, which had the same latent issue for a feature that's currently turned off) on the build server before the bundle is assembled. The first user to pick TIFF 16-bit on v1.93 hit the crash within an hour of release; this is the unblock.
- **Fix: Intel Mac builds run again.** The library that PyTorch uses to share data with NumPy changed how it talks between version 1 and version 2. PyTorch's Intel Mac build was still compiled against the version 1 protocol, but the build server was installing the latest NumPy (now version 2). Result: every Intel Mac build crashed at the moment PyTorch tried to load, with "Numpy is not available." Fix is a one-word constraint added to the install line: install NumPy, but stay on the 1.x line. Apple Silicon's PyTorch was rebuilt for NumPy 2 already, so it never hit this issue, but the same constraint is applied to all platforms for consistency.
- **Bundle smoke test now exercises every output format, not just JPG.** The pre-release smoke test that runs in CI used to only check that the bundled app could process a frame with JPG output. That's why the missing-tifffile bug slipped through three releases. The smoke test now runs the bundled worker once for each of the three output formats (JPG, TIFF 8-bit, TIFF 16-bit) on three synthetic frames (the worker requires a minimum of three for its repair step). If any format fails to load its dependencies, the build job fails and the broken bundle never reaches users.
- **Run Complete dialog copy polish.** Header now reads "Your skies are scrubbed!" (exclamation, not period). Summary line is forced onto two deterministic lines instead of wrapping wherever the window decides. Stacker examples picked up ", etc." in both the Run Complete dialog and the FAQ tab. Summary now reads "trails from your stars" instead of "trails from your skies" (the header still says "skies").
- **(For the curious: v1.94 and v1.95 were tagged but never released.)** v1.94 carried the tifffile bundle fix but its CI failed at a frame-count bug in my new smoke test. v1.95 fixed the smoke test but Intel Mac CI then crashed on the NumPy ABI issue above. v1.96 is the version that actually ships the tifffile fix to all four platforms (Mac Apple Silicon, Mac Intel, Windows, Linux) plus the dialog tweaks accumulated along the way.

## v1.93-beta
- **Fix: Apple Silicon Mac users no longer crash during the AI warmup step.** The version of PyTorch we ship hadn't implemented one of the operations (NMS) for Apple's GPU yet, so the model crashed the moment it tried to run on the GPU — which is the default on every M-series Mac. The fix tells PyTorch to fall back to the CPU for that one operation, invisible to the user, no real performance impact. Crash reports came in from two Apple Silicon testers within 24 hours, which is how we caught it.
- **Bundled font for consistent appearance across Mac, Windows, and Linux.** Earlier versions relied on each operating system's default font (San Francisco on Mac, Segoe UI on Windows). The same point size renders at different widths in those fonts, which caused some controls to clip text on Windows even though they looked fine on Mac (most visibly the JPEG quality field). The app now ships with the open-source Inter font and forces every label and button to render in it, so widget widths are identical on every platform.
- **Setup page tightened so all six steps and the Clean My Stars button fit on first launch.** Hint text now sits next to each step heading instead of on its own line, vertical spacing reduced, and the window opens at 1100x950 centered on the screen the first time you run it. Below that size the action button always stays visible.
- **The "run complete" summary is now a centered popup window.** It used to be an inline panel that fought the log area for vertical space and could partially cover the Back to Setup button. Now the popup opens centered, shows the full summary (trails swept, time saved, estimate vs actual), and has Open Cleaned Folder and Close buttons. Closing leaves you on a clean processing page with the full log visible.
- **Step 1 reworded to "Select Folder with Your Star Trail Images".** Some Windows testers thought they should pick individual image files because Windows' folder picker doesn't show file thumbnails the way Mac's does. The new wording makes the requested action unambiguous.
- **Many cross-platform polish fixes.** Close button "X" now centers cleanly. Support button heart is the right size again. JPEG quality field width fits on every OS. FAQ and About text scaled correctly for the new font. Click thresholds tuned for Mac trackpads (a soft tap now registers as a click everywhere it should).

## v1.92-beta
- **Fix: app no longer crashes when loading 16-bit TIFFs on Windows.** A Windows tester running 16-bit TIFFs through v1.91 hit "Cannot handle this data type: (1, 1, 3), <u2" the moment a batch started. Root cause: the trail detector was re-reading the file from disk with an OpenCV call that's supposed to convert 16-bit images to 8-bit, but on Windows for certain Lightroom-exported TIFFs that conversion silently doesn't happen, and a 16-bit array slipped into a library downstream that has no 16-bit color mode. Two-part fix: the worker now hands the detector its already-prepared 8-bit copy directly (no redundant disk read), and the detector itself has a defensive normalizer that forces every input to 8-bit, 3-channel color before the AI sees it. Whatever bizarre TIFF a user feeds in, it cannot crash the detector again. Output 16-bit precision is unchanged: the 8-bit copy is just for the AI's eyes; original 16-bit pixels still flow through repair and out to a real 16-bit TIFF if you picked that format. Also rewrote the regression test using a real-world 16-bit TIFF writer so this exact failure can never silently ship again.
- **Crash reports from inside the cleaning step now reach the developer.** Previous versions only reported crashes that happened in the main app window. The actual cleaning work runs in a separate background process, and crashes there were invisible. Two new safety nets: the background process now reports its own crashes when the user has opted in, and the main app captures any background-process error text and forwards it as well, so even crashes that die before reporting can start are still caught. Privacy is unchanged: nothing is sent if the user did not opt in, and no images, paths, or personal information are collected.

## v1.91-beta
- **Fix: TIFF 16-bit output no longer crashes.** A Windows tester saw "Cannot handle this data type: (1, 1, 3), <u2" when he picked TIFF 16-bit as his output format. Turns out the line of code that writes 16-bit TIFFs has been broken since v1.0-beta (it asked Pillow to do something Pillow does not actually support), but you could only reach it once you had a 16-bit TIFF input working — which v1.9-beta is the first version to support. So the moment 16-bit input was unblocked, the latent output bug surfaced. The 16-bit TIFF write now uses a different library (tifffile) that handles 16-bit RGB cleanly. Pixel values, color profile, and DPI all preserved through the write. Most users will never have noticed because the default output format is JPG.

## v1.9-beta
- **Fix: app no longer crashes on first run.** v1.81-beta would fail on the very first batch with a "ModuleNotFoundError: No module named 'skimage'" message. The error was triggered by an unused import that fired before the first frame even loaded. Removed.
- **Fix: log lines now read correctly on Windows.** Some users saw garbled characters like "_DSC0023.tif â€" 0 trails" in the processing log. The worker was writing UTF-8 text but Windows was reading it as a different encoding by default. Fixed on both ends: the worker now uses plain ASCII in log lines, and the reader is forced to UTF-8.
- **Setup page now scrolls.** On smaller laptop screens, especially Windows laptops at 100% DPI, some users saw the section headings clipped at the top with no way to reach Step 6 or the Clean My Stars! button. The setup page now scrolls vertically when the window isn't tall enough to show everything at once.
- **Run summary saved to disk.** At the end of every cleaning run, the app now writes a small text file alongside the cleaned images with the run details: how many frames, how many trails removed, elapsed time, estimate vs. actual. Useful for sharing results or comparing runs.
- **First Linux release.** A Linux 64-bit build is now available alongside Mac (Apple Silicon and Intel) and Windows. Tested on Ubuntu 22.04 and newer, Debian 12 and newer, Fedora 36 and newer. Download the tar.gz, extract, run the StarTrailCleanR binary inside.

## v1.81-beta
- **16-bit TIFF input now works on Windows.** A Windows tester reported a crash on a 50-frame run of 16-bit TIFFs exported from Lightroom (Nikon Z6ii). The trail detector was handing the file path to its scanning library, which then re-opened the file with a loader that doesn't understand 16-bit color and crashed with a cryptic data-type error. Fix: hand the scanning library the already-loaded image directly, bypassing its built-in loader entirely. 16-bit TIFFs from any camera and any export tool now run cleanly on both Mac and Windows. Also added a regression test so this exact failure can never silently come back.
- **Now ships with Trail Detector v3 out of the box.** Earlier versions bundled Trail Detector v2 and offered v3 as an in-app download via the orange update banner. If the banner didn't reach a user (network blocked, dismissed, or the user started a run before the background check finished), they were stuck on v2. v1.81-beta bundles v3 directly so every new install starts on the latest detector. Existing users who already downloaded v3 through the banner are unaffected.
- **Slope-match merge from v1.8-beta has been turned off.** v1.8-beta added a step that tried to merge trail detections that crossed between the AI's scanning windows. Field testing on real frames showed the merge was producing visible artifacts on some trails (oversized repair zones, neighboring trails being merged when they shouldn't be). The merge is now off; the app falls back to the cleaner v1.7-beta detection behavior. We'll revisit cross-window stitching with a different approach in a future release.

## v1.8-beta
- **Trails that span more than one of the AI's scanning windows are now stitched back together.** Long satellite trails that cross multiple tiles used to come out as several disconnected pieces in the cleaned output, because the existing duplicate-remover step looked at bounding-box overlap and didn't know trails are long and thin. A new merging step glues those pieces back into one trail when they really are pieces of the same physical streak — same slope, sitting on the same line, with masks that actually share pixels. Cleaner repair zones on long trails, less stair-stepping at tile boundaries.

## v1.73-beta
- **Optional anonymous crash reporting.** The first time you launch this version, the app asks if you'd like to send anonymous crash reports. If you say yes, the app sends an automatic report (stack trace, operating system, app version) when something crashes, so the bug can be found and fixed. If you say no, nothing is sent. Either way, no images, no folder paths, and no personal information are ever collected. Helps the developer fix problems users hit in the wild without making them email a bug report.

## v1.72-beta
- **Light + dark mode now both render correctly.** Every banner, button, card, and tab has been wired through one central color list with light and dark variants. Section headings, hint text, and disabled buttons all read properly in both modes. If you toggle macOS Light/Dark while the app is open, it relaunches automatically with your folder selections preserved.
- **FAQ and About tabs have breathing room.** The text inside each tab no longer hugs the edges of the panel.
- **Desktop launcher cleanup.** Only one Star Trail CleanR icon shows in the dock now instead of two. The launcher quits itself the moment it has handed off to the running app. Developer-only change; doesn't affect end users.

## v1.71-beta
- **Cleaned files now carry a Star Trail CleanR stamp.** Open any cleaned image in Photoshop, Lightroom, macOS Finder, or Windows Explorer and the Description / Software / Comments field reads "Star Trail CleanR v1.71 / Trail Detector v3 / www.startrailcleanr.com". All original camera info (make, model, lens, exposure, date) is preserved unchanged.
- **DPI metadata preserved.** If your source images are 300 DPI, the cleaned output stays 300 DPI instead of being reset to 72. Same idea for any other DPI value. Purely cosmetic fix but avoids confusion in print workflows.
- **Mac app icon renders at the right size in the Dock.** The app icon now follows Apple's Big Sur safe-area spec (824 pixel design inside a 1024 pixel frame with transparent margin). The previous icon filled the full frame, so macOS rendered it larger than every other Mac app icon. No change on Windows, which renders full-bleed by design.
- **Desktop dev-mode icon.** When Bruce launches the app from his Desktop AppleScript wrapper, the running process's Dock icon now shows the Star Trail CleanR icon instead of the generic Python rocket. Developer-only change; doesn't affect end users.

## v1.7-beta
- **Tighter trail repair.** The app was occasionally painting over more sky than it needed around a trail. When a trail sat right on the border between two of the AI's scanning windows, both windows detected the same trail and the step that combined them unioned the two detections into one inflated shape. Fixed by keeping the higher-confidence detection and dropping the duplicate, instead of merging them. Cleaner repair zones, especially noticeable around bright stars sitting close to a trail.

## v1.6-beta
- **Open Folder buttons** next to Browse in Steps 1 and 2 of the setup page. Click to jump straight to that folder in Finder (Mac) or Explorer (Windows). Greyed out when the path field is empty or the folder doesn't exist yet.
- **Image count setting is now sticky**: changing the input folder no longer resets your "Number of Images to Process" choice. It stays wherever you left it.
- **Trail Detector version now shows a "v" prefix** in the header (e.g., "Trail Detector v3") to match how releases are tagged on GitHub.
- **NVIDIA GPU detection**: if you have an NVIDIA graphics card, the app now detects it at launch and shows a small banner letting you know full GPU support is coming in a future update. No action needed; dismissible.

## v1.5-beta
- **Update check on startup**: when a newer version of Star Trail CleanR is released, the app now shows a banner with a Download button. Clicking opens your browser to the download page. Nothing auto-installs; you stay in control.
- **Trail detector updates**: when a new trail detector is released, the app shows a card with the name, what's better, and credits to community contributors. Click Download to pull the new detector; it takes over on your next run. Click Not right now to skip for this launch.
- **Active detector shown in the header**: under the version number, the header now shows which Trail Detector is currently loaded (e.g., "Trail Detector 2").
- **New Mac installer for Intel users**: the download page now offers a separate "Mac (Intel)" installer for older Intel-based Macs. Apple Silicon users keep using the existing Mac Apple Silicon download.
- **Automatic hardware selection**: the app now picks the best available hardware at runtime. NVIDIA first if you have one, then Apple's fast-processing mode on Apple Silicon, then regular CPU. No setup needed.

## v1.4-beta
- Windows installer now ships inside a zip wrapper. Microsoft Edge was quarantining the unsigned installer with a Defender SmartScreen warning whose "Keep" option was buried in a hidden dropdown next to the "Delete" button, and most novice users never found it. Wrapping the installer in a zip sidesteps that gate entirely. Download the zip, right-click and choose "Extract All...", then double-click StarTrailCleanRSetup.exe inside the extracted folder. The familiar "Windows protected your PC" warning still appears at install time and is handled the same way ("More info" then "Run anyway"). Mac unchanged.

## v1.3-beta
- Stable download links: the Mac zip and Windows installer can now be linked from one permanent URL each, no more updating links every release.
- JPEG quality default raised from 80 to 95 to eliminate visible 8x8 block artifacts that showed up in the sky after stacking 100+ frames. Old default was inherited from web-image conventions and was wrong for star-trail stacking.
- End-of-run summary now reads "airplane and satellite trails" instead of just "airplane trails", which matches what the app actually removes.
- Resolution check is faster and quieter: no more "scanning 1/22, 2/22..." lines on every batch. The check happens once at the start of the run; batches just load straight into processing.
- "Loading YOLO model..." renamed to "Loading AI trail detector..." in the run log.

## v1.2-beta
- Windows now ships as a one-click installer instead of a raw zip. The new Setup file is a single .exe that installs the app to Program Files, creates a Start Menu shortcut, and registers a real uninstaller. No more 60,000-file Explorer extract.
- The installer is much smaller than the old zip thanks to LZMA2 compression.
- Mac unchanged for now. Mac handles the .app-in-zip cleanly because macOS treats the bundle as a single item.

## v1.1-beta
- Fixed a crash on Windows where the app tried to load the AI model from a local folder that doesn't exist on the tester's machine. The model is now bundled inside the app itself.

## v1.0-beta
A full rewrite. Everything below is new since v0.19-beta.

**Release-testing fixes (v1.006–v1.009):**
- Fixed a crash on first cleaning run caused by a missing math library in the frozen app
- Mask Painter: Back button now looks and behaves like a real button
- Mask Painter: cursor switches back to a normal arrow when you move off the image into the gray margin
- Mask Painter: zoom now anchors to the center of the view instead of the top
- Mask Painter: brush-size scroll step smoothed out so the brush grows at a sensible pace on trackpads and mice

**Main v1.0-beta features:**
- Native desktop app (macOS and Windows), no more browser window
- New AI trail detector trained on thousands of real astrophotography frames, including a community dataset from gkyle
- Star Bridge repair that borrows clean pixels from the frames before and after, so removed trails blend in seamlessly
- Silent ground-only hot-pixel fix, cleans stuck and dead pixels on the landscape without touching the sky
- Dark mode and a proper tabbed interface
- Logo and banner across the top
- Mask Painter tool for editing the ground mask when you want manual control
- "Scrubbing the stars" run screen with live progress, time elapsed, trails swept, and an estimated time to finish
- End-of-run stats: total trails removed, total frames cleaned, total time, and an estimate of how much manual editing you just skipped
- JPG or TIF output with a JPEG quality slider
- Live frame count when you pick a folder
- All labels are selectable so you can copy paths, values, and numbers
- Have a suggestion? There's a mailto link in the About tab

## v0.19-beta
- Fixed "not open anymore" error on Mac when relaunching after closing the browser tab
- Improved time estimate accuracy for high-resolution cameras — a 36MP camera now shows a realistic estimate instead of the 20MP reference time
- Updated accepted file types label in the interface (.JPG, .TIF 8 & 16 bit)

## v0.18-beta
- Fixed batch count estimate — the "Est. batches" number now always matches the actual number of batches processed

## v0.17-beta
- Fixed relaunch on Mac: closing the browser tab and reopening the app now brings back the existing session instead of showing "application not open" error

## v0.16-beta
- Added 16-bit TIFF support — the app now correctly detects and processes 16-bit TIF files without removing stars
- Improved detection accuracy for high-resolution cameras (35MP, 45MP, etc.) — processing time and false detection counts now scale correctly with image size

## v0.15-beta
- Fixed Unicode crash on Windows when processing files with special characters in output
- Removed hardcoded Mac file paths that caused errors on other systems
- Improved placeholder text throughout the interface

## v0.14-beta
- Fixed Windows launch crash (WinError 10061) caused by port binding conflict on startup

## v0.13-beta
- Version number now displays automatically in the app title from the release tag
- Added resolution check — files with mismatched resolutions in the same folder are flagged and skipped
- General interface text improvements

## v0.12-beta
- Fixed file discovery — the app now accepts any image filename and extension (JPG, JPEG, PNG, TIF, TIFF), not just files named IMG_*.jpg

## v0.11-beta
- Fixed app crash when relaunching after closing — now uses a random port to avoid conflicts with the previous session

## v0.10-beta
- First public release
- Gradio web interface with folder browse, output folder, frame limit dropdown, and progress bar
- Live status updates during processing
- Opens output folder automatically when done
- Mac (Apple Silicon) and Windows builds
