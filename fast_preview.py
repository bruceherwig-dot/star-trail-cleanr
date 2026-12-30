"""fast_preview.py -- the TURBO worker: one quick star trail picture with
the airplane and satellite lines taken out, in minutes instead of a full clean.

WHAT IT IS (and is not)
-----------------------
A QUICK LOOK, not the finished product. It never writes cleaned frames, never
touches the manifest or the cleaning engine, and never changes an original. It
reads the frames, finds the long bright lines that appear in only ONE frame
(brighter than both the frame before and the frame after), blacks those few pixels
out in that frame's copy in memory, and lighten-max stacks everything into a single
JPG. Black is invisible in a lighten-max stack, so the real stars from the other
frames fill the gap.

It uses NO AI model. It is plain NumPy and OpenCV (both already in the app), so
there is nothing to compile and nothing extra to bundle. The detector began as a
prototype built with Codex in December 2026 (runs/fast_stage1 and
runs/codex_fast_detector hold the evidence). Measured on nine nights, about
0.04 to 0.12 seconds a frame on a 5-thread laptop-class Mac.

KNOWN LIMITS (say these out loud wherever the button is explained)
- It can still MISS a long, faint, dotted line. (A very bright double-line plane that used to
  be missed on a 15-second-exposure night is now caught by `bright_regions`.)
- It can leave one faint diagonal on a few nights.
- It writes one stack only: no cleaned frames, no video, no frame-by-frame review.
DEEP CLEAN (the full AI clean) is the finished version.

HOW THE APP RUNS IT
-------------------
Like the other helpers: a separate process (`--cleanr-worker fast_preview.py` in the
frozen app), so it cannot freeze or crash the window. Arguments:
  --manifest FILE   ordered frame list, one path per line (the app's own order)
  --folder DIR      the photo folder (to find a painted foreground mask)
  --output DIR      the output folder (its "STC Extras" holds the painted mask)
  --save-as FILE    where to write the picture (the app asks the person); without it the
                    picture goes in the output folder's "STC Extras"
Progress is printed as `FASTPREVIEW <done>/<total>` and the end as
`FASTPREVIEW_DONE <path>`. On failure it prints `FASTPREVIEW_ERROR <message>` and exits 1.

The painted foreground mask (STC Extras/foreground_mask.png) is honoured: nothing
is blacked out inside it.
"""
import argparse
import json
import os
import sys
import time
import traceback
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import cv2
import cv2 as c
import numpy as np

from modules import faint_red
from modules.step_timer import count as step_count, snapshot, step as timed

OUT_NAME = "STC_fast_preview.jpg"


def make_off(w):
    off=np.zeros((32,17),np.int64)
    for i in range(32):
        a=i*np.pi/32
        for j in range(-8,9):
            cx=2*j*np.cos(a); sy=2*j*np.sin(a)
            r=lambda v:int(np.sign(v)*np.floor(abs(v)+0.5))
            off[i,j+8]=r(cx)+w*r(sy)
    return off

def scan_np(src,t):
    """Seed finder: marks every pixel that sits on a short bright ridge in any of 32
    directions (same rule as the compiled helper it replaced, with identical output)."""
    h,w=src.shape
    off=make_off(w)
    flat=src.ravel()
    out=np.zeros(h*w,np.uint8)
    m=np.zeros((h,w),bool); m[20:h-20,20:w-20]=True
    m&=src>=t
    K=np.flatnonzero(m.ravel())
    done=np.zeros(len(K),bool)
    for i in range(32):
        idx=np.flatnonzero(~done)
        if len(idx)==0:break
        k=K[idx]
        o=off[i]
        g=lambda j:flat[k+o[j+8]].astype(np.int16)
        ok=(g(-3)+g(3)>=t)&(g(-6)+g(6)>=t)
        idx=idx[ok];k=k[ok]
        if len(k)==0:continue
        vs=np.stack([flat[k+o[j]] for j in range(17)]).astype(np.int16)
        s=np.minimum(vs,2*t).sum(0); n=(vs>=(t+1)//2).sum(0)
        ok=(n>=11)&(s>=15*t)
        idx=idx[ok];k=k[ok];s=s[ok]
        if len(k)==0:continue
        d=off[(i+16)%32][10]
        side=np.zeros(len(k),np.int64)
        for j in range(17):
            side+=np.minimum(flat[k+o[j]+d].astype(np.int16),2*t)+np.minimum(flat[k+o[j]-d].astype(np.int16),2*t)
        ok=(s-side//2)>=10*t
        hit=idx[ok]
        out[K[hit]]=255;done[hit]=True
    return out.reshape(h,w)



def seeds(a,b,d,gm):
    r=c.subtract(b,c.max(a,d))
    # The noise level is judged twice, from the whole picture and from the sky alone, and the
    # quieter reading is used. Judged from the sky alone it can come out high on a few frames,
    # the star-field protections (t==2) switch off, and moving stars are cut into dashes. The
    # mask still keeps every removal off the ground.
    s=r[::13,::13].copy()
    noise=np.percentile(s,95)
    if gm is not None:
        sky=s[gm[::13,::13]==0]
        if sky.size==0:
            raise ValueError('The foreground mask covers the whole picture, so there is no sky to clean. Open the mask and paint only the ground.')
        c.subtract(r,gm,r)
        noise=min(noise,np.percentile(sky,95))
    t=max(2,int(noise*1.35+.5))
    out=np.zeros_like(r)
    out=scan_np(np.ascontiguousarray(r),t)
    lines=c.HoughLinesP(out,1,np.pi/720,18,minLineLength=28,maxLineGap=24)
    dots=[]
    if t==2:
        bright=c.compare(r,2,c.CMP_GT)
        if c.countNonZero(bright)<r.size*.008:
            # Suppress busy patches before searching sparse flashes.
            c.subtract(bright,c.compare(c.blur(bright,(31,31)),28,c.CMP_GT),bright)
            runs=c.HoughLinesP(c.dilate(bright,np.ones((3,3),np.uint8)),1,np.pi/540,12,minLineLength=38,maxLineGap=33)
            if runs is not None:dots=sorted(runs[:,0].astype(float)*2+.5,key=lambda l:-np.linalg.norm(l[2:]-l[:2]))[:45]
    return t,r,dots,[] if lines is None else sorted(lines[:,0].astype(float)*2+.5,key=lambda l:-np.linalg.norm(l[2:]-l[:2]))

def note(log,rule,line):
    """Scoreboard only: record which rule threw a candidate line out (tools/turbo_scoreboard.py).
    `log` is None in the app, so this does nothing there."""
    if log is not None:
        log.append((rule,*(int(round(float(v))) for v in line[:4])))


# On a quiet night a candidate line is dropped when the picture around its middle moves a lot between
# the frames either side (branches, water). A star-rich sky moves like that too, so a long line, which
# scenery does not fake, skips that check.
LONG_LINE = 300             # half-size pixels
BUNDLE_MIN = 14             # narrowest dim bundle of side-by-side lines, full-size pixels


def verify(a,b,d,t,o,ls,dots,log=None):
    tracks=[]
    for ii,l in enumerate(ls[:100]+dots):
        dotted=ii>=min(100,len(ls))
        p=l[:2];u=l[2:]-p;L=np.linalg.norm(u);u/=L;v=np.array([-u[1],u[0]])
        x,y=np.round((p+l[2:])/4).astype(int)

        if any(abs((q[:2]-p)@v)<7 and abs((q[2:4]-p)@v)<7 and min((q[:2]-p)@u,(q[2:4]-p)@u)<L+20 and max((q[:2]-p)@u,(q[2:4]-p)@u)>-20 for q in tracks):continue
        def strip(start,end):
            s=np.arange(start,end,dtype='f');w=np.arange(-14,15,dtype='f')[:,None]
            X,Y=[np.float32(p[i])+s*np.float32(u[i])+w*np.float32(v[i]) for i in (0,1)]
            def rd(im):return c.remap(im,X,Y,c.INTER_LINEAR)
            left,right=rd(a),rd(d)
            base=c.min(left,right)
            return c.subtract(rd(b),c.max(left,right)).astype('f'),base.astype('f')
        r,base=strip(0,int(L))
        # Wide luminous trails may have two rails separated by a darker centre. A plane can also leave
        # several lines side by side, each sitting where the next one expects empty sky; on a quiet
        # night that bundle may be dim, so it gets a lower brightness bar, and then it has to be
        # wide: this path skips the safety checks below, and a single thin line must not.
        bright=2<t<11 and L>140 and np.median(r[10:19])>32
        if bright or (t<4 and L>140 and np.median(r[10:19])>12):
            s=np.arange(-18,int(L)+18,dtype='f')
            w=np.arange(-40,41,dtype='f')[:,None]
            X,Y=[(p[i]+s*u[i]+w*v[i]).astype('f') for i in (0,1)]
            def samp(img):return c.remap(img,X,Y,c.INTER_LINEAR)
            wide=c.subtract(samp(b),c.max(samp(a),samp(d)))
            avg=np.median(wide[:,20:-20],axis=1)
            visible=np.flatnonzero(avg>max(10,2*t))
            if len(visible)>=7 and (0 if bright else BUNDLE_MIN)<=np.ptp(visible)<40 and max(avg[:4].mean(),avg[-4:].mean())<(t if t>3 else 5):
                step_count("turbo.wide_trail","found")
                shift=(visible[0]+visible[-1])/2-40
                mid=p+shift*v
                tracks.append([*np.round(mid-14*u).astype(int).tolist(),*np.round(mid+(L+14)*u).astype(int).tolist(),int(np.ptp(visible)/2)+5])
                continue
        # Persistent edges and surfaces can move in the breeze or catch light.
        if t>=11 and np.ptp(np.median(base,axis=1))>t:note(log,'background has an edge or surface',l);continue
        if t==2 and L<LONG_LINE and c.countNonZero(c.compare(o[max(0,y-60):y+60,max(0,x-60):x+60],2,1))<6000:
            if np.median(np.ptp(base,axis=0))>15:note(log,'background changes across the line',l);continue
            # Large amounts of motion adjacent to a candidate indicate moving scenery
            patch=np.s_[max(0,2*y-80):2*y+80,max(0,2*x-80):2*x+80]
            if c.countNonZero(c.compare(c.absdiff(a[patch],d[patch]),10,1))>1550:note(log,'too much movement around it',l);continue
        if t==2 and np.ptp(np.median(base,axis=1))>7:note(log,'uneven background',l);continue
        if dotted:
            peak=r[11:18].max(0)
            if np.sum(peak>=5)<6 or np.sum(peak>=5)<2*np.sum(r[:7].max(0)>=5)+2*np.sum(r[-7:].max(0)>=5):note(log,'dotted: too little light or too much beside it',l);continue
            hot=np.flatnonzero(peak>=4)
            if len(hot)<5:note(log,'dotted: too little light or too much beside it',l);continue
            groups=np.split(hot,np.where(np.diff(hot)>5)[0]+1)
            loc=np.array([np.mean(g) for g in groups])
            if len(loc)<4 or np.ptp(loc)<62 or np.max(np.diff(loc))>70:note(log,'dotted: too few dashes or gaps too wide',l);continue
            if (r[:7]>4).mean()+(r[-7:]>4).mean()>.055:note(log,'dotted: too little light or too much beside it',l);continue
            tracks.append([*np.round(p-10*u).astype(int).tolist(),*np.round(p+(L+10)*u).astype(int).tolist(),5])
            continue
        # Fit ridge in 12-pixel sections, limiting influence of isolated stars
        n=int(L)//12
        z=np.minimum(r[9:20,:n*12],6*t).reshape(11,n,12).mean(2)
        z=np.maximum(z-.45*t,0)
        weights=z.sum(0)
        sel=weights>t
        if sel.sum()<max(4,.55*n):note(log,'line too broken',l);continue
        shift=np.arange(-5,6)@z/np.maximum(.01,weights)
        slope,offset=np.polyfit((np.arange(n)*12+5.5)[sel],shift[sel],1)
        if abs(slope)>.09:note(log,'line direction would not settle (curve?)',l);continue
        p=p+offset*v;u=u+slope*v;u/=np.linalg.norm(u);v=np.array([-u[1],u[0]])
        n=int(L)//10
        r,_=strip(-120,n*10+120)
        rr=np.minimum(r,t*5)
        bg=(rr[:5].mean(0)+rr[-5:].mean(0))/2
        score=np.maximum(rr[13:16].mean(0),rr[11:18].mean(0))-bg
        scores=score.reshape(-1,10).mean(1)
        good=np.flatnonzero(scores>.66*t)
        main=good[(good>=12)&(good<12+n)]
        if len(main)<max(5,.62*n) or np.median(scores[12:12+n])<.88*t:note(log,'line too broken or too faint',l);continue
        grp=max(np.split(good,np.where(np.diff(good)>4)[0]+1),key=lambda g:np.isin(g,main).sum())
        if len(grp)<5:note(log,'line too broken or too faint',l);continue
        lo,hi=int(grp[0]),int(grp[-1])+1
        profile=rr[:,lo*10:hi*10].mean(1)-bg[lo*10:hi*10].mean()
        if profile[12:17].max()<t or profile[12:17].max()<1.35*max(profile[5:8].mean(),profile[-8:-5].mean()):note(log,'does not stand out from beside it',l);continue
        radius=3
        for j in range(3,10):
            if max(profile[14-j],profile[14+j])>.45*t:radius=j+1
        if radius>=7 and (t>=11 or (t==2 and profile.max()<7)):note(log,'too wide',l);continue
        radius=min(11,radius+1)
        tracks.append([*np.round(p+(10*lo-127)*u).astype(int).tolist(),*np.round(p+(10*hi-113)*u).astype(int).tolist(),radius])
    return link(tracks)
def bright_regions(r, core_lvl=100, grow_lvl=25, min_len=60, min_aspect=6, reach=25):
    """Very bright shapes found straight from the difference picture `r` (this frame minus
    the brighter of its two neighbours), with no line fitting. A saturated plane can be a
    double line with a glowing cone that the line search never locks onto (the Borrego night,
    December 2026). Returns (region mask at half size, list of shapes) or (None, []).
    A shape counts when its bright core is long and thin, or a big blob; the mask then grows
    out to the faint glow around it."""
    core = c.compare(r, core_lvl, c.CMP_GT)
    if not c.countNonZero(core): return None, []
    joined = c.dilate(core, np.ones((7, 7), np.uint8))
    n, lab, st, _ = c.connectedComponentsWithStats(joined, connectivity=8)
    keep = np.zeros(r.shape, np.uint8); info = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if max(w, h) < min_len: continue
        ys, xs = np.nonzero((lab[y:y+h, x:x+w] == i) & (core[y:y+h, x:x+w] > 0))
        if len(xs) < 20: continue
        pts = np.column_stack([xs + x, ys + y]).astype(np.float32)
        (cx, cy), (W, H), ang = c.minAreaRect(pts)
        if H > W: W, H = H, W
        blob = len(xs) >= 1500 and W >= min_len
        if not blob and (W < min_len or W < min_aspect * max(H, 1)): continue
        keep[y:y+h, x:x+w][(lab[y:y+h, x:x+w] == i) & (core[y:y+h, x:x+w] > 0)] = 255
        info.append((int(cx), int(cy), int(W), int(H)))
    if not info: return None, []
    seedm = keep
    near = c.dilate(seedm, np.ones((2*reach+1, 2*reach+1), np.uint8))
    grow = c.compare(r, grow_lvl, c.CMP_GT) & near
    n2, lab2 = c.connectedComponents(grow | seedm, connectivity=8)
    ids = np.unique(lab2[seedm > 0]); ids = ids[ids > 0]
    region = np.isin(lab2, ids).astype(np.uint8) * 255
    region = c.dilate(region, np.ones((5, 5), np.uint8))
    return region, info


def link(tracks):
    # Join collinear runs, including repeated flashes.
    result=[]
    while tracks:
        line=tracks.pop(0)
        p=np.array(line[:2]);u=np.array(line[2:4])-p;L=np.linalg.norm(u);u=u/L;v=np.array([-u[1],u[0]])
        for j,q in enumerate(tracks):
            pts=np.array([line[:2],line[2:4],q[:2],q[2:4]])
            s=(pts-p)@u
            if max(abs((pts-p)@v))>5 or min(s[2:])>L+160 or max(s[2:])< -160:continue
            tracks.pop(j);tracks.insert(0,[*pts[s.argmin()].tolist(),*pts[s.argmax()].tolist(),max(line[4],q[4])]);break
        else:result.append(line)
    return result
# ---- Frame-to-frame linking (on in the app; fast_stack(link_frames=False) is the older behaviour) ----
# A plane or satellite seen in the frame before or after carries on along nearly the same
# path in this one, so a much fainter line is believable there than anywhere else.
LINK_MIN_SEED = 80          # neighbour lines shorter than this do not fix a direction well
LINK_BIN = 16               # pixels along the path per step
LINK_MIN_HITS = 6           # lit steps needed (about 100 pixels)
LINK_SLOPES = (-.04, -.02, 0.0, .02, .04)
LINK_LEVEL = .45            # how bright a step must be, as a share of the noise level
LINK_FILL = .8              # share of a run's steps that must be lit


def follow(seed_lines, diff, noise):
    """Look in `diff` (this frame minus the brighter neighbour, full size) along the path of
    each neighbouring frame's line. Returns new [x, y, X, Y, radius] lines."""
    cap = max(12, 4 * noise)            # a star on the path cannot carry it on its own
    level = max(1.5, LINK_LEVEL * noise)
    soft = c.min(diff, int(min(255, cap)))
    found = []
    for x, y, X, Y, _r in seed_lines:
        p = np.array([x, y], float)
        u = np.array([X, Y], float) - p
        L = np.linalg.norm(u)
        if L < LINK_MIN_SEED:
            continue
        u /= L
        reach = min(2 * L, 600)
        mid = p + u * (L / 2)           # the tilts pivot on the middle of the seed
        steps = int((L + 2 * reach) // LINK_BIN)
        s = np.arange(steps * LINK_BIN, dtype='f') - (L / 2 + reach)
        w = np.arange(-22, 23, dtype='f')[:, None]
        best = None
        for slope in LINK_SLOPES:
            d = u + slope * np.array([-u[1], u[0]])
            d /= np.linalg.norm(d)
            v = np.array([-d[1], d[0]])
            mx = (mid[0] + s * d[0] + w * v[0]).astype('f')
            my = (mid[1] + s * d[1] + w * v[1]).astype('f')
            strip = c.remap(soft, mx, my, c.INTER_LINEAR, borderValue=0).astype('f')
            strip = c.blur(strip, (1, 3))
            bins = strip.reshape(45, steps, LINK_BIN).mean(2)
            sides = bins[:-14], bins[14:]                   # 7 px either side of each row
            contrast = bins[7:-7] - (sides[0] + sides[1]) / 2
            beside = np.maximum(*sides)
            lit = contrast > level
            for row in np.flatnonzero(lit.sum(1) >= LINK_MIN_HITS):
                hits = np.flatnonzero(lit[row])
                for run in np.split(hits, np.where(np.diff(hits) > 3)[0] + 1):
                    if len(run) < LINK_MIN_HITS:
                        continue
                    lo, hi = run[0], run[-1] + 1
                    if len(run) < LINK_FILL * (hi - lo):
                        continue
                    if np.mean(beside[row, lo:hi] > bins[row + 7, lo:hi] - level / 2) > .35:
                        continue        # just as bright beside it: a patch, not a line
                    score = float(contrast[row, run].sum())
                    if best is None or score > best[0]:
                        off = row - 15  # bins row 7 is the first contrast row, 22 is the path
                        a = mid + d * (s[lo * LINK_BIN] - 8) + v * off
                        b = mid + d * (s[hi * LINK_BIN - 1] + 8) + v * off
                        best = (score, [*np.round(a).astype(int).tolist(),
                                        *np.round(b).astype(int).tolist(), 5])
        if best:
            found.append(best[1])
    return found


# ---- Following a trail (on whenever frame linking is on) ----
# Planes turn and fisheye lenses bend paths, so a straight line catches only part of a
# curve. Walk on from each end of a caught line, letting the direction turn a little at
# each step, for as long as there is still a line to see.
WALK_TURN = 16.0            # most the direction may change in one step, degrees
WALK_STEP = 24              # pixels moved per step
WALK_LOOK = 48              # pixels looked ahead to choose the direction
WALK_SIDE = 7               # how far either side the line must stand out
WALK_LEVEL = .45            # how bright, as a share of the noise level
WALK_SEED = 60              # caught lines shorter than this do not fix a direction
WALK_MISS = 2               # blank steps it may bridge (dashed trails)
WALK_HITS = 3               # lit steps needed before anything is added
WALK_STEPS = 80             # longest walk
WALK_WIDE = 10              # radius from which a line counts as a wide bundle
WALK_WIDE_MISS = 13         # blank steps a wide bundle may bridge (behind a tree or an umbrella)


def walk(tracks, diff, noise):
    """Continue each [x, y, X, Y, radius] line past both ends through `diff` (this frame
    minus the brighter neighbour, full size). Returns the new short segments."""
    cap = max(12, 4 * noise)
    level = max(1.5, WALK_LEVEL * noise)
    soft = c.blur(c.min(diff, int(min(255, cap))), (3, 3))
    angles = np.deg2rad(np.arange(-WALK_TURN, WALK_TURN + .1, 2.0))
    ahead = np.arange(4, WALK_LOOK + 4, dtype='f')
    across = np.array([-WALK_SIDE, 0, WALK_SIDE], 'f')
    count = len(angles)
    third = WALK_LOOK // 3
    out = []
    for x, y, X, Y, r in tracks:
        a = np.array([x, y], float)
        b = np.array([X, Y], float)
        if np.linalg.norm(b - a) < WALK_SEED:
            continue
        wide = r >= WALK_WIDE
        side = r + 8 if wide else WALK_SIDE       # empty sky has to be outside the whole bundle
        across = np.array([-side, 0, side], 'f')
        for p, q in ((a, b), (b, a)):
            pos = q.copy()
            u = (q - p) / np.linalg.norm(q - p)
            head = np.arctan2(u[1], u[0])
            path = [pos.copy()]
            good = miss = last = 0
            for _ in range(WALK_STEPS):
                th = head + angles
                d = np.c_[np.cos(th), np.sin(th)].astype('f')
                v = np.c_[-d[:, 1], d[:, 0]]
                mx = (pos[0] + ahead[None, None, :] * d[:, 0, None, None]
                      + across[None, :, None] * v[:, 0, None, None]).astype('f')
                my = (pos[1] + ahead[None, None, :] * d[:, 1, None, None]
                      + across[None, :, None] * v[:, 1, None, None]).astype('f')
                strip = c.remap(soft, mx.reshape(count * 3, -1), my.reshape(count * 3, -1),
                                c.INTER_LINEAR, borderValue=0).reshape(count, 3, -1).astype('f')
                contrast = strip[:, 1] - np.maximum(strip[:, 0], strip[:, 2])
                thirds = contrast[:, :third * 3].reshape(count, 3, -1).mean(2)
                score = thirds.mean(1) - np.abs(angles) * .5        # prefer going straight on
                k = int(np.argmax(score))
                lit = score[k] > level and (thirds[k] > level * .6).sum() >= 2
                if lit:
                    head = th[k]
                    good += 1
                    miss = 0
                else:
                    miss += 1
                pos = pos + WALK_STEP * np.array([np.cos(head), np.sin(head)])
                if not (0 <= pos[0] < diff.shape[1] and 0 <= pos[1] < diff.shape[0]):
                    break
                path.append(pos.copy())
                if lit:
                    last = len(path) - 1
                if miss > (WALK_WIDE_MISS if wide else WALK_MISS):
                    break
            if good >= WALK_HITS:
                for m, n in zip(path[:last], path[1:last + 1]):
                    out.append([*np.round(m).astype(int).tolist(),
                                *np.round(n).astype(int).tolist(), int(r if wide else min(r, 6))])
    return out


def mask(shape,tracks,g):
    m=np.zeros(shape,np.uint8)
    for x,y,X,Y,r in tracks:c.line(m,(x,y),(X,Y),255,2*r)
    if g is not None:c.subtract(m,g,m)
    return m



# ---- Coloured blinks are proof of a plane ----
# No star blinks red or green in a straight row. So a row of such flashes, new in this frame, is
# taken on every frame, noisy or quiet, together with whatever lines run beside it (a plane's
# two wing lights draw a pair), with none of the other tests.
RED_MIN = 45          # how much purer in colour (red, or green) the new light must be, at least
RED_AREA = 12         # smallest flash, in pixels
RED_COUNT = 5         # flashes needed in one straight row
RED_GAP = 420         # longest jump between one flash and the next, in pixels
RED_REACH = 45        # how far to each side a plane's other lines are looked for
# A short row of red dots: stars do not blink red in rows, so it needs far less proof.
RED_DOT = 25          # how much redder than the neighbouring frames a dot must be
RED_DOT_GAP = 13      # longest jump between dots, pixels
RED_DOTS = 3          # dots needed in one straight row
RED_STAR = 60         # a neighbour frame this much brighter than the sky beside a dot: a star's fringe


def even(steps):
    """True when the jumps between flashes keep a beat. Each jump is judged against its
    neighbours, so the beat may drift slowly (a plane coming closer), and a missed flash counts
    as two beats. A beat that keeps doubling is not a beat."""
    if np.median(steps) < 12 or len(steps) < 2:
        return False
    local = np.array([np.median(steps[max(i - 2, 0):i + 3]) for i in range(len(steps))])
    if len(local) > 1 and np.any(np.abs(np.log2(local[1:] / local[:-1])) >= .3):
        return False                                  # the beat itself is jumping about
    beats = np.round(steps / local)
    good = (beats >= 1) & (beats <= 3)
    good[good] = np.abs(steps[good] / (beats[good] * local[good]) - 1) <= .25
    return bool(np.mean(good) >= .8 and np.mean(beats == 1) >= .6)


def flash_spots(channel, g):
    """Centres of the small solid spots of one pure colour in `channel`. The bar rises with the
    grain of the frame, so a noisy night does not fill up with make-believe flashes."""
    bar = max(RED_MIN, int(3 * np.percentile(channel[::7, ::7], 99.5)))
    spot = c.compare(channel, bar, c.CMP_GT)
    if g is not None:
        c.subtract(spot, g, spot)
    count, _, stats, centres = c.connectedComponentsWithStats(spot)
    # A flash is a small solid spot. The coloured fringe along a star trail is long and thin.
    ok = [i for i in range(1, count)
          if RED_AREA <= stats[i, c.CC_STAT_AREA] <= 900
          and stats[i, c.CC_STAT_AREA] >= .45 * stats[i, c.CC_STAT_WIDTH] * stats[i, c.CC_STAT_HEIGHT]
          and max(stats[i, c.CC_STAT_WIDTH], stats[i, c.CC_STAT_HEIGHT]) <= 34
          and max(stats[i, c.CC_STAT_WIDTH], stats[i, c.CC_STAT_HEIGHT])
          <= 3 * min(stats[i, c.CC_STAT_WIDTH], stats[i, c.CC_STAT_HEIGHT])]
    ok = sorted(ok, key=lambda i: -stats[i, c.CC_STAT_AREA])[:150]
    return centres[ok]


def red_dot_rows(a, d, new, g, red=None):
    """Short tight rows of red dots, as track entries. A plane's light can give only a few dots
    in one frame, too short for the row rule above. `new` is the light in neither neighbour."""
    if red is None:
        red = faint_red.red_light(None, None, None, None, new)
    spot = c.compare(red, max(RED_DOT, int(3 * np.percentile(red[::7, ::7], 99.5))), c.CMP_GT)
    if g is not None:
        c.subtract(spot, g, spot)
    count, _, st, centres = c.connectedComponentsWithStats(spot)
    ok = [i for i in range(1, count)
          if 4 <= st[i, c.CC_STAT_AREA] <= 150
          and max(st[i, c.CC_STAT_WIDTH], st[i, c.CC_STAT_HEIGHT]) <= 16]
    if not RED_DOTS <= len(ok) <= 3000:
        return []
    points = centres[ok]
    near = np.linalg.norm(points[:, None] - points[None], axis=2) <= RED_DOT_GAP
    seen = np.zeros(len(points), bool)
    rows = []
    for i in range(len(points)):
        if seen[i]:
            continue
        group = [i]
        seen[i] = True
        for j in group:                                   # grows while it is walked
            for k in np.flatnonzero(near[j] & ~seen):
                seen[k] = True
                group.append(k)
        if len(group) < RED_DOTS:
            continue
        rel = points[group] - points[group].mean(0)
        axes = np.linalg.svd(rel)[2]
        along = rel @ axes[0]
        if np.abs(rel @ axes[1]).max() > 2.5 or np.ptp(along) < 12:
            continue

        def on_a_star(x, y):
            x, y = int(x), int(y)
            beside = max(f[max(y - 6, 0):y + 7, max(x - 6, 0):x + 7].max() for f in (a, d))
            sky = np.median(a[max(y - 30, 0):y + 31, max(x - 30, 0):x + 31])
            return int(beside) - sky > RED_STAR
        if any(on_a_star(*points[j]) for j in group):
            continue
        e0, e1 = points[group][along.argmin()], points[group][along.argmax()]
        rows.append([int(e0[0]), int(e0[1]), int(e1[0]), int(e1[1]), 6])
    return rows


def red_planes(a, b, d, g, new=None, red_only=None):
    """`a`, `b`, `d` are the colour frames before, this one and after; `g` the painted ground.
    Returns track entries [x, y, X, Y, half_width] for every row of red or green flashes.
    (White flashes are left to the other rules: a single new white dot can be any star.)"""
    if new is None:
        new = c.subtract(b, c.max(a, d))
    if red_only is None:
        red_only = faint_red.red_light(None, None, None, None, new)
    blue, green, red = c.split(new)
    found = []
    for channel in (red_only, c.subtract(green, c.max(blue, red))):
        found += flash_rows(new, flash_spots(channel, g))
    with timed("turbo.red_dots"):
        short = red_dot_rows(a, d, new, g, red_only)
    if short:
        step_count("turbo.red_dots", "rows", len(short))
    return found + short


def flash_rows(new, points):
    """The straight, evenly beating rows among `points`, widened to take in the lines beside them."""
    light = c.cvtColor(new, c.COLOR_BGR2GRAY)
    found = []
    while len(points) >= RED_COUNT:
        best = None
        for i in range(len(points)):
            for j in range(i + 1, len(points)):
                along = points[j] - points[i]
                length = np.linalg.norm(along)
                if not 30 <= length <= RED_GAP:
                    continue
                u = along / length
                rel = points - points[i]
                on = np.flatnonzero(np.abs(rel @ np.array([-u[1], u[0]])) <= 6)
                if len(on) < RED_COUNT or (best is not None and len(on) <= len(best[0])):
                    continue
                order = on[np.argsort(rel[on] @ u)]
                steps = np.diff(rel[order] @ u)
                run = max(np.split(order, np.flatnonzero(steps > RED_GAP) + 1), key=len)
                if len(run) >= RED_COUNT and even(np.diff(rel[run] @ u)) and (best is None or len(run) > len(best[0])):
                    best = (run, u)
        if best is None:
            break
        run, u = best
        pts = points[run]
        mean = pts.mean(0)
        u = np.linalg.svd(pts - mean)[2][0]
        v = np.array([-u[1], u[0]])
        t = (pts - mean) @ u
        lo, hi = t.min(), t.max()
        points = np.delete(points, run, axis=0)
        if hi - lo < 120:
            continue
        # The lines running beside the flashes: steady light at the same offset most of the way.
        s = np.arange(lo, hi, 2, dtype='f')
        w = np.arange(-RED_REACH, RED_REACH + 1, dtype='f')[:, None]
        xs, ys = [np.float32(mean[k]) + s * np.float32(u[k]) + w * np.float32(v[k]) for k in (0, 1)]
        across = np.median(c.remap(light, xs, ys, c.INTER_LINEAR), axis=1)
        lit = np.flatnonzero(across >= 4) - RED_REACH
        half = int(min(RED_REACH, max(8, (np.abs(lit).max() if len(lit) else 0) + 6)))
        step = float(np.median(np.diff(np.sort(t))))
        ends = [mean + (lo - step) * u, mean + (hi + step) * u]
        found.append([*np.round(ends[0]).astype(int).tolist(), *np.round(ends[1]).astype(int).tolist(), half])
    return found


def strobes(r,a,b,d):
    # Unite tightly spaced flashes, then check the individual points at full size.
    binary=c.compare(r,2,c.CMP_GT)
    if c.countNonZero(binary)>r.size*.012:return []
    near=c.dilate(binary,np.ones((6,6),np.uint8))
    contours,_=c.findContours(near,c.RETR_EXTERNAL,c.CHAIN_APPROX_SIMPLE)
    result=[]
    for contour in contours:
        (cx,cy),(W,H),angle=c.minAreaRect(contour)
        if H>W:W,H,angle=H,W,angle+90
        if W<16 or W>115 or H>12 or W<2.5*H:continue
        x,y=int(cx),int(cy)
        if c.countNonZero(binary[max(0,y-45):y+45,max(0,x-45):x+45])>360:continue
        patch=np.s_[max(0,2*y-70):2*y+70,max(0,2*x-70):2*x+70]
        if c.countNonZero(c.compare(c.absdiff(a[patch],d[patch]),9,1))>500:continue
        u=np.array([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))])
        v=np.array([-u[1],u[0]])
        p=np.array([2*cx-.5,2*cy-.5])
        s=np.arange(-W,W,dtype='f');w=np.arange(-9,10,dtype='f')[:,None]
        X,Y=[(p[i]+s*u[i]+w*v[i]).astype('f') for i in (0,1)]
        def sample(im):return c.remap(im,X,Y,c.INTER_LINEAR)
        patch=c.subtract(sample(b),c.max(sample(a),sample(d)))
        center=patch[6:13].max(0)
        hit=np.flatnonzero(center>=6)
        if len(hit)<8 or np.ptp(hit)<19:continue
        if len(hit)<2*np.sum(patch[:5].max(0)>=6)+2*np.sum(patch[-5:].max(0)>=6):continue
        if np.max(np.diff(hit))>17:continue
        result.append([*(p-W*u).round().astype(int).tolist(),*(p+W*u).round().astype(int).tolist(),4])
    return result

def glow(a,line):
    x,y,X,Y,r=line
    u=(x+X)//2;v=(y+Y)//2
    patch=a[max(v-64,0):v+64:4,max(u-64,0):u+64:4]
    if not patch.size:return True
    # Broad orange illumination such as fire or a lamp. A line occupies little area.
    blue,green,red=c.mean(patch)[:3]
    if not (red>112 and red-blue>59):return False
    # A smooth coloured sky (aurora, light pollution) is orange too. Fire and lamps are uneven.
    low,high=np.percentile(patch.mean(2),(5,95))
    return bool(high-low>GLOW_UNEVEN)

def dense_ok(a,b,d,line,t):
    # Chance alignments of unrelated stars have gaps in the central ridge.
    x,y,X,Y,r=line
    length=np.hypot(X-x,Y-y)
    if t<12 or length<55:return True
    s=np.linspace(.09,.91,int(length*.82),dtype='f')
    z=np.arange(-6,7,dtype='f')[:,None]
    xx=(x+(X-x)*s-z*(Y-y)/length).astype('f')
    yy=(y+(Y-y)*s+z*(X-x)/length).astype('f')
    def sample(im):return c.remap(im,xx,yy,c.INTER_LINEAR)
    strip=c.subtract(sample(b),c.max(sample(a),sample(d))).astype('f')
    core=strip[5:8].mean(0)
    shoulders=(strip[:2]+strip[-2:]).mean(0)/2
    score=core-shoulders
    good=np.flatnonzero(score>.6*t)
    if len(good)>.62*len(score) and np.max(np.diff(good))<13:return True
    # Also accept a run of regularly spaced strobes.
    hot=np.flatnonzero(score>1.4*t)
    if len(hot)<12:return False
    peaks=[g.mean() for g in np.split(hot,np.where(np.diff(hot)>4)[0]+1) if len(g)>=2]
    if len(peaks)<5:return False
    gaps=np.diff(peaks)
    return np.std(gaps)<.30*np.mean(gaps) and np.ptp(peaks)>.65*len(score)


# ---- A plane's second line ----
# Two wing lights draw two lines side by side, sometimes spreading or curving apart. Once one
# is found, the light new in this frame is searched right beside it for the other.
SIDE_REACH = 50       # how far to each side of a found trail the partner is looked for
SIDE_PIECE = 160      # the trail is searched in pieces about this long: far longer than a star
SIDE_LIT = .8         # share of a piece that has to be lit


def companions(new, tracks, triple=None):
    """`new` is the grey light in this frame that neither neighbour has, ground blanked.
    `triple` is the grey frames before, this one and after: a line that is there again where a
    star would be is a star trail and is left alone (a long exposure draws long ones).
    Returns track entries [x, y, X, Y, half_width] for lines running beside `tracks`."""
    wide = c.dilate(new, np.ones((3, 3), np.uint8))
    bar = max(4, int(np.percentile(new[::13, ::13], 98)) + 1)
    offsets = np.arange(-SIDE_REACH, SIDE_REACH + 1, 2)
    tilts = np.arange(-12, 13, 3)
    start = np.repeat(offsets, len(tilts)).astype('f')[:, None]
    tilt = np.tile(tilts, len(offsets)).astype('f')[:, None]
    along = np.linspace(0, 1, SIDE_PIECE // 2, dtype='f')[None, :]
    found = []
    for x, y, X, Y, half in tracks:
        step = np.array([X - x, Y - y], 'f')
        length = float(np.linalg.norm(step))
        if length < 200:
            continue
        u = step / length
        v = np.array([-u[1], u[0]], 'f')
        pieces = max(1, int(round(length / SIDE_PIECE)))
        span = length / pieces
        hits = []
        for k in range(-1, pieces + 1):               # one piece past each end too
            origin = np.array([x, y], 'f') + u * (k * span)
            w = start + tilt * along
            xs, ys = [origin[j] + along * span * u[j] + w * v[j] for j in (0, 1)]
            band = c.remap(wide, np.float32(xs), np.float32(ys), c.INTER_NEAREST)
            band[np.abs(w) < half] = 0                # the trail itself must not be found again
            lit = (band >= bar).mean(1)
            if np.median(lit) > .3:                   # a busy patch: nothing to tell apart
                continue
            end = start[:, 0] + tilt[:, 0]
            clear = np.maximum(np.abs(start[:, 0]), np.abs(end)) > half
            lit = np.where(clear & (lit >= SIDE_LIT), lit, 0)
            if not lit.any():
                continue
            best = int(np.argmax(lit + np.median(band, 1) / 2000.))
            hits.append((k, float(start[best, 0]), float(end[best]), float(lit[best]), origin))
        kept = {}
        for k, from_, to, lit, origin in hits:
            # One piece alone must be nearly solid; otherwise the next piece has to carry it on.
            carried = any((j == k + 1 and abs(f - to) <= 10) or (j == k - 1 and abs(t - from_) <= 10)
                          for j, f, t, _, _ in hits)
            if carried or (lit >= .95 and 0 <= k < pieces):
                kept[k] = (from_, to)
        for k in list(kept):                              # one missed piece between two found
            if k + 2 in kept and k + 1 not in kept and abs(kept[k + 2][0] - kept[k][1]) <= 20:
                kept[k + 1] = (kept[k][1], kept[k + 2][0])
        lines = []
        for k, (from_, to) in sorted(kept.items()):
            origin = np.array([x, y], 'f') + u * (k * span)
            p = origin + v * from_
            q = origin + u * span + v * to
            lines.append([*np.round(p).astype(int).tolist(), *np.round(q).astype(int).tolist(), 8])
        if lines and triple is not None and like_stars(triple, lines):
            continue
        found += lines
    return found


def like_stars(triple, lines):
    """moves_like_stars() for track entries: judged once on all of them together."""
    frame = triple[1]
    points = np.vstack([np.linspace(q[:2], q[2:4], 80) for q in lines])
    xs, ys = np.round(points).astype(int).T
    inside = (xs >= 0) & (ys >= 0) & (xs < frame.shape[1]) & (ys < frame.shape[0])
    return bool(inside.sum() >= 20) and moves_like_stars(triple, xs[inside], ys[inside])


def protect(a,b,d,tracks):
    # Measure local star motion between the two neighbouring images.
    # Preserve original pixels supported by a bright moving star on BOTH sides.
    h,w=b.shape
    keep=[]
    for x,y,X,Y,r in tracks:
        length=np.hypot(X-x,Y-y)
        for f in (np.arange(max(1,int(np.ceil(length/180))))+.5)/max(1,int(np.ceil(length/180))):
            u=int(x+f*(X-x));v=int(y+f*(Y-y))
            if min(u,v,w-u,h-v)<45:continue
            u=min(w-130,max(u,130));v=min(h-130,max(v,130))
            prev=a[v-92:v+92,u-92:u+92]
            after=d[v-128:v+128,u-128:u+128]
            corr=c.matchTemplate(after,prev,c.TM_CCOEFF_NORMED)
            _,peak,_,(dx,dy)=c.minMaxLoc(corr)
            dx-=36;dy-=36
            if peak<.26 or dx*dx+dy*dy<9:continue
            dx=round(dx/2);dy=round(dy/2)
            before=a[v-112-dy:v+112-dy,u-112-dx:u+112-dx]
            later=d[v-112+dy:v+112+dy,u-112+dx:u+112+dx]
            if before.shape!=(224,224) or later.shape!=(224,224):continue
            level=c.min(before,later)
            bg=int(np.median(level[::5,::5]))
            if level.max()<bg+20:continue
            # A subpixel registration error is expected near the star boundary.
            bright=c.dilate(level,np.ones((3,3),np.uint8))
            current=b[v-112:v+112,u-112:u+112]
            safe=(level>bg+16)&(bright.astype('f')-bg>.72*(current.astype('f')-bg))
            yy,xx=np.where(safe)
            if len(xx):keep.append((yy+v-112,xx+u-112))
    return keep



SHORT_GROW = 1.4            # second short pass: grow each bright piece down to this x noise
GLOW_UNEVEN = 50            # orange sky only vetoes a line where brightness around it varies this much


def short_candidates(r,t,a,b,d,grow=None):
    # Look for short, bright streaks. Require motion confirmation before masking.

    bi=c.compare(r,(2 if t==2 else max(12,int(t*(3.5 if t>=12 else 2.6)))),c.CMP_GT)
    if grow:
        # A thin trail can break into crumbs at the normal level. Keep only what touches
        # a bright piece, but follow it down into its fainter parts.
        _,lab=c.connectedComponents(c.compare(r,max(2,int(t*grow)),c.CMP_GT))
        ids=np.unique(lab[bi>0])
        bi=np.isin(lab,ids[ids>0]).astype(np.uint8)*255
    if c.countNonZero(bi)>35000:return []
    contours,_=c.findContours(bi,c.RETR_EXTERNAL,c.CHAIN_APPROX_SIMPLE)
    candidates=[]
    for cc in contours:
        x,y,w,h=c.boundingRect(cc)
        if max(w,h)<7 or max(w,h)>53:continue
        (cx,cy),(W,H),angle=c.minAreaRect(cc)
        if H>W:W,H,angle=H,W,angle+90
        if t>=12 and (W<9 or W<3*H):continue
        if W<7 or H>6 or W<2.05*H:continue
        if t==2:
            u,v=int(cx),int(cy)
            area=np.s_[max(0,v-48):v+48,max(0,u-48):u+48]
            if c.countNonZero(bi[area])>470:continue
            patch=np.s_[max(0,2*v-75):2*v+75,max(0,2*u-75):2*u+75]
            if c.countNonZero(c.compare(c.absdiff(a[patch],d[patch]),9,1))>850:continue
            if np.percentile(a[patch][::5,::5],95)-float(np.percentile(a[patch][::5,::5],5))>21:continue
        theta=angle*np.pi/180
        u=np.array([np.cos(theta),np.sin(theta)])
        center=np.array([cx,cy])*2+.5
        s=np.arange(-W,W,1,dtype='f')
        z=np.arange(-9,10,dtype='f')[:,None]
        X,Y=[(center[i]+s*u[i]+z*[-u[1],u[0]][i]).astype('f') for i in (0,1)]
        def rd(im):return c.remap(im,X,Y,c.INTER_LINEAR)
        strip=c.subtract(rd(b),c.max(rd(a),rd(d))).astype('f')
        contrast=strip[8:11].mean(0)-(strip[:3]+strip[-3:]).mean(0)/2
        if np.median(contrast)<(2.7 if t==2 else max(15,2.4*t)) or (contrast>t*.8).mean()<.65:continue
        candidates.append([*(center-(W+3)*u).round().astype(int).tolist(),*(center+(W+3)*u).round().astype(int).tolist(),int(min(8,H+3))])
    return candidates

# On a noisy photo the star guards in short_candidates() do not run (they are for quiet ones), and a
# long-exposure star looks just like a short dash. There, a dash has to be clearly longer than a star.
SHORT_STARS = 1.5           # times the longest star
SHORT_ENDS = 6              # pixels short_candidates() adds to a piece's own length


def longer_than_stars(pieces, longest_star):
    """The short pieces too long to be a star. All of them if star length is unknown."""
    if longest_star is None:
        return pieces
    return [q for q in pieces
            if np.hypot(q[2] - q[0], q[3] - q[1]) - SHORT_ENDS >= SHORT_STARS * longest_star]


def moving(lines,near):
    if not lines or not near:return []
    other=np.array(near)[:,:4].reshape(-1,2,2)
    vec=other[:,1]-other[:,0]
    lens=np.maximum(1,np.linalg.norm(vec,axis=1))
    result=[]
    for l in lines:
        p=np.array(l[:4]).reshape(2,2)
        v=p[1]-p[0];L=np.linalg.norm(v);v=v/L
        delta=other.mean(1)-p.mean(0)
        along=np.abs(delta@v)
        across=np.abs(delta@[-v[1],v[0]])
        if np.any((np.abs(vec@v)>.91*lens)&(across<5+.11*along)&(along>.31*(L+lens))&(along<.85*(L+lens))&(lens<3*L)&(L<3*lens)):result.append(l)
    return result


def load(path):
    """Read one frame through the app's safe reader. Returns (bgr8, gray8, half, full):
    an 8-bit colour copy and its grey and half-size blurred versions for the detector,
    and `full`, the frame at its own depth, which is what gets stacked (a 16-bit TIFF
    stays 16-bit). For an 8-bit frame `full` IS the colour copy."""
    with timed("turbo.load"):
        return _load(path)


def _load(path):
    from modules.io_safe import robust_imread
    img = robust_imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"could not read {os.path.basename(str(path))}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = img[:, :, :3]
    if img.dtype == np.uint8:
        full = bgr = img
    elif img.dtype == np.uint16:
        full = img
        bgr = (img >> 8).astype(np.uint8)
    else:
        full = (np.clip(img.astype(np.float32), 0, 1) * 65535).astype(np.uint16)
        bgr = (full >> 8).astype(np.uint8)
    gray = c.cvtColor(bgr, c.COLOR_BGR2GRAY)
    half = c.GaussianBlur(c.resize(gray, None, fx=.5, fy=.5, interpolation=c.INTER_AREA), (3, 3), 0)
    return bgr, gray, half, full


def ground(path, shape):
    """The painted foreground mask as (full-size, half-size) arrays, or (None, None)
    if there is none. Resized if it was painted at a different size."""
    if not path or not os.path.exists(path):
        return None, None
    try:
        m = c.imdecode(np.fromfile(path, np.uint8), 0)
    except Exception:
        m = None
    if m is None:
        # Carrying on would take trails out of the ground the person painted to protect.
        raise ValueError("The saved foreground mask couldn't be read. Open the mask and save it again.")
    if m.shape != tuple(shape[:2]):
        m = c.resize(m, (shape[1], shape[0]), interpolation=c.INTER_NEAREST)
    g = c.compare(m, 0, c.CMP_GT)
    return g, c.resize(g, None, fx=.5, fy=.5, interpolation=c.INTER_NEAREST)


def stack_max(result, a):
    """Lighten-max `a` into `result` and return the result. When one is 8-bit and the other
    16-bit (a folder mixing JPGs with 16-bit TIFFs or RAW), the 8-bit one is brought up to
    16-bit first (x257 maps 255 to 65535) and the stack becomes 16-bit; 16-bit values are
    never changed."""
    if a.dtype != result.dtype:
        if result.dtype == np.uint8:
            result = result.astype(np.uint16) * 257
        else:
            a = a.astype(np.uint16) * 257
    c.max(result, a, result)
    return result


# ---- Bright shapes that join a trail before and after (on whenever frame linking is on) ----
# A plane turning sharply leaves an arc no straight-line search can accept. If something
# bright, long and thin in the sky meets a caught line in the frame before at one end and
# one in the frame after at the other, it is the same object, whatever its shape.
SHAPE_BRIGHT = 25           # levels above both neighbouring frames
SHAPE_LENGTH = 40           # shortest shape, pixels; lower on nights with small stars
SHAPE_STARS = 3             # times the star length: longer than this is not a star
SHAPE_WIDTH = 18            # area may be at most this times the length
SHAPE_REACH = 60            # how close an end must come to the neighbour frame's line


def star_motion(before, after, cx, cy, half=384):
    """How far the stars around (cx, cy) move from the frame before to the frame after."""
    y0 = max(0, min(cy - half, before.shape[0] - 2 * half))
    x0 = max(0, min(cx - half, before.shape[1] - 2 * half))

    def dots(im):
        w = im[y0:y0 + 2 * half, x0:x0 + 2 * half].astype(np.float32)
        return np.clip(w - c.blur(w, (31, 31)) - 8, 0, 40)
    a, z = dots(before), dots(after)
    (dx, dy), _ = c.phaseCorrelate(a, z, c.createHanningWindow(a.shape[::-1], c.CV_32F))
    return np.array([dx, dy])


def moves_like_stars(triple, xs, ys):
    """True if the shape is there again where a star would be, one frame before and after.
    A bright star is brighter than both neighbours too, and has a piece on either side."""
    before, frame, after = triple
    d = star_motion(before, after, int(xs.mean()), int(ys.mean())) / 2
    around = frame[max(0, ys.min() - 40):ys.max() + 40, max(0, xs.min() - 40):xs.max() + 40]
    bg = np.median(around)
    mine = frame[ys, xs].astype(float) - bg

    def there(im, sign):
        x = np.clip(np.round(xs + sign * d[0]).astype(int), 4, im.shape[1] - 5)
        y = np.clip(np.round(ys + sign * d[1]).astype(int), 4, im.shape[0] - 5)
        best = np.max([im[y + j, x + i] for i in (-3, 0, 3) for j in (-3, 0, 3)], axis=0)
        return best.astype(float) - bg > .4 * mine
    core = mine > .5 * np.percentile(mine, 90)
    return bool((there(before, -1) & there(after, 1))[core].mean() > .6)


# ---- How long the real stars are ----
# star_length() above takes every small bright thing in the sky, so gaps between branches and
# pieces of planes count as stars. Here a speck counts only if the sky around it is open and
# even, it is there again (moved like the sky) in the photos before and after, and it is not
# still in the same spot much later.
STAR_SAMPLE = 1500          # specks examined per photo; plenty for a percentile
STAR_ENOUGH = 200           # fewer real stars than this and the length is not trusted
STAR_RING = 14              # pixels of sky looked at around a speck


def _specks(gray, ground_mask):
    """Small bright things as rows of (x, y, length, width, bx, by, bw, bh), and the lit mask."""
    d = c.subtract(gray, c.blur(gray, (31, 31)))
    if ground_mask is not None:
        d[c.dilate(ground_mask, np.ones((41, 41), np.uint8)) > 0] = 0
    level = max(20, 3 * int(np.percentile(d[::11, ::11], 95)))
    lit = c.compare(d, level, c.CMP_GT)
    contours, _ = c.findContours(lit, c.RETR_EXTERNAL, c.CHAIN_APPROX_SIMPLE)
    rows = []
    for shape in contours:
        if len(shape) < 3:
            continue
        (x, y), size, _angle = c.minAreaRect(shape)
        wide, long = sorted(size)
        rows.append((x, y, long + 1, wide, *c.boundingRect(shape)))
    return np.array(rows, float).reshape(-1, 8), lit


def _grain(gray, ground_mask):
    """How much empty sky varies on its own: the typical 64 px patch."""
    h, w = gray.shape
    spread = [np.subtract(*np.percentile(gray[y:y + 64, x:x + 64], (95, 5)))
              for y in range(0, h - 64, 96) for x in range(0, w - 64, 96)
              if ground_mask is None or not ground_mask[y:y + 64, x:x + 64].any()]
    return float(np.median(spread)) if spread else 0.0


def _sky_moves(before, after, ground_mask):
    """Rows of (x, y, dx, dy): how far the sky moves per photo around (x, y)."""
    if ground_mask is not None:
        before, after = [c.subtract(im, ground_mask) for im in (before, after)]
    h, w = before.shape
    out = []
    if min(h, w) >= 768:
        window = c.createHanningWindow((768, 768), c.CV_32F)
        for y in np.unique(np.linspace(0, h - 768, 4).astype(int)):
            for x in np.unique(np.linspace(0, w - 768, 6).astype(int)):
                a, z = [np.clip(t - c.blur(t, (31, 31)) - 8, 0, 40) for t in
                        (im[y:y + 768, x:x + 768].astype(np.float32) for im in (before, after))]
                if np.count_nonzero(a) < 200 or np.count_nonzero(z) < 200:
                    continue
                (dx, dy), response = c.phaseCorrelate(a, z, window)
                if response > .05 and np.hypot(dx, dy) / 2 >= .4:
                    out.append((x + 384, y + 384, dx / 2, dy / 2))
    return np.array(out, float).reshape(-1, 4)


def real_star_length(frames, ground_mask):
    """The length 95 in 100 real stars stay under, in pixels, or None if it cannot be told."""
    n = len(frames)
    middles = sorted({max(1, min(n - 2, int(n * f))) for f in (.25, .5, .75)})
    sizes = []
    with ThreadPoolExecutor(max(2, min(4, os.cpu_count() or 2))) as pool:
        def gray(k):
            return load(frames[k])[1]
        for i in middles:
            before, photo, after = pool.map(gray, (i - 1, i, i + 1))
            shape = photo.shape if ground_mask is None else ground_mask.shape
            if not before.shape == photo.shape == after.shape == shape:
                continue
            moves = _sky_moves(before, after, ground_mask)
            if not len(moves):
                continue
            (B, _), (P, lit), (A, _) = pool.map(lambda im: _specks(im, ground_mask), (before, photo, after))
            if not len(B) or not len(P) or not len(A):
                continue
            # A photo late enough for the sky to have moved 20 pixels: what has not moved is not a star.
            step = float(np.median(np.hypot(moves[:, 2], moves[:, 3])))
            far = int(np.ceil(20 / max(step, .4)))
            k = i + far if i + far < n else i - far
            later = _specks(gray(k), ground_mask)[0] if 0 <= k < n and far > 1 else P[:0]
            limit = max(14, 1.3 * _grain(photo, ground_mask))
            near = c.dilate(lit, np.ones((7, 7), np.uint8))
            small = P[P[:, 3] <= 13]
            for x, y, long, _w, bx, by, bw, bh in small[::max(1, len(small) // STAR_SAMPLE)]:
                v = moves[np.argmin(np.hypot(moves[:, 0] - x, moves[:, 1] - y)), 2:]

                def there(others, at, reach):
                    close = (others[:, 0] - at[0]) ** 2 + (others[:, 1] - at[1]) ** 2 <= reach * reach
                    return bool((np.abs(others[close, 2] - long) <= 3 + .35 * long).any())
                if not (there(B, (x - v[0], y - v[1]), 4 + .25 * long)
                        and there(A, (x + v[0], y + v[1]), 4 + .25 * long)):
                    continue
                if len(later) and there(later, (x, y), 4):
                    continue
                box = np.s_[max(0, int(by) - STAR_RING):int(by + bh) + STAR_RING,
                            max(0, int(bx) - STAR_RING):int(bx + bw) + STAR_RING]
                sky = photo[box][near[box] == 0]
                if sky.size >= 50 and np.subtract(*np.percentile(sky, (95, 5))) <= limit:
                    sizes.append(long)
    return float(np.percentile(sizes, 95)) if len(sizes) >= STAR_ENOUGH else None


def find_shapes(triple, ground_mask, shortest=SHAPE_LENGTH):
    """The bright, long, thin shapes of a frame, as (xs, ys, one end, other end).
    `triple` is (before, this, after), full size. Needs no other frame's lines, so it
    runs on the worker threads."""
    diff = c.subtract(triple[1], c.max(triple[0], triple[2]))
    if ground_mask is not None:
        c.subtract(diff, ground_mask, diff)
    bright = c.threshold(diff, SHAPE_BRIGHT, 1, c.THRESH_BINARY)[1]
    bright = c.morphologyEx(bright, c.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, lab, st, _ = c.connectedComponentsWithStats(bright)
    size = np.hypot(st[:, 2], st[:, 3])
    good = (size >= shortest) & (st[:, 4] <= SHAPE_WIDTH * size)
    good[0] = False
    out = []
    for k in np.flatnonzero(good):
        x, y, w, h = st[k, :4]
        ys, xs = np.nonzero(lab[y:y + h, x:x + w] == k)
        xs, ys = xs + x, ys + y
        q = np.c_[xs, ys].astype(float)
        along = (q - q.mean(0)) @ np.linalg.eigh(np.cov((q - q.mean(0)).T))[1][:, -1]
        out.append((xs, ys, q[along.argmin()], q[along.argmax()]))
    return out


def joined_shapes(triple, shapes, lines, others, pool=None):
    """Mask of the `shapes` (from find_shapes) that meet something in the photo before OR
    after and do not move like stars, or None. A shape is light that was not there in either
    neighbour, so one side is enough: a plane arriving or leaving has nothing on the other.
    `lines` are the caught lines of both neighbouring photos, `others` their shapes."""
    if not shapes:
        return None
    ends = [v for l in lines for v in (l[:2], l[2:4])] + [e for q in others for e in (q[2], q[3])]
    if not ends:
        return None
    ends = np.array(ends, float)
    joined = [(xs, ys) for xs, ys, e0, e1 in shapes
              if min(np.linalg.norm(ends - e0, axis=1).min(),
                     np.linalg.norm(ends - e1, axis=1).min()) < SHAPE_REACH]
    if not joined:
        return None
    stars = list((pool.map if pool else map)(lambda q: moves_like_stars(triple, *q), joined))
    keep = [q for q, star in zip(joined, stars) if not star]
    if len(joined) > len(keep):
        step_count("turbo.shape_rule", "spared_as_star", len(joined) - len(keep))
    if not keep:
        return None
    step_count("turbo.shape_rule", "removed", len(keep))
    found = np.zeros(triple[1].shape, np.uint8)
    for xs, ys in keep:
        found[ys, xs] = 255
    return c.dilate(found, np.ones((9, 9), np.uint8))


def reverse_light(frame, before, after, at):
    """The light a trail ADDED to `frame` at the pixels `at` (rows, columns): how much
    brighter it is there than the frames either side. Adding this (not the pixels
    themselves) keeps one frame's brighter or darker sky from showing up as a band.
    Only the trail pixels are touched, so it costs next to nothing."""
    f = frame[at]
    return f - np.minimum(f, np.maximum(before[at], after[at]))


# ---- A bright streak longer than any star is a trail ----
# In one photo a star only gets so long: as far as the sky turns while the shutter is open. A
# very bright, thin streak twice as long than that cannot be a star, so it needs no
# partner and no line search. Only its bright centre is measured: the soft glow around it
# would make it look like a fat blob.
DASH_LEVELS = ((40, 8), (70, 14))   # (lowest level, times the noise level) for the bright centre
DASH_STARS = 2                      # times the longest star
DASH_MIN = 32                       # never shorter than this, pixels
DASH_WIDE = 6                       # widest bright centre, half-size pixels


def star_sizes(gray, ground_mask):
    """The length of every small bright thing in one photo's sky: nearly all of them are stars."""
    d = c.subtract(gray, c.blur(gray, (31, 31)))
    if ground_mask is not None:
        d[c.dilate(ground_mask, np.ones((41, 41), np.uint8)) > 0] = 0
    level = max(20, 3 * int(np.percentile(d[::11, ::11], 95)))
    contours, _ = c.findContours(c.compare(d, level, c.CMP_GT), c.RETR_EXTERNAL, c.CHAIN_APPROX_SIMPLE)
    sizes = []
    for shape in contours:
        if len(shape) >= 3:
            long, wide = sorted(c.minAreaRect(shape)[1], reverse=True)
            if wide <= 13:
                sizes.append(long + 1)
    return sizes


def star_length(frames, ground_mask):
    """The longest a star gets in one photo of this folder, in pixels, or None if it cannot be
    measured. Measured on the stars themselves in three photos across the night: the length 99
    in 100 of them stay under (the very longest things are planes and branches). How far the sky
    moves between photos is read too, and the longer answer wins, so grain cannot shorten it."""
    n = len(frames)
    sizes, moves = [], []
    middles = sorted({max(1, min(n - 2, int(n * f))) for f in (.25, .5, .75)})
    needed = sorted({k for i in middles for k in (i - 1, i, i + 1)})
    # Read a few at once: opening a raw file is the slow part. Only the grey copy is kept.
    with ThreadPoolExecutor(max(2, min(4, os.cpu_count() or 2))) as pool:
        grays = dict(zip(needed, pool.map(lambda k: load(frames[k])[1], needed)))
    for i in middles:
        before, photo, after = [grays[k] for k in (i - 1, i, i + 1)]
        # A photo of another size is left for the stacking to name in plain words.
        shape = photo.shape if ground_mask is None else ground_mask.shape
        if not before.shape == photo.shape == after.shape == shape:
            continue
        sizes += star_sizes(photo, ground_mask)
        if ground_mask is not None:
            before, after = [c.subtract(im, ground_mask) for im in (before, after)]
        h, w = before.shape
        if min(h, w) < 768:
            continue
        window = c.createHanningWindow((768, 768), c.CV_32F)
        for y in np.unique(np.linspace(0, h - 768, 4).astype(int)):
            for x in np.unique(np.linspace(0, w - 768, 6).astype(int)):
                a, z = [np.clip(t - c.blur(t, (31, 31)) - 8, 0, 40) for t in
                        (im[y:y + 768, x:x + 768].astype(np.float32) for im in (before, after))]
                if np.count_nonzero(a) < 200 or np.count_nonzero(z) < 200:
                    continue
                (dx, dy), response = c.phaseCorrelate(a, z, window)
                moved = np.hypot(dx, dy) / 2
                # No movement at all is ground or a lamp, not sky: it must not count.
                if response > .05 and moved >= .4:
                    moves.append(moved)
    if len(sizes) < 200:
        return None
    longest = float(np.percentile(sizes, 99))
    if len(moves) >= 8:
        longest = max(longest, float(np.percentile(moves, 95)))
    return longest


def bright_dashes(r, t, longest_star, triple=None):
    """Track entries for the bright, thin streaks in `r` (half size: this frame minus the
    brighter of its neighbours) that are much longer than `longest_star` pixels.
    Given `triple` (before, this, after: full size), a streak that is there again in both
    neighbours where a star would be is a close group of stars, not a plane: it is left."""
    shortest = max(DASH_MIN, DASH_STARS * (longest_star or 0)) / 2
    found, centres = [], []
    for floor, times in DASH_LEVELS:
        bright = c.compare(r, max(floor, times * t), c.CMP_GT)
        if c.countNonZero(bright) > 35000:
            continue
        contours, _ = c.findContours(bright, c.RETR_EXTERNAL, c.CHAIN_APPROX_SIMPLE)
        for shape in contours:
            if max(c.boundingRect(shape)[2:]) < shortest * .7:
                continue
            (cx, cy), (long, wide), angle = c.minAreaRect(shape)
            if wide > long:
                long, wide, angle = wide, long, angle + 90
            if long < shortest or wide > DASH_WIDE or long < 3 * wide:
                continue
            if c.contourArea(shape) < .5 * long * wide:     # ragged, or only an outline
                continue
            if any(np.hypot(cx - x, cy - y) < 10 for x, y in centres):
                continue
            centres.append((cx, cy))
            if triple is not None:
                x0, y0, bw, bh = c.boundingRect(shape)
                inside = np.zeros((bh, bw), np.uint8)
                c.drawContours(inside, [shape], -1, 1, -1, offset=(-x0, -y0))
                ys, xs = np.nonzero(inside)
                h, w = triple[1].shape
                xs, ys = np.minimum(2 * (xs + x0), w - 1), np.minimum(2 * (ys + y0), h - 1)
                if moves_like_stars(triple, xs, ys):
                    continue
            u = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
            centre = np.array([cx, cy]) * 2 + .5
            reach = (long + 4) * u
            found.append([*(centre - reach).round().astype(int).tolist(),
                          *(centre + reach).round().astype(int).tolist(), int(min(11, wide + 6))])
    return found


FAINT_GREY_BYTES = 1_000_000_000     # most memory the second look at faint red lines may hold


class ReadAhead:
    """Photos loaded several at once, the last `keep` of them held."""
    def __init__(self, frames, pool, keep):
        self.frames, self.pool, self.keep, self.held = frames, pool, keep, OrderedDict()

    def want(self, *numbers):
        for i in numbers:
            if 0 <= i < len(self.frames):
                if i not in self.held:
                    step_count("turbo.faint_red", "photos_read_again")
                    self.held[i] = self.pool.submit(load, self.frames[i])
                self.held.move_to_end(i)
        while len(self.held) > self.keep:
            self.held.popitem(last=False)

    def get(self, i):
        self.want(i)
        return self.held[i].result()


def faint_lines(frames, found, ground_mask, size, workers=4):
    """The faint red trails of the whole night (modules/faint_red.py): {photo: [(end, end)]}."""
    n = len(frames)
    chains = faint_red.chains(found)
    if not chains:
        return {}

    def neighbours(i):
        return (i - 1 if i else 1), i, (i + 1 if i < n - 1 else i - 1)

    def read_grey(i):
        step_count("turbo.faint_red", "photos_read_again")
        return load(frames[i])[1]

    def is_star(chain, greys):
        grey = greys.__getitem__
        # A majority of the pieces decides; counting stops as soon as it cannot change.
        stars, needed = 0, len(chain) // 2 + 1
        for k, (i, e0, e1) in enumerate(chain):
            if stars >= needed or stars + len(chain) - k < needed:
                break
            along = np.linspace(0, 1, int(np.linalg.norm(e1 - e0)) + 1)[:, None]
            xs, ys = np.round(e0 + along * (e1 - e0)).astype(int).T
            xs = np.clip(xs, 0, grey(i).shape[1] - 1)
            ys = np.clip(ys, 0, grey(i).shape[0] - 1)
            stars += moves_like_stars(tuple(grey(j) for j in neighbours(i)), xs, ys)
        return stars >= needed or faint_red.goes_with_the_stars(chain, grey, n, star_motion)

    star = [False] * len(chains)
    room = max(16, FAINT_GREY_BYTES // (size[0] * size[1]))
    with ThreadPoolExecutor(workers) as readers, ThreadPoolExecutor(workers) as checkers:
        with timed("turbo.faint_red_stars"):
            # Chains are checked in groups that share photos: each photo of a group is read
            # once, several at a time, and the group's chains are checked side by side.
            greys, batch, need = {}, [], set()

            def check():
                greys_now = {i: greys[i] for i in need if i in greys}
                greys.clear()
                greys.update(greys_now)
                missing = sorted(need - set(greys))
                greys.update(zip(missing, readers.map(read_grey, missing)))
                for number, result in zip(batch, checkers.map(lambda k: is_star(chains[k], greys), batch)):
                    star[number] = result

            for number in sorted(range(len(chains)), key=lambda k: chains[k][0][0]):
                mine = {j for i, _, _ in chains[number] for j in neighbours(i)}
                if batch and len(need | mine) > room:
                    check()
                    batch, need = [], set()
                batch.append(number)
                need |= mine
            check()
            greys.clear()

        photos = ReadAhead(frames, readers, 8)

        @lru_cache(maxsize=4)
        def red(i):
            a, x, z = neighbours(i)
            photos.want(a, x, z)
            return faint_red.red_light(photos.get(x)[0], photos.get(a)[0], photos.get(z)[0], ground_mask)

        out = {}
        for number, chain in enumerate(chains):
            if star[number]:
                step_count("turbo.faint_red", "spared_as_star")
                continue
            with timed("turbo.faint_red_predict"):
                more = faint_red.predict(chain, n, red)
            step_count("turbo.faint_red", "trails")
            if more:
                step_count("turbo.faint_red", "pieces_predicted", len(more))
            for i, lines in faint_red.with_gaps(chain, more).items():
                out.setdefault(i, []).extend(lines)
    return out


def fast_stack(frames, mask_path=None, progress=None, report=None, link_frames=False, reverse=None):
    """Stack `frames` (ordered paths) with the single-frame lines taken out. Returns
    the stack at the frames' own depth. `progress(done, total)` is called per frame.
    `report(index, removed_mask_or_None, noise_level, rejected)` is for the scoreboard
    (tools/turbo_scoreboard.py) and changes nothing in the picture.
    `link_frames` turns on frame-to-frame linking; the app (main below) turns it on.
    `reverse`, if a dict, gets reverse["picture"]: the Removed Trails picture, 8-bit, which is
    the middle frame with every removed trail drawn back on. The stack is the same either way."""
    n = len(frames)
    if n < 3:
        raise ValueError("need at least 3 frames")
    first = load(frames[0])
    g, gm = ground(mask_path, first[3].shape)
    with timed("turbo.star_length"):
        longest_star = star_length(frames, g)
    shape_length = SHAPE_LENGTH
    if link_frames:
        with timed("turbo.real_star"):
            real = real_star_length(frames, g)
        step_count("turbo.real_star", "unknown" if real is None else f"{real:.0f} px")
        if real is not None:
            shape_length = min(SHAPE_LENGTH, SHAPE_STARS * real)
    step_count("turbo.star_length", "unknown" if longest_star is None else f"{longest_star:.0f} px")
    workers = max(2, min(4, os.cpu_count() or 2))
    window = workers + 2
    cache = {}
    tasks = {}
    result = None

    size0 = first[3].shape[:2]
    middle = n // 2
    lights = base = own = None

    def job(prev, cur, nxt, names):
        a = prev.result()
        x = cur.result()
        z = nxt.result()
        for frame, name in zip((a, x, z), names):
            if frame[3].shape[:2] != size0:
                raise ValueError(f"{name} is a different size from the first photo, so the photos cannot be "
                                 "combined. Take it out of the folder and try again.")
        with timed("turbo.find"):
            return find(a, x, z)

    def find(a, x, z):
        t, o, dots, ls = seeds(a[2], x[2], z[2], gm)
        log = [] if report else None
        tracks = verify(a[1], x[1], z[1], t, o, ls, dots, log)
        short = short_candidates(o, t, a[1], x[1], z[1])
        grown = short_candidates(o, t, a[1], x[1], z[1], grow=SHORT_GROW)
        if log is not None:
            for q in grown:
                if q not in short:
                    note(log, 'added by growing broken pieces', q)
        short += grown
        if t >= 3:
            kept = longer_than_stars(short, longest_star)
            for q in short:
                if q not in kept:
                    note(log, 'short: no longer than a star (noisy photo)', q)
            step_count("turbo.short_dash", "skipped_star_sized", len(short) - len(kept))
            short = kept
        if t == 2:
            short += strobes(o, a[1], x[1], z[1])
            # Red strobes may barely register in a luminance image.
            def red(frame):
                plane = c.extractChannel(frame[0], 2)
                return plane, c.GaussianBlur(c.resize(plane, None, fx=.5, fy=.5, interpolation=c.INTER_AREA), (3, 3), 0)
            ra, rx, rz = map(red, (a, x, z))
            rt, ro, rd, rl = seeds(ra[1], rx[1], rz[1], gm)
            if rt <= 3:
                short += verify(ra[0], rx[0], rz[0], rt, ro, rl, rd, log)
        def passes(q):
            if glow(x[0], q):
                note(log, 'orange glow around it', q)
                return False
            if not dense_ok(a[1], x[1], z[1], q, t):
                note(log, 'broken centre (looks like stars lining up)', q)
                return False
            return True

        tracks = [q for q in tracks if passes(q)]
        short = [q for q in short if passes(q)]
        with timed("turbo.bright_dash"):
            dashes = [q for q in bright_dashes(o, t, longest_star, (a[1], x[1], z[1])) if passes(q)]
        step_count("turbo.bright_dash", "found", len(dashes))
        for q in dashes:
            note(log, 'added: bright streak longer than any star', q)
        # Without a star length to judge by, a dash has to have a partner like any short piece.
        if longest_star is None:
            short += dashes
        else:
            tracks += dashes
        reg, _shapes = bright_regions(o)
        if reg is not None and gm is not None:
            reg = c.subtract(reg, gm)       # never inside the painted foreground
        shapes, faint = [], []
        new = c.subtract(x[0], c.max(a[0], z[0]))          # the light in neither neighbour
        red_only = faint_red.red_light(None, None, None, None, new)
        if link_frames:
            with timed("turbo.faint_red_find"):
                faint = faint_red.pieces(red_only, g)
            with timed("turbo.shape_find"):
                shapes = find_shapes((a[1], x[1], z[1]), g, shape_length)
        planes = red_planes(a[0], x[0], z[0], g, new, red_only)
        for q in planes:
            note(log, 'added: coloured flashes in a row', q)
        return x[3], planes, tracks, protect(a[1], x[1], z[1], tracks + short + planes), short, reg, (t, log), ((a[1], x[1], z[1]) if link_frames else None), shapes, ((a[0], x[0], z[0]) if reverse is not None else None), faint

    with ThreadPoolExecutor(workers) as pool, ThreadPoolExecutor(workers) as side:
        def get(i):
            i = max(0, min(i, n - 1))
            if i not in cache:
                cache[i] = pool.submit(load, frames[i])
            return cache[i]

        def submit(i):
            ia, ic = (i - 1 if i else 1), (i + 1 if i < n - 1 else i - 1)
            names = tuple(os.path.basename(str(frames[k])) for k in (ia, i, ic))
            tasks[i] = pool.submit(job, get(ia), get(i), get(ic), names)
            cache.pop(i - 2, None)

        for i in range(min(window, n)):
            submit(i)
        last = []
        before_shapes = []                  # the shapes of the photo before
        faint_found, gone = [], {}          # faint red pieces, and what each photo had removed
        for i in range(n):
            a, planes, tracks, keep, short, reg, (noise, log), triple, shapes, colour, faint = tasks.pop(i).result()
            faint_found.append(faint)
            near = last
            before_lines, after_lines = last, []
            seeds_next = []
            if i + 1 in tasks:
                nxt = tasks[i + 1].result()
                near = near + nxt[2] + nxt[4]
                seeds_next = nxt[2]
                after_lines = nxt[2] + nxt[4]
            followed = []
            if link_frames:
                # Only lines the normal search found lead the way. Letting a followed line
                # lead on to the next frame was tried: many more lines, no more trails.
                with timed("turbo.follow"):
                    diff = c.subtract(triple[1], c.max(triple[0], triple[2]))
                    if g is not None:
                        c.subtract(diff, g, diff)
                    followed = follow(last + seeds_next, diff, noise)
                if followed:
                    keep = keep + protect(*triple, followed)
                    for q in followed:
                        note(log, 'added by frame linking', q)
            last = tracks + short
            partnered = moving(short, near)
            if report:
                for q in short:
                    if q not in partnered:
                        note(log, 'short: no matching piece in the next or previous frame', q)
            tracks = link(tracks + partnered) + followed
            if link_frames:
                diff = c.subtract(triple[1], c.max(triple[0], triple[2]))
                if g is not None:
                    c.subtract(diff, g, diff)
                with timed("turbo.follow"):
                    walked = walk(tracks, diff, noise)
                if walked:
                    keep = keep + protect(*triple, walked)
                    tracks = tracks + walked
                    for q in walked:
                        note(log, 'added by following the trail', q)
                with timed("turbo.side_line"):
                    beside = companions(diff, tracks + planes, triple)
                if beside:
                    step_count("turbo.side_line", "added", len(beside))
                    keep = keep + protect(*triple, beside)
                    tracks = tracks + beside
                    for q in beside:
                        note(log, 'added: second line beside a trail', q)
                with timed("turbo.shape_rule"):
                    after_shapes = nxt[8] if i + 1 < n else []
                    found = joined_shapes(triple, shapes, before_lines + after_lines,
                                          before_shapes + after_shapes, side)
                    before_shapes = shapes
                if found is not None:
                    reg = found if reg is None else c.max(found, c.resize(
                        reg, (found.shape[1], found.shape[0]), interpolation=c.INTER_NEAREST))
            tracks = tracks + planes
            pts = None
            with timed("turbo.remove_and_stack"):
                removed = None
                if reverse is not None and i == middle:
                    base = colour[1].copy()
                if i + window < n:
                    submit(i + window)
                if tracks or reg is not None:
                    if a.dtype == np.uint8:
                        a = a.copy()      # an 8-bit frame is shared with the neighbours' detection
                    m = mask(a.shape[:2], tracks, g)
                    if reg is not None:
                        m = c.max(m, c.resize(reg, (m.shape[1], m.shape[0]), interpolation=c.INTER_NEAREST))
                    for yy, xx in keep:
                        m[yy, xx] = 0
                    if g is not None:
                        c.subtract(m, g, m)   # the last word: nothing inside the painted mask is touched
                    removed = m
                    pts = c.findNonZero(m)
                    if pts is not None:
                        at = (pts[:, 0, 1], pts[:, 0, 0])
                        if reverse is not None:
                            with timed("turbo.reverse"):
                                light = reverse_light(colour[1], colour[0], colour[2], at)
                                if lights is None:
                                    lights = np.zeros_like(colour[1])
                                lights[at] = np.maximum(lights[at], light)
                                if i == middle:
                                    own = (at, light)    # already in the middle frame: not to be added twice
                            step_count("turbo.reverse", "frames_with_trails", 1)
                        a[at] = 0
                        if link_frames:
                            gone[i] = np.ravel_multi_index(at, m.shape).astype(np.int64)
                if result is None:
                    result = a.copy()
                else:
                    result = stack_max(result, a)
            step_count("turbo.noise", f"level {noise}")
            if removed is not None and pts is not None:
                step_count("turbo.remove_and_stack", "frames_with_something_removed")
            if report:
                report(i, removed, noise, log)
            if progress:
                progress(i + 1, n)
    if link_frames:
        with timed("turbo.faint_red"):
            lines = faint_lines(frames, faint_found, g, size0, workers)
            if lines:
                # A lighten stack cannot be undone, so the pixels under these lines are
                # stacked again from every photo.
                masks = {}
                for i, segments in lines.items():
                    m = np.zeros(size0, np.uint8)
                    for p0, p1 in segments:
                        c.line(m, tuple(int(v) for v in np.round(p0)), tuple(int(v) for v in np.round(p1)), 255, 7)
                    if g is not None:
                        c.subtract(m, g, m)
                    masks[i] = np.flatnonzero(m)
                where = np.unique(np.concatenate(list(masks.values())))
                at = np.unravel_index(where, size0)
                again = np.zeros_like(result[at])
                with ThreadPoolExecutor(workers) as readers:
                    photos = ReadAhead(frames, readers, workers + 3)
                    for i in range(n):
                        with timed("turbo.faint_red_reread"):
                            photos.want(*range(i, i + workers + 1))
                            photo = photos.get(i)
                        values = photo[3][at]
                        if values.dtype != again.dtype:     # 8-bit photo in a 16-bit stack
                            values = values.astype(np.uint16) * 257
                        mine = masks.get(i)
                        if mine is not None and reverse is not None:
                            yx = np.unravel_index(mine, size0)
                            before = photos.get(i - 1 if i else 1)[0]
                            after = photos.get(i + 1 if i < n - 1 else i - 1)[0]
                            light = reverse_light(photo[0], before, after, yx)
                            if lights is None:
                                lights = np.zeros_like(photo[0])
                            lights[yx] = np.maximum(lights[yx], light)
                            if i == middle:     # already in the middle photo: not to be added twice
                                base[yx] -= np.minimum(base[yx], light)
                        for removed_here in (gone.get(i), mine):
                            if removed_here is not None:
                                values[np.isin(where, removed_here)] = 0
                        np.maximum(again, values, out=again)
                result[at] = again
    if reverse is not None:
        if own is not None:
            at, light = own
            base[at] -= np.minimum(base[at], light)
        reverse["picture"] = base if lights is None else c.add(base, lights)
    return result


def to_jpeg_ready(stack):
    """The stack as 8-bit for a JPG (a 16-bit stack is scaled down, not clipped)."""
    if stack.dtype == np.uint8:
        return stack
    return c.convertScaleAbs(stack, alpha=1 / 256.0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--folder", default="")
    ap.add_argument("--output", required=True)
    ap.add_argument("--save-as", default="",
                    help="exact file to write the picture to (the app asks the person). "
                         "Without it the picture goes in <output>/STC Extras/")
    ap.add_argument("--reverse-as", default="",
                    help="also make the Removed Trails picture (one frame plus every trail) at this file")
    args = ap.parse_args(argv)
    c.setNumThreads(1)
    info = {}

    def tell():
        # One line the app reads into the TURBO log. It must never cost a run anything.
        try:
            print("FASTPREVIEW_STATS " + json.dumps({**info, **snapshot()}), flush=True)
        except Exception:
            pass
    try:
        from modules.frame_list import read_manifest
        from modules.io_safe import robust_imwrite
        from modules.workspace import output_workspace, find_workspace
        frames = read_manifest(args.manifest)
        ws = output_workspace(args.output, create=not args.save_as)
        mask_path = os.path.join(ws, "foreground_mask.png")
        if not os.path.exists(mask_path) and args.folder:
            old = find_workspace(args.folder)
            if old:
                mask_path = os.path.join(old, "foreground_mask.png")
        info.update(frames=len(frames), mask=os.path.exists(mask_path))
        tell()                      # a run that is stopped still leaves what it was working on
        start = time.perf_counter()

        def progress(done, total):
            print(f"FASTPREVIEW {done}/{total}", flush=True)

        reverse = {} if args.reverse_as else None
        stack = fast_stack(frames, mask_path, progress, link_frames=True, reverse=reverse)
        timing = snapshot()
        for name in ("turbo.shape_find", "turbo.shape_rule", "turbo.reverse"):
            if name not in timing["steps"] and name == "turbo.reverse":
                continue
            calls, seconds = timing["steps"].get(name, [0, 0.0])
            print(f"{name}: {calls} frames, {seconds:.1f}s, {timing['counts'].get(name, {})}", flush=True)
        if args.save_as:
            out = args.save_as
            os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
            part = os.path.splitext(out)[0] + ".part.jpg"
        else:
            out = os.path.join(ws, OUT_NAME)
            part = os.path.join(ws, "STC_fast_preview.part.jpg")
        info.update(width=int(stack.shape[1]), height=int(stack.shape[0]),
                    bits=8 * stack.dtype.itemsize)
        with timed("turbo.save"):
            written = robust_imwrite(part, to_jpeg_ready(stack), [c.IMWRITE_JPEG_QUALITY, 95])
        if not written:
            raise IOError("could not write the picture")
        os.replace(part, out)       # the real name only ever holds a complete picture
        if reverse is not None:
            # The extra picture must never cost anyone their TURBO picture. It is written under
            # another name first, so the app never publishes half a file.
            extra = os.path.splitext(args.reverse_as)[0] + ".part.jpg"
            try:
                if not robust_imwrite(extra, reverse["picture"], [c.IMWRITE_JPEG_QUALITY, 95]):
                    raise IOError("could not write the file")
                os.replace(extra, args.reverse_as)
            except Exception as e:
                print(f"turbo.reverse: the Removed Trails picture was not saved: {e}", flush=True)
                print("STC_WARN: The Removed Trails picture couldn't be saved. Your TURBO "
                      "picture was saved.", flush=True)
        tell()
        print(f"FASTPREVIEW_TIME {time.perf_counter() - start:.1f}", flush=True)
        print(f"FASTPREVIEW_DONE {out}", flush=True)
        return 0
    except Exception as e:
        info["traceback"] = traceback.format_exc()
        tell()
        print(f"FASTPREVIEW_ERROR {e}", flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
