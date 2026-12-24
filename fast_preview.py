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
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import cv2 as c
import numpy as np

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
    if gm is not None:c.subtract(r,gm,r)
    # estimate noise from sampled sky
    s=r[::13,::13]
    if gm is not None:s=s[gm[::13,::13]==0]
    if s.size==0:raise ValueError('The foreground mask covers the whole picture, so there is no sky to clean. Open the mask and paint only the ground.')
    t=max(2,int(np.percentile(s,95)*1.35+.5))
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

def verify(a,b,d,t,o,ls,dots):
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
        # Wide luminous trails may have two rails separated by a darker centre.
        if 2<t<11 and L>140 and np.median(r[10:19])>32:
            s=np.arange(-18,int(L)+18,dtype='f')
            w=np.arange(-27,28,dtype='f')[:,None]
            X,Y=[(p[i]+s*u[i]+w*v[i]).astype('f') for i in (0,1)]
            def samp(img):return c.remap(img,X,Y,c.INTER_LINEAR)
            wide=c.subtract(samp(b),c.max(samp(a),samp(d)))
            avg=np.median(wide[:,20:-20],axis=1)
            visible=np.flatnonzero(avg>max(10,2*t))
            if len(visible)>=7 and np.ptp(visible)<32 and max(avg[:4].mean(),avg[-4:].mean())<t:
                shift=(visible[0]+visible[-1])/2-27
                mid=p+shift*v
                tracks.append([*np.round(mid-14*u).astype(int).tolist(),*np.round(mid+(L+14)*u).astype(int).tolist(),int(np.ptp(visible)/2)+5])
                continue
        # Persistent edges and surfaces can move in the breeze or catch light.
        if t>=11 and np.ptp(np.median(base,axis=1))>t:continue
        if t==2 and c.countNonZero(c.compare(o[max(0,y-60):y+60,max(0,x-60):x+60],2,1))<6000:
            if np.median(np.ptp(base,axis=0))>15:continue
            # Large amounts of motion adjacent to a candidate indicate moving scenery
            patch=np.s_[max(0,2*y-80):2*y+80,max(0,2*x-80):2*x+80]
            if c.countNonZero(c.compare(c.absdiff(a[patch],d[patch]),10,1))>1550:continue
        if t==2 and np.ptp(np.median(base,axis=1))>7:continue
        if dotted:
            peak=r[11:18].max(0)
            if np.sum(peak>=5)<6 or np.sum(peak>=5)<2*np.sum(r[:7].max(0)>=5)+2*np.sum(r[-7:].max(0)>=5):continue
            hot=np.flatnonzero(peak>=4)
            if len(hot)<5:continue
            groups=np.split(hot,np.where(np.diff(hot)>5)[0]+1)
            loc=np.array([np.mean(g) for g in groups])
            if len(loc)<4 or np.ptp(loc)<62 or np.max(np.diff(loc))>70:continue
            if (r[:7]>4).mean()+(r[-7:]>4).mean()>.055:continue
            tracks.append([*np.round(p-10*u).astype(int).tolist(),*np.round(p+(L+10)*u).astype(int).tolist(),5])
            continue
        # Fit ridge in 12-pixel sections, limiting influence of isolated stars
        n=int(L)//12
        z=np.minimum(r[9:20,:n*12],6*t).reshape(11,n,12).mean(2)
        z=np.maximum(z-.45*t,0)
        weights=z.sum(0)
        sel=weights>t
        if sel.sum()<max(4,.55*n):continue
        shift=np.arange(-5,6)@z/np.maximum(.01,weights)
        slope,offset=np.polyfit((np.arange(n)*12+5.5)[sel],shift[sel],1)
        if abs(slope)>.09:continue
        p=p+offset*v;u=u+slope*v;u/=np.linalg.norm(u);v=np.array([-u[1],u[0]])
        n=int(L)//10
        r,_=strip(-120,n*10+120)
        rr=np.minimum(r,t*5)
        bg=(rr[:5].mean(0)+rr[-5:].mean(0))/2
        score=np.maximum(rr[13:16].mean(0),rr[11:18].mean(0))-bg
        scores=score.reshape(-1,10).mean(1)
        good=np.flatnonzero(scores>.66*t)
        main=good[(good>=12)&(good<12+n)]
        if len(main)<max(5,.62*n) or np.median(scores[12:12+n])<.88*t:continue
        grp=max(np.split(good,np.where(np.diff(good)>4)[0]+1),key=lambda g:np.isin(g,main).sum())
        if len(grp)<5:continue
        lo,hi=int(grp[0]),int(grp[-1])+1
        profile=rr[:,lo*10:hi*10].mean(1)-bg[lo*10:hi*10].mean()
        if profile[12:17].max()<t or profile[12:17].max()<1.35*max(profile[5:8].mean(),profile[-8:-5].mean()):continue
        radius=3
        for j in range(3,10):
            if max(profile[14-j],profile[14+j])>.45*t:radius=j+1
        if radius>=7 and (t>=11 or (t==2 and profile.max()<7)):continue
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
def mask(shape,tracks,g):
    m=np.zeros(shape,np.uint8)
    for x,y,X,Y,r in tracks:c.line(m,(x,y),(X,Y),255,2*r)
    if g is not None:c.subtract(m,g,m)
    return m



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
    return red>112 and red-blue>59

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



def short_candidates(r,t,a,b,d):
    # Look for short, bright streaks. Require motion confirmation before masking.

    bi=c.compare(r,(2 if t==2 else max(12,int(t*(3.5 if t>=12 else 2.6)))),c.CMP_GT)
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
        return None, None
    if m is None:
        return None, None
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


def fast_stack(frames, mask_path=None, progress=None):
    """Stack `frames` (ordered paths) with the single-frame lines taken out. Returns
    the stack at the frames' own depth. `progress(done, total)` is called per frame."""
    n = len(frames)
    if n < 3:
        raise ValueError("need at least 3 frames")
    first = load(frames[0])
    g, gm = ground(mask_path, first[3].shape)
    workers = max(2, min(4, os.cpu_count() or 2))
    window = workers + 2
    cache = {}
    tasks = {}
    result = None

    size0 = first[3].shape[:2]

    def job(prev, cur, nxt, names):
        a = prev.result()
        x = cur.result()
        z = nxt.result()
        for frame, name in zip((a, x, z), names):
            if frame[3].shape[:2] != size0:
                raise ValueError(f"{name} is a different size from the first photo, so the photos cannot be "
                                 "combined. Take it out of the folder and try again.")
        t, o, dots, ls = seeds(a[2], x[2], z[2], gm)
        tracks = verify(a[1], x[1], z[1], t, o, ls, dots)
        short = short_candidates(o, t, a[1], x[1], z[1])
        if t == 2:
            short += strobes(o, a[1], x[1], z[1])
            # Red strobes may barely register in a luminance image.
            def red(frame):
                plane = c.extractChannel(frame[0], 2)
                return plane, c.GaussianBlur(c.resize(plane, None, fx=.5, fy=.5, interpolation=c.INTER_AREA), (3, 3), 0)
            ra, rx, rz = map(red, (a, x, z))
            rt, ro, rd, rl = seeds(ra[1], rx[1], rz[1], gm)
            if rt <= 3:
                short += verify(ra[0], rx[0], rz[0], rt, ro, rl, rd)
        tracks = [q for q in tracks if not glow(x[0], q) and dense_ok(a[1], x[1], z[1], q, t)]
        short = [q for q in short if not glow(x[0], q) and dense_ok(a[1], x[1], z[1], q, t)]
        reg, _shapes = bright_regions(o)
        if reg is not None and gm is not None:
            reg = c.subtract(reg, gm)       # never inside the painted foreground
        return x[3], tracks, protect(a[1], x[1], z[1], tracks + short), short, reg

    with ThreadPoolExecutor(workers) as pool:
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
        for i in range(n):
            a, tracks, keep, short, reg = tasks.pop(i).result()
            near = last
            if i + 1 in tasks:
                nxt = tasks[i + 1].result()
                near = near + nxt[1] + nxt[3]
            last = tracks + short
            tracks = link(tracks + moving(short, near))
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
                pts = c.findNonZero(m)
                if pts is not None:
                    a[pts[:, 0, 1], pts[:, 0, 0]] = 0
            if result is None:
                result = a.copy()
            else:
                result = stack_max(result, a)
            if progress:
                progress(i + 1, n)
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
    args = ap.parse_args(argv)
    c.setNumThreads(1)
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
        start = time.perf_counter()

        def progress(done, total):
            print(f"FASTPREVIEW {done}/{total}", flush=True)

        stack = fast_stack(frames, mask_path, progress)
        if args.save_as:
            out = args.save_as
            os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
            part = os.path.splitext(out)[0] + ".part.jpg"
        else:
            out = os.path.join(ws, OUT_NAME)
            part = os.path.join(ws, "STC_fast_preview.part.jpg")
        if not robust_imwrite(part, to_jpeg_ready(stack), [c.IMWRITE_JPEG_QUALITY, 95]):
            raise IOError("could not write the picture")
        os.replace(part, out)       # the real name only ever holds a complete picture
        print(f"FASTPREVIEW_TIME {time.perf_counter() - start:.1f}", flush=True)
        print(f"FASTPREVIEW_DONE {out}", flush=True)
        return 0
    except Exception as e:
        print(f"FASTPREVIEW_ERROR {e}", flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
