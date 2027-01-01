"""Even out short bumps along lines: spots lighter or darker than the line is on both sides of them. Highlights ramp up
over a longer way, lines and their ends go on at one side, and lines that cross have a direction of their own; those stay."""
import cv2,numpy as np,picture_core as core
from along import SURE,WIDE,heading
B=core.blur
REACH,STEP,TOL,ROUNDS=12,1.5,.5,4
TURN=.82     # cosine of the angle from which a thin line counts as crossing the others
REPEAT=1.2   # a bump must stand out this much from the other unevenness along the line, or it is a pattern
THIN,LONG=4.0,14
BUSY,CROSS,CRISP,SOFT=.45,6,.3,.4
def middle(rows):
    """The median of an even number of rows. Comparing whole rows at once is much faster than np.median."""
    r=list(rows);n=len(r)
    for turn in range(n):       # odd-even sorting: neighbours swap until all are in order
        for i in range(turn%2,n-1,2):r[i],r[i+1]=np.minimum(r[i],r[i+1]),np.maximum(r[i],r[i+1])
    return (r[n//2-1]+r[n//2])/2
def without_bumps(a,mask):
    """`a` with short bumps along its lines evened out where `mask` (0-1) allows it."""
    reach,step,tol=REACH,STEP,TOL
    a=a.astype(np.float32);n=int(reach/step);mask=mask.astype(np.float32)
    g=core.luma(a);k5=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
    fine=np.maximum(cv2.morphologyEx(g,cv2.MORPH_CLOSE,k5)-g,g-cv2.morphologyEx(g,cv2.MORPH_OPEN,k5))
    T1,s1,_=core.direction(g,.8,1.5)
    x,y=(cv2.Sobel(B(g,1.3),cv2.CV_32F,*o)/8 for o in((1,0),(0,1)))
    mask=mask*np.clip((B((np.sqrt(x*x+y*y)>1.2).astype(np.float32),7)-BUSY)/.2,0,1)     # dots on plain ground are no noise
    for _ in range(ROUNDS):
        T,sure=heading(core.luma(a),1.3,WIDE)
        cross=np.clip((TURN-np.abs((T*T1).sum(2)))/.1,0,1)*np.clip((s1-.5)/.2,0,1)*np.clip((fine-4)/4,0,1)
        c,L,st,_=cv2.connectedComponentsWithStats((cross>.3).astype(np.uint8),connectivity=8)     # a round spot has a direction too, by chance
        ok=np.hypot(st[:,2],st[:,3])>=CROSS; ok[0]=False; cross=cross*ok[L]
        cross=B(cv2.dilate(cross.astype(np.float32),np.ones((3,3))),.5)
        ys,xs=np.nonzero((mask>.02)&(sure>SURE)); D=np.zeros_like(a)
        def some(i):       # pixels don't depend on each other, so a few batches run side by side
            yy,xx=ys[i:i+20000],xs[i:i+20000];here=a[yy,xx];med=[];gl=[]
            for side in(-1,1):
                d=T[yy,xx]*side;x,y=xx.astype(np.float32),yy.astype(np.float32);P=np.empty((n,len(xx),3),np.float32)
                for j in range(n):
                    m=core.sample(T,x+d[:,0]*step/2,y+d[:,1]*step/2);m*=np.where((m*d).sum(1)<0,-1,1)[:,None]
                    d=(m/(np.sqrt((m**2).sum(1))[:,None]+1e-6)).astype(np.float32);x,y=x+d[:,0]*step,y+d[:,1]*step
                    P[j]=core.sample(a,x,y)
                med.append(middle(P));gl.append(np.abs(core.luma(P)-core.luma(med[-1])))
            lo,hi=np.minimum(*med)-tol,np.maximum(*med)+tol;e=np.clip(here,lo,hi)-here
            odd=middle(np.concatenate(gl))
            w=mask[yy,xx]*np.clip((sure[yy,xx]-SURE)/.15,0,1)
            if REPEAT:w=w*np.clip((np.abs(e).max(1)+tol)/(REPEAT*odd+.5)-.5,0,1)
            D[yy,xx]=e*w[:,None]
        for _ in core.in_order(some,range(0,len(xs),20000),4):pass
        D*=1-cross[...,None]
        if CRISP<9:     # stitches, dashes and glints start and stop sharply; noise fades in and out
            q=core.luma(a);x,y=(cv2.Sobel(q,cv2.CV_32F,*o)/8 for o in((1,0),(0,1)))
            r=np.ones((5,5));run=cv2.dilate(np.abs(x*T[...,0]+y*T[...,1]),r);tall=cv2.dilate(np.abs(core.luma(D)),r)
            soft=1-B(np.clip((run/(tall+4)-CRISP)/.12,0,1),1.);all_=np.abs(core.luma(D))
            share=B(all_*soft,15)/(B(all_,15)+.02)              # mostly sharp bumps: a weave or hatching, leave the whole area
            D*=(soft*np.clip((share-SOFT)/.2,0,1))[...,None]
        # whatever would vanish as a long thin line is a drawn line, not noise
        s=core.luma(D)
        for q in(np.maximum(s,0),np.maximum(-s,0)):
            t=q-cv2.morphologyEx(q,cv2.MORPH_OPEN,k5);c,L,st,_=cv2.connectedComponentsWithStats((t>THIN).astype(np.uint8),connectivity=8)
            ln=np.hypot(st[:,2],st[:,3]);keep=(ln>=LONG)&(st[:,4]<=4.*ln);keep[0]=False
            D*=1-np.clip(B(cv2.dilate(keep[L].astype(np.float32),np.ones((3,3))),.6),0,1)[...,None]
        a=a+D
    return a
