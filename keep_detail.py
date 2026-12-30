"""Look after small drawn marks: lashes, petal lines, freckles, stitches, single hairs.

    freckles(original, cleaned)   bring back faint freckles that grain cleaning took for grain
    restore(before, after)        put back marks a later step lost
"""
import cv2,numpy as np
B=lambda x,s:cv2.GaussianBlur(x,(0,0),s)
LUM=np.float32([.299,.587,.114])
THIN=7          # marks are narrower than this many pixels, less the rim
FAINT=5.0       # weakest mark (0-255) worth keeping
CRISP=.24       # how much of its depth a mark gains from one pixel to the next at its side
EVEN=1.2        # among strands no spot of a mark comes back deeper than this many times the mark's middle depth
BOLD=24.0       # among strands only marks that stand out this much (0-255) come back here: a fainter one may be a smear,
                # and strands.lines_back brings those strands back without it
EL=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(THIN,THIN)); K3=np.ones((3,3),np.uint8)
def strands(a):
    """0-1: areas filled with lines close together that run the same way (hair, fur)."""
    q=B(a@LUM,1.); gx,gy=cv2.Sobel(q,5,1,0)/8,cv2.Sobel(q,5,0,1)/8; m=cv2.magnitude(gx,gy); k=np.minimum(1,4/(m+1e-3))
    x,y=gx*k,gy*k; xx,yy,xy=B(x*x,7),B(y*y,7),B(x*y,7)
    return np.clip((np.sqrt((xx-yy)**2+4*xy*xy)/(xx+yy+.3)-.35)/.25,0,1)*np.clip((B((m>1.2).astype(np.float32),7)-.55)/.2,0,1)
def depth(g,sign):
    """How far a thin mark stands out from what is beside it; sign 1 = dark marks, -1 = light ones."""
    g=g*sign; return cv2.morphologyEx(g,cv2.MORPH_CLOSE,EL)-g
def marks(J,hair,sign):
    """Mask of real marks: thin, crisp at the side, and among strands also bold."""
    g=J@LUM; d=depth(g,sign); s=cv2.magnitude(cv2.Sobel(g,5,1,0),cv2.Sobel(g,5,0,1))/8
    side=cv2.dilate(s,K3); peak=cv2.dilate(d,K3)
    on=((d>FAINT)&(d>.35*peak)&(side>CRISP*peak)).astype(np.uint8)
    n,lab,st,_=cv2.connectedComponentsWithStats(on,connectivity=8); keep=np.zeros(n,bool)
    top=np.zeros(n,np.float32); np.maximum.at(top,lab.ravel(),d.ravel())
    inside=np.bincount(lab.ravel(),hair.ravel(),n)/np.maximum(st[:,4],1)
    keep=np.where(inside>.4,top>BOLD,(st[:,4]>=2)&(top>FAINT+1)); keep[0]=False
    o=np.flatnonzero(on.ravel()); l=lab.ravel()[o]; v=d.ravel()[o]; k=np.lexsort((v,l)); l,v=l[k],v[k]
    first=np.searchsorted(l,np.arange(n)); mid=np.ones(n,np.float32)*255; c=st[:,4]; mid[1:]=v[first[1:]+c[1:]//2]
    cap=np.where((inside>.4)&(top<=2*BOLD),EVEN*mid,1e3)[lab].astype(np.float32)
    return keep[lab],d,np.clip(cap/np.maximum(d,1),0,1)
def ground(a,free,s=2.5):
    """The colour beside the marks, carried in under them."""
    w=free[...,None]; return B(a*w,s)/np.maximum(B(free,s),1e-3)[...,None]
def restore(J,Q,hair=None,info=None):
    J,Q=J.astype(np.float32),Q.astype(np.float32); hair=strands(J) if hair is None else hair
    out=Q
    for sign in (1,-1):
        m,d,share=marks(J,hair,sign)
        has=cv2.dilate(depth(Q@LUM,sign),K3)                 # up to 1 px away counts as still there
        miss=np.clip((.8-has/np.maximum(d,1))/.3,0,1)*m
        w=m.astype(np.float32); miss=B(miss*w,2)/np.maximum(B(w,2),1e-3)*w     # whole stretches, not single pixels
        miss=np.clip(miss*1.5,0,1)
        if info is not None: info.append((m,d))
        area=cv2.dilate(miss,K3); free=1-cv2.dilate(w,K3); soft=np.maximum(miss,B(area,.7)*(area>0))
        free=np.maximum(free,.002)
        new=ground(out,free)+(J-ground(J,free))*np.where(m,share,1)[...,None]
        new=np.clip(new,np.minimum(J,out),np.maximum(J,out))     # never past the original colour
        # only ever deepen the mark, so nothing beside it is lifted
        new=np.where(((new-out)@LUM*sign<0)[...,None],new,out)
        out=out+(new-out)*soft[...,None]
    return np.clip(out,0,255)

WEAK,ABOVE=1.8,1.6     # a freckle is at least this deep (0-255), and this many times deeper than the grain around it
def freckles(O,J,info=None):
    """O: original, J: cleaned. Round dark spots on plain ground that rise clearly above the grain."""
    O,J=O.astype(np.float32),J.astype(np.float32); s=B(O,.7); d=depth(s@LUM,1); have=cv2.dilate(depth(J@LUM,1),np.ones((3,3)))
    ground=cv2.morphologyEx(cv2.medianBlur(np.clip(J@LUM,0,255).astype(np.uint8),9),cv2.MORPH_GRADIENT,np.ones((13,13),np.uint8))
    grain=B(np.minimum(d,WEAK),12)
    n,L,st,_=cv2.connectedComponentsWithStats((d>.5*WEAK).astype(np.uint8),connectivity=8)
    top=np.zeros(n);np.maximum.at(top,L.ravel(),d.ravel());flat=np.bincount(L.ravel(),ground.ravel(),n)/st[:,4];gr=np.bincount(L.ravel(),grain.ravel(),n)/st[:,4]
    got=np.zeros(n);np.maximum.at(got,L.ravel(),have.ravel())
    w,h=st[:,2],st[:,3]
    ok=(top>np.maximum(WEAK,ABOVE*gr))&(st[:,4]>=4)&(st[:,4]<=36)&(np.maximum(w,h)<=7)&(np.maximum(w,h)<=2*np.minimum(w,h))&(flat<26)&(got<.6*top); ok[0]=False
    if info is not None: info.append(int(ok.sum()))
    m=np.clip(B(cv2.dilate(ok[L].astype(np.float32),np.ones((3,3))),.6),0,1)[...,None]
    k=lambda a:np.dstack([cv2.medianBlur(np.clip(a[...,c],0,255).astype(np.uint8),9) for c in range(3)]).astype(np.float32)
    return J+(np.minimum(k(J)+(s-k(s)),J)-J)*m

