"""Even out noise along the drawing's own lines. A line, a fold or a brush stroke keeps its shade along its length;
noise comes and goes. So each pixel is compared with its neighbours in the direction the drawing runs there."""
import cv2,numpy as np,picture_core as core
B=core.blur
SURE=.3               # how clear a direction must be before anything is evened along it
CALM,WIDE=2.0,1.7     # a small WIDE follows curls closely; a large one cuts across them
FAR,LEAN=2.5,.5       # where noise hides the direction, look this much wider, and trust that this much
DARK=6.0              # brightness (0-255) added before comparing shades by ratio, so grain in near-black counts little
ALONG,ACROSS,STOP=18.0,2.0,35.0
THIN=3.0              # how far (0-255) a thin line stands out from what is beside it
CROWD=.70             # share of sloping ground from which lines count as many, not single
MOST=3.0              # noise is weak: a difference up to this (0-255) is evened out, one twice as large is drawing and stays
STRONG,ROUNDS,SLOW=20.0,4,12.0    # where lines run steadily: the same limit, passes, and how wide (pixels) a change must be to count as shading
def heading(g,near,wide):
    """The direction the drawing runs in at each pixel. Every slope counts about the same, so noise can't turn it."""
    q=B(g,near);x,y=(cv2.Sobel(q,cv2.CV_32F,*o)/8 for o in((1,0),(0,1)));k=1/(np.sqrt(x*x+y*y)+CALM);x,y=x*k,y*k
    n=np.zeros((3,)+g.shape,np.float32);far=n.copy()
    for i,v in enumerate((x*x,x*y,y*y)):n[i],far[i]=B(v,wide),B(v,FAR*wide)
    size=lambda t:np.sqrt((t[0]-t[2])**2+4*t[1]**2)/(t[0]+t[2]+.02)
    a,b,c=n+LEAN*far;t=.5*np.arctan2(2*b,a-c)+np.pi/2       # where noise hides the line, its surroundings tell
    return np.dstack([np.cos(t),np.sin(t)]).astype(np.float32),np.maximum(size(n),size(far))
def average(a,T,size,stop=None,step=1.5,need=None):
    """Average along the direction T, `size` pixels to each side. With `stop`, a colour that far off (0-255) ends the walk.
    Only pixels marked in `need` are worked out; the others stay as they are."""
    h,w=a.shape[:2];steps=int(2.2*size/step);many=a.ndim>2;out=a.astype(np.float32);flat=out.reshape((h*w,)+a.shape[2:])
    def strip(y0):      # one plane per value and hardly any new arrays: that is what keeps it fast
        y1=min(y0+48,h);todo=np.arange(y0*w,y1*w) if need is None else y0*w+np.flatnonzero(need[y0:y1])
        if not len(todo):return
        points=np.pad(todo,(0,-len(todo)%512),"edge").reshape(-1,512);Y,X=(v.astype(np.float32) for v in np.divmod(points,w))      # in rows, as OpenCV wants them
        here=a.reshape(flat.shape)[points];total=here.copy();n=np.ones_like(X)
        t=np.empty_like(n);weight=np.empty_like(n)
        for side in(-1,1):
            dx,dy=cv2.split(T.reshape(-1,2)[points]*np.float32(side));x,y=X.copy(),Y.copy();off=np.zeros_like(n)
            for k in range(1,steps+1):
                np.multiply(dx,step,out=t);x+=t;np.multiply(dy,step,out=t);y+=t
                at=lambda q:cv2.remap(q,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
                v=at(a);g=float(np.exp(-(step*k)**2/(2*size*size)))
                if stop:        # once stopped it stays stopped
                    q=cv2.split(cv2.absdiff(v,here));q=cv2.max(cv2.max(q[0],q[1]),q[2]);q*=1/stop;q*=q;np.maximum(off,q,out=off)
                    np.multiply(off,off,out=t);np.negative(t,out=t);cv2.exp(t,weight);weight*=g;n+=weight
                    v*=cv2.merge([weight]*3);total+=v
                else:v*=g;total+=v;n+=g
                if k==steps:break
                mx,my=cv2.split(at(T));np.multiply(mx,dx,out=t);t+=my*dy
                turn=np.copysign(1/(cv2.magnitude(mx,my)+1e-6),t);np.multiply(mx,turn,out=dx);np.multiply(my,turn,out=dy)
        total/=n[...,None] if many else n;flat[todo]=total.reshape((-1,)+flat.shape[1:])[:len(todo)]
    for _ in core.in_order(strip,range(0,h,48),4):pass
    return out
def correction(a,rounds):
    """What has to be added to `a` to even it out along its lines. Noise lies over several lines side by side and a
    line is thin, so the correction is averaged across them: noise goes, single lines cancel out and stay."""
    a=a.astype(np.float32);b=a
    for _ in range(rounds):
        T,sure=heading(core.luma(b).astype(np.float32),1.0,WIDE);c=average(b,T,2.5).astype(np.float32)
        need=sure>SURE;near=cv2.dilate(need.astype(np.uint8),np.ones((11,11),np.uint8))>0      # ACROSS reaches 3 pixels
        D=average(average(c,T,ALONG,STOP,need=near)-c,np.dstack([-T[...,1],T[...,0]]),ACROSS,need=need)
        b=(b+D*np.clip((sure-SURE)/.2,0,1)[...,None]).astype(np.float32)
    return b-a
def limited(D,most):
    return D*np.clip(2-np.abs(D).max(2,keepdims=True)/most,0,1)
def steady(a):
    """0-1: where lines lie close and run the same way. Along those, noise can be told from drawing much better."""
    q=B(core.luma(a).astype(np.float32),1.);x,y=(cv2.Sobel(q,cv2.CV_32F,*o)/8 for o in((1,0),(0,1)));k=1/(np.sqrt(x*x+y*y)+CALM);x,y=x*k,y*k
    xx,xy,yy=(B(v,5) for v in(x*x,x*y,y*y));n=xx+yy
    return (np.clip((np.sqrt((xx-yy)**2+4*xy*xy)/(n+.02)-.45)/.2,0,1)*np.clip((n-.12)/.12,0,1)).astype(np.float32)
def single(a):
    """0-1: where lines stand on their own on plain ground, not among many others."""
    x,y=(cv2.Sobel(B(core.luma(a).astype(np.float32),1.3),cv2.CV_32F,*o)/8 for o in((1,0),(0,1)))
    return 1-np.clip((B((np.hypot(x,y)>1.2).astype(np.float32),7)-CROWD)/.2,0,1)
def noise_along(a,where):
    """The correction for the whole picture: at most a weak one, and a stronger one where lines run steadily (`where`)."""
    from bumps import without_bumps
    D=limited(correction(a,2),MOST)
    if where.max()<=0:return D
    u=without_bumps(a,where);E=(u+correction(u,ROUNDS)-a).astype(np.float32)
    E-=B(E,SLOW)                                                        # what changes slowly is shading, not noise
    w=where[...,None];D=(D*(1-w)+limited(E,STRONG)*w).astype(np.float32)
    T,sure=heading(core.luma(B(a,.5)).astype(np.float32),1.0,WIDE)       # must not flicker along a line, or thin ones look dotted
    D=(D+(average(D,T,2.0,step=1.0,need=sure>SURE)-D)*np.clip((sure-SURE)/.2,0,1)[...,None]).astype(np.float32)
    # a thin line is corrected like the ground beside it, or it would wear away with the noise
    g=B(core.luma(a),.5).astype(np.float32);k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
    thin=np.clip((np.maximum(cv2.morphologyEx(g,cv2.MORPH_CLOSE,k)-g,g-cv2.morphologyEx(g,cv2.MORPH_OPEN,k))-THIN)/THIN,0,1)*single(a)
    return D+(average(D,np.dstack([-T[...,1],T[...,0]]),2.0,step=1.0,need=thin>0)-D)*thin[...,None]
def lines_back(original,a,least=.01,most=.45):
    """Fine lines the cleaning flattened come back from the original: averaged along their direction, so noise cancels out,
    and as brightness only, so all colour stays that of the cleaned picture."""
    o,a=original.astype(np.float32),a.astype(np.float32)
    shade=lambda v:np.log(np.maximum(core.luma(v),0)+DARK).astype(np.float32)
    even=lambda L:((L-np.log(DARK))/np.log(255/DARK+1)*255).astype(np.float32)       # dark areas as clear as light ones
    so=shade(o);T,sure=heading(even(B(so,.7)),1.0,4.0)
    want,have=cv2.split(average(np.dstack([v-B(v,5) for v in(so,shade(a))]),T,9,need=sure>SURE));lost=want-have
    d=np.sign(lost)*np.clip(np.abs(lost)-least,0,most)*(want*lost>0)            # only ever towards the original
    return np.clip((a+DARK)*np.exp(d*np.clip((sure-SURE)/.2,0,1))[...,None]-DARK,0,255).astype(np.float32)
