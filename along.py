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
def average(a,T,size,stop=None,step=1.5):
    """Average along the direction T, `size` pixels to each side. With `stop`, a colour that far off (0-255) ends the walk."""
    h,w=a.shape[:2]
    def strip(y0):
        y1=min(y0+48,h);here=a[y0:y1];Y,X=np.mgrid[y0:y1,:w].astype(np.float32);total=here.copy();n=np.ones((y1-y0,w,1),np.float32)
        for side in(-1,1):
            d=T[y0:y1]*side;x,y=X.copy(),Y.copy();at=lambda q:cv2.remap(q,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE);go=np.ones((y1-y0,w,1),np.float32)
            for k in range(1,int(2.2*size/step)+1):
                x+=d[...,0]*step;y+=d[...,1]*step;v=at(a)
                if stop:q=np.abs(v-here).max(2,keepdims=True)/stop;q*=q;go=np.minimum(go,np.exp(-q*q))      # once stopped it stays stopped
                g=float(np.exp(-(step*k)**2/(2*size*size)))*go;total+=g*v;n+=g
                m=at(T);m*=np.where((m*d).sum(2)<0,-1,1)[...,None].astype(np.float32)
                d=m/(np.sqrt((m**2).sum(2))[...,None]+1e-6)
        return total/n
    return np.concatenate(list(core.in_order(strip,range(0,h,48),4)))
def correction(a,rounds):
    """What has to be added to `a` to even it out along its lines. Noise lies over several lines side by side and a
    line is thin, so the correction is averaged across them: noise goes, single lines cancel out and stay."""
    a=a.astype(np.float32);b=a
    for _ in range(rounds):
        T,sure=heading(core.luma(b).astype(np.float32),1.0,WIDE);c=average(b,T,2.5).astype(np.float32)
        D=average((average(c,T,ALONG,STOP)-c).astype(np.float32),np.dstack([-T[...,1],T[...,0]]),ACROSS)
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
    D=(D+(average(D,T,2.0,step=1.0)-D)*np.clip((sure-SURE)/.2,0,1)[...,None]).astype(np.float32)
    # a thin line is corrected like the ground beside it, or it would wear away with the noise
    g=B(core.luma(a),.5).astype(np.float32);k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
    thin=np.clip((np.maximum(cv2.morphologyEx(g,cv2.MORPH_CLOSE,k)-g,g-cv2.morphologyEx(g,cv2.MORPH_OPEN,k))-THIN)/THIN,0,1)*single(a)
    return D+(average(D,np.dstack([-T[...,1],T[...,0]]),2.0,step=1.0)-D)*thin[...,None]
def lines_back(original,a,least=.01,most=.45):
    """Fine lines the cleaning flattened come back from the original: averaged along their direction, so noise cancels out,
    and as brightness only, so all colour stays that of the cleaned picture."""
    o,a=original.astype(np.float32),a.astype(np.float32)
    shade=lambda v:np.log(np.maximum(core.luma(v),0)+DARK).astype(np.float32)
    even=lambda L:((L-np.log(DARK))/np.log(255/DARK+1)*255).astype(np.float32)       # dark areas as clear as light ones
    grey=lambda v:np.repeat(v[...,None],3,2).astype(np.float32)
    so=shade(o);T,sure=heading(even(B(so,.7)),1.0,4.0)
    def lines(v):return average(grey(v-B(v,5)),T,9)[...,0]
    want=lines(so);lost=want-lines(shade(a))
    d=np.sign(lost)*np.clip(np.abs(lost)-least,0,most)*(want*lost>0)            # only ever towards the original
    return np.clip((a+DARK)*np.exp(d*np.clip((sure-SURE)/.2,0,1))[...,None]-DARK,0,255).astype(np.float32)
