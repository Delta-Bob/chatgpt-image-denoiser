"""Even out smears along strands of hair. A smear is a bump along a strand: lighter or darker than the strand on
both sides of it. Highlights ramp up over a longer way, strands and their ends go on at one side, and hairs that
cross are thin lines with a direction of their own; all of those stay."""
import cv2,numpy as np,picture_core as core
B=core.blur
def field(a):
    """0-1: how likely an area is filled with strands. Only a rough guide: knit can look the same, so unsmear is careful too."""
    g=core.luma(a.astype(np.float32));q=B(g,1.3);xx,yy,xy=(cv2.Sobel(q,cv2.CV_32F,*o) for o in((2,0),(0,2),(1,1)))
    d=np.sqrt((xx-yy)**2+4*xy*xy);e,f=(xx+yy+d)/2,(xx+yy-d)/2;m=np.abs(e)>np.abs(f);big,small=np.where(m,e,f),np.abs(np.where(m,f,e))
    w=np.minimum(np.abs(big),12)
    line=B(w*(1-np.minimum(small/(np.abs(big)+.1),1)),12)/(B(w,12)+.3)      # ridges bend across but not along
    light,dark=B((big>1.5).astype(np.float32),10),B((big<-1.5).astype(np.float32),10)
    both=np.minimum(light,dark)                                             # an outline alone has no second ridge near
    F=np.clip((line-.58)/.1,0,1)*np.clip((both-.06)/.08,0,1)
    k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(25,25)); F=cv2.morphologyEx(F,cv2.MORPH_CLOSE,k)
    k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(41,41)); F=cv2.morphologyEx(F,cv2.MORPH_OPEN,k)                                  # lips, frames and brows are smaller than hair
    return np.clip(B(F,4),0,1)
REACH,STEP,TOL,ROUNDS=12,1.5,.5,4
TURN=.82     # cosine of the angle from which a thin line counts as crossing the strands
REPEAT=1.2   # a bump must stand out this much from the other unevenness along the strand, or it is a pattern
THIN,LONG=4.0,14
BUSY,CROSS,CRISP,SOFT=.45,6,.3,.4
def heading(g,near,wide):
    """Direction of the strands. Every slope counts about the same, so strong smears can't turn it."""
    q=B(g,near);x,y=(cv2.Sobel(q,cv2.CV_32F,*o)/8 for o in((1,0),(0,1)));k=1/(np.sqrt(x*x+y*y)+CALM);x,y=x*k,y*k
    n=np.zeros((3,)+g.shape,np.float32);far=n.copy()
    for i,v in enumerate((x*x,x*y,y*y)):n[i],far[i]=B(v,wide),B(v,FAR*wide)
    size=lambda t:np.sqrt((t[0]-t[2])**2+4*t[1]**2)/(t[0]+t[2]+.02)
    a,b,c=n+LEAN*far;t=.5*np.arctan2(2*b,a-c)+np.pi/2       # where a smear hides the strand, its surroundings tell
    return np.dstack([np.cos(t),np.sin(t)]).astype(np.float32),np.maximum(size(n),size(far))
FAR,LEAN,SURE=2.5,.5,.3
CALM,WIDE=2.0,1.7     # a small WIDE follows curls closely; a large one cuts across them
def unsmear(a,mask,reach=None,step=None,tol=None,rounds=None):
    reach,step,tol,rounds=reach or REACH,step or STEP,TOL if tol is None else tol,rounds or ROUNDS
    a=a.astype(np.float32);n=int(reach/step);mask=mask.astype(np.float32)
    g=core.luma(a);k5=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
    fine=np.maximum(cv2.morphologyEx(g,cv2.MORPH_CLOSE,k5)-g,g-cv2.morphologyEx(g,cv2.MORPH_OPEN,k5))
    T1,s1,_=core.direction(g,.8,1.5)
    x,y=(cv2.Sobel(B(g,1.3),cv2.CV_32F,*o)/8 for o in((1,0),(0,1)))
    mask=mask*np.clip((B((np.sqrt(x*x+y*y)>1.2).astype(np.float32),7)-BUSY)/.2,0,1)     # freckles on plain skin are no smears
    for _ in range(rounds):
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
                med.append(np.median(P,0));gl.append(np.abs(core.luma(P)-core.luma(med[-1])))
            lo,hi=np.minimum(*med)-tol,np.maximum(*med)+tol;e=np.clip(here,lo,hi)-here
            odd=np.median(np.concatenate(gl),0)
            w=mask[yy,xx]*np.clip((sure[yy,xx]-SURE)/.15,0,1)
            if REPEAT:w=w*np.clip((np.abs(e).max(1)+tol)/(REPEAT*odd+.5)-.5,0,1)
            D[yy,xx]=e*w[:,None]
        for _ in core.in_order(some,range(0,len(xs),20000),4):pass
        D*=1-cross[...,None]
        if CRISP<9:     # stitches, dashes and glints start and stop sharply; smears fade in and out
            q=core.luma(a);x,y=(cv2.Sobel(q,cv2.CV_32F,*o)/8 for o in((1,0),(0,1)))
            r=np.ones((5,5));run=cv2.dilate(np.abs(x*T[...,0]+y*T[...,1]),r);tall=cv2.dilate(np.abs(core.luma(D)),r)
            soft=1-B(np.clip((run/(tall+4)-CRISP)/.12,0,1),1.);all_=np.abs(core.luma(D))
            share=B(all_*soft,15)/(B(all_,15)+.02)              # mostly sharp bumps: knit or hatching, leave the whole area
            D*=(soft*np.clip((share-SOFT)/.2,0,1))[...,None]
        # whatever would vanish as a long thin line is a hair, not a smear
        s=core.luma(D)
        for q in(np.maximum(s,0),np.maximum(-s,0)):
            t=q-cv2.morphologyEx(q,cv2.MORPH_OPEN,k5);c,L,st,_=cv2.connectedComponentsWithStats((t>THIN).astype(np.uint8),connectivity=8)
            ln=np.hypot(st[:,2],st[:,3]);keep=(ln>=LONG)&(st[:,4]<=4.*ln);keep[0]=False
            D*=1-np.clip(B(cv2.dilate(keep[L].astype(np.float32),np.ones((3,3))),.6),0,1)[...,None]
        a=a+D
    return a

DARK=6.0        # brightness (0-255) added before comparing shades by ratio, so grain in near-black counts little
ALONG,ACROSS,STOP=18.0,2.0,35.0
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
def strandlike(a):
    """0-1: a generous map that also finds broad, smooth or very dark strands. It takes in cloth and faces as well, so use it
    only together with find_hair."""
    L=np.log(np.maximum(core.luma(B(a.astype(np.float32),.7)),0)+DARK); L=(L-np.log(DARK))/np.log(255/DARK+1)*255
    s=cv2.resize(np.repeat(L[...,None],3,2).astype(np.float32),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
    return cv2.resize(field(s).astype(np.float32),a.shape[1::-1],interpolation=cv2.INTER_LINEAR)
def unpatch(a,mask,rounds=2):
    """Take out patches wider than unsmear can see (up to about 40 pixels): shading that comes and goes along strands that
    simply carry on. A patch lies over several strands side by side and a hair is one thin line, so the correction is
    averaged across the strands: patches go, single hairs cancel out and stay."""
    a=a.astype(np.float32)
    for _ in range(rounds):
        T,sure=heading(core.luma(a).astype(np.float32),1.0,WIDE);c=average(a,T,2.5).astype(np.float32)
        D=average((average(c,T,ALONG,STOP)-c).astype(np.float32),np.dstack([-T[...,1],T[...,0]]),ACROSS)
        a=(a+D*(mask*np.clip((sure-SURE)/.2,0,1))[...,None]).astype(np.float32)
    return a
def lines_back(original,a,hair,gain=1.,least=.01,most=.45):
    """Strands the cleaning flattened, most of all in dark hair, come back from the original as lines only: averaged along
    the hair, so patches and grain cancel out, and as brightness only, so all colour stays that of the cleaned picture."""
    o,a=original.astype(np.float32),a.astype(np.float32)
    shade=lambda v:np.log(np.maximum(core.luma(v),0)+DARK).astype(np.float32)
    even=lambda L:((L-np.log(DARK))/np.log(255/DARK+1)*255).astype(np.float32)       # dark hair as clear as light hair
    grey=lambda v:np.repeat(v[...,None],3,2).astype(np.float32)
    so=shade(o); hair=hair.astype(np.float32)
    T,sure=heading(even(B(so,.7)),1.0,4.0); room=B(hair,5)+1e-3
    def lines(v):return average(grey(v-B(v*hair,5)/room),T,9)[...,0]
    want=lines(so); lost=want-lines(shade(a))
    d=np.sign(lost)*np.clip(np.abs(lost)*gain-least,0,most)*(want*lost>0)            # only ever towards the original
    return np.clip((a+DARK)*np.exp(d*hair*np.clip((sure-SURE)/.2,0,1))[...,None]-DARK,0,255).astype(np.float32)
