"""Bring back small dots, such as freckles, that grain cleaning took for grain."""
import cv2,numpy as np
B=lambda x,s:cv2.GaussianBlur(x,(0,0),s)
LUM=np.float32([.299,.587,.114])
WEAK,ABOVE=1.8,1.6     # a freckle is at least this deep (0-255), and this many times deeper than the grain around it
EL=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))
def depth(g):
    """How far a thin dark mark stands out from what is beside it."""
    return cv2.morphologyEx(g,cv2.MORPH_CLOSE,EL)-g
def freckles(O,J):
    """O: original, J: cleaned. Round dark spots on plain ground that rise clearly above the grain."""
    O,J=O.astype(np.float32),J.astype(np.float32); s=B(O,.7); d=depth(s@LUM); have=cv2.dilate(depth(J@LUM),np.ones((3,3)))
    ground=cv2.morphologyEx(cv2.medianBlur(np.clip(J@LUM,0,255).astype(np.uint8),9),cv2.MORPH_GRADIENT,np.ones((13,13),np.uint8))
    grain=B(np.minimum(d,WEAK),12)
    n,L,st,_=cv2.connectedComponentsWithStats((d>.5*WEAK).astype(np.uint8),connectivity=8)
    top=np.zeros(n);np.maximum.at(top,L.ravel(),d.ravel());flat=np.bincount(L.ravel(),ground.ravel(),n)/st[:,4];gr=np.bincount(L.ravel(),grain.ravel(),n)/st[:,4]
    got=np.zeros(n);np.maximum.at(got,L.ravel(),have.ravel())
    w,h=st[:,2],st[:,3]
    ok=(top>np.maximum(WEAK,ABOVE*gr))&(st[:,4]>=4)&(st[:,4]<=36)&(np.maximum(w,h)<=7)&(np.maximum(w,h)<=2*np.minimum(w,h))&(flat<26)&(got<.6*top); ok[0]=False
    m=np.clip(B(cv2.dilate(ok[L].astype(np.float32),np.ones((3,3))),.6),0,1)[...,None]
    k=lambda a:np.dstack([cv2.medianBlur(np.clip(a[...,c],0,255).astype(np.uint8),9) for c in range(3)]).astype(np.float32)
    return J+(np.minimum(k(J)+(s-k(s)),J)-J)*m
