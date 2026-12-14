"""Causal wide-pitch tracking for white balls. All screen coordinates at 1280 x 720."""
import json
from pathlib import Path
import cv2 as cv
import numpy as np
from sprint_motion import forecast,movement

ROOT=Path('results/football')
DATA=Path('results/rematch')
MODEL=json.loads((DATA/'motion.json').read_text())

def candidates(frame,old):
    hsv=cv.cvtColor(frame,cv.COLOR_BGR2HSV)
    green=cv.inRange(hsv,(26,42,38),(88,255,235))
    white=cv.inRange(hsv,(0,0,161),(179,88,255))
    y=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
    delta=cv.subtract(y,cv.cvtColor(old,cv.COLOR_BGR2GRAY))
    _,_,stats,centers=cv.connectedComponentsWithStats(white)
    good=(stats[:,4]>=3)&(stats[:,4]<=100)&(stats[:,2:4].max(1)<=15)
    out=[]
    for (x,t,w,h,area),p in zip(stats[good],centers[good]):
        if min(w,h)<2 or max(w,h)>min(w,h)*3.5 or t<13 or x<13 or t+13>=720 or x+13>=1280:continue
        patch=green[t-10:t+h+10,x-10:x+w+10]
        if patch.mean()<198:continue
        diff=delta[t:t+h,x:x+w].max()
        if diff<18:continue
        strength=float(diff)*min(1,area/9)*min(1,area/(w*h*.6))*(patch.mean()/255)**3
        out.append((p,strength))
    return sorted(out,key=lambda item:-item[1])[:25]

class Tracks:
    def __init__(self):
        self.active=[]
        self.old=None
        self.shifts=[]
    def update(self,f):
        old=self.old if self.old is not None else f
        self.old=f
        small=lambda im:cv.resize(im,(512,288),interpolation=cv.INTER_AREA)
        self.shifts.append(movement(small(old),small(f)))
        self.shifts=self.shifts[-2:]
        current=[]
        for p,s in candidates(f,old):
            best=(s,[p])
            for points,score in self.active:
                velocity=points[-1]-points[-2] if len(points)>1 else np.zeros(2)
                error=np.linalg.norm(p-points[-1]-velocity)
                if error>(44 if len(points)==1 else 18):continue
                q=s+score*.85*np.exp(-error/(55 if len(points)==1 else 20))
                if q>best[0]:best=(q,points[-11:]+[p])
            current.append((best[1],best[0]))
        self.active=current
        if not current:return None
        shift=np.mean(self.shifts,axis=0)*2.5
        def rank(item):
            path,score=item
            if len(path)<3:return 0
            velocities=np.diff(path[-5:],axis=0)-shift
            speed=np.linalg.norm(velocities.mean(0))
            return score*(1+min(3,speed/3))/(1+np.std(velocities,axis=0).sum()/5)
        track,strength=max(current,key=rank)
        if len(track)<3 or strength<70:return None
        pred=forecast(np.array(track[-3:])/2.5,self.shifts,MODEL)*2.5
        return dict(p=track[-1].tolist(),trace=np.array(track).tolist(),pred=pred.tolist())

def contested(track,players):
    if not track or len(track['trace'])<5:return False
    path=np.array(track['trace'][-5:])
    velocity=np.diff(path,axis=0)
    if np.linalg.norm(velocity.mean(0))<5 or np.linalg.norm(velocity.std(0))>3:return False
    p=path[-1]
    end=np.array(track['pred'][2])
    feet=[np.array([o['x'],o['y']+.58*o['h']]) for o in players if o['kind']=='person']
    return sum(np.linalg.norm(end-q)<50 and np.linalg.norm(p-q)>np.linalg.norm(end-q) for q in feet)>=2

def scan(source,limit=150):
    from detect import boxes
    cap=cv.VideoCapture(str(source))
    fps=cap.get(cv.CAP_PROP_FPS)
    tr=Tracks()
    try:
        for j in range(limit):
            ok,img=cap.read()
            if not ok:break
            frame=cv.resize(img,(1280,720))
            r=tr.update(frame)
            if j<fps or not r or len(r['trace'])<5:continue
            if np.linalg.norm(np.diff(r['trace'][-5:],axis=0).mean(0))<5:continue
            people=[o for o in boxes(frame,width=1536) if o['kind']=='person' and o['y']<690]
            if contested(r,people):
                return dict(frame=j,fps=fps,people=people,**r),frame
    finally:cap.release()
    return None,None

def prepare():
    ROOT.mkdir(exist_ok=True)
    event,frame=scan(DATA/'m302.mp4')
    if not event:raise RuntimeError('No contest detected')
    print(event['frame'],event['p'],event['pred'],len(event['people']))
    (ROOT/'event.json').write_text(json.dumps(event,indent=2))
    cv.imwrite(str(ROOT/'moment.png'),frame)
    # Make an anonymous pitch view for the generation service. Only the pitch
    # and abstract team markers are used; the original stays local.
    grass=cv.cvtColor(frame,cv.COLOR_BGR2HSV)
    mask=cv.inRange(grass,(26,32,35),(90,255,255))
    field=frame.copy()
    field[:224]=(52,84,39)
    field[680:]=(52,84,39)
    remove=np.zeros(mask.shape,np.uint8)
    teams=[]
    for o in event['people']:
        x,y,w,h=[round(o[k]) for k in ['x','y','w','h']]
        patch=grass[y-h//4:y+h//4,x-w//3:x+w//3]
        red=((patch[:,:,0]<13)|(patch[:,:,0]>165))&(patch[:,:,1]>60)
        team='red' if red.mean()>.12 else 'lime' if np.mean(patch[:,:,2]>180)>.1 else 'black'
        teams.append((x,y+int(h*.45),team))
        cv.ellipse(remove,(x,y),(w//2+6,int(h*.7)+3),0,0,360,255,-1)
    field=cv.inpaint(field,remove,5,cv.INPAINT_TELEA)
    field=cv.GaussianBlur(field,(9,9),2)
    for x,y,team in teams:
        color={'red':(48,47,240),'lime':(69,255,193),'black':(35,30,26)}[team]
        cv.circle(field,(x,y+2),10,(35,49,20),-1,cv.LINE_AA)
        cv.circle(field,(x,y),10,(248,251,245),-1,cv.LINE_AA)
        cv.circle(field,(x,y),8,color,-1,cv.LINE_AA)
    ball=tuple(np.rint(event['p']).astype(int))
    cv.circle(field,ball,8,(31,40,20),-1,cv.LINE_AA)
    cv.circle(field,ball,6,(255,255,255),-1,cv.LINE_AA)
    cv.imwrite(str(ROOT/'board.png'),cv.resize(field,(1248,704),interpolation=cv.INTER_AREA))
if __name__=='__main__':prepare()
