"""Paired replay on previously reviewed, labeled football clips."""
import json
import cv2 as cv
import numpy as np
from football import DATA, ROOT, Tracks

def evaluate():
    report={}
    for dataset in ('review','validation'):
        for i,g in json.loads((DATA/(dataset+'.json')).read_text())['games'].items():
            if g['sport']!='soccer':continue
            v=cv.VideoCapture(str(DATA/f'm{i}.mp4'))
            v.set(1,g['start']-5)
            tr=Tracks()
            predictions=[]
            for j in range(-5,10):
                ok,x=v.read()
                assert ok
                r=tr.update(cv.resize(x,(1280,720)))
                if j>=0:predictions.append(r)
            v.release()
            truth=g['labels384']
            def hit(p,t):
                return bool(t and p is not None and np.linalg.norm(np.array(p)-np.array(t)*1280/384)<=32)
            found=[hit(r and r['p'],t) for r,t in zip(predictions,truth)]
            ids=[j for j in range(2,7) if truth[j] and truth[j+3]]
            hits=sum(found[j] and hit(predictions[j]['pred'][1],truth[j+3]) for j in ids)
            old=g['scores'][1]
            report[i]=dict(old=old['found'],new=sum(found),total=old['visible'],oldForecast=old['errors']['3']['hits'],newForecast=hits,eligible=len(ids))
            print(i,report[i])
    (ROOT/'metrics.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':evaluate()
