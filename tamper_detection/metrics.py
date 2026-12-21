"""Metrics with explicit undefined values and deterministic threshold selection."""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

def classification(labels,scores,threshold=.5):
    y=np.asarray(labels,dtype=bool);p=np.asarray(scores,dtype=float)
    q=p>=threshold
    tp=int((y&q).sum());fp=int((~y&q).sum());fn=int((y&~q).sum());tn=int((~y&~q).sum())
    div=lambda a,b:float(a/b) if b else None
    return {"n":len(y),"positive":int(y.sum()),"tp":tp,"fp":fp,"fn":fn,"tn":tn,
            "precision":div(tp,tp+fp),"recall":div(tp,tp+fn),"f1":div(2*tp,2*tp+fp+fn),
            "iou":div(tp,tp+fp+fn),"false_alarm_rate":div(fp,fp+tn),
            "auc":float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,
            "pr_auc":float(average_precision_score(y,p)) if len(np.unique(y))==2 else None}

class PixelHistogram:
    """Streaming pixel metrics. AUC/AP are binned estimates, not exact ranking."""
    def __init__(self,bins=4096):
        self.bins=bins;self.pos=np.zeros(bins,dtype=np.int64);self.neg=self.pos.copy()
    def add(self,target,scores):
        y=np.asarray(target,dtype=bool).ravel()
        s=np.clip(np.asarray(scores).ravel(),0,1)
        b=np.minimum((s*self.bins).astype(int),self.bins-1)
        self.pos+=np.bincount(b[y],minlength=self.bins)
        self.neg+=np.bincount(b[~y],minlength=self.bins)
    def metrics(self,t):
        b=min(self.bins-1,int(t*self.bins));tp=self.pos[b:].sum();fp=self.neg[b:].sum()
        P=self.pos.sum();N=self.neg.sum();fn=P-tp
        div=lambda a,b:float(a/b) if b else None
        tp_curve=np.cumsum(self.pos[::-1]);fp_curve=np.cumsum(self.neg[::-1])
        auc=ap=None
        if P and N:
            auc=float(np.trapezoid(np.r_[0,tp_curve/P],np.r_[0,fp_curve/N])) if hasattr(np,"trapezoid") else float(np.trapz(np.r_[0,tp_curve/P],np.r_[0,fp_curve/N]))
            precision=tp_curve/np.maximum(1,tp_curve+fp_curve)
            ap=float(np.sum(self.pos[::-1]/P*precision))
        return {"positive_pixels":int(P),"negative_pixels":int(N),"tp":int(tp),"fp":int(fp),
                "fn":int(fn),"precision":div(tp,tp+fp),"recall":div(tp,P),
                "f1":div(2*tp,2*tp+fp+fn),"iou":div(tp,tp+fp+fn),"auc":auc,"pr_auc":ap}

def best_threshold(metric_fn,grid):
    return max(grid,key=lambda x:((metric_fn(x).get("f1") or 0),-abs(x-.5)))
