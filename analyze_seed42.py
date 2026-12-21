"""Recompute error counts and charts from an extracted seed 42 evaluation folder."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score,roc_auc_score

root=Path(sys.argv[1])/'real'
out=Path(sys.argv[2])
out.mkdir(exist_ok=True,parents=True)
runs=pd.read_csv(root/'summary/all_runs.csv')
assert len(runs)==6 and set(runs.seed)=={42}
errors=[]
for r in runs.itertuples():
    folder=root/'main'/r.model/'42'
    t=json.loads((folder/'validation.json').read_text())['field_threshold']
    for unit,n in [('document',2304),('field',2592)]:
        df=pd.read_csv(folder/f'{unit}s_{r.condition}.csv')
        assert len(df)==n and df.source_id.nunique()==276 and df.label.sum()==1200
        pred=df.score>=t
        assert np.isclose(f1_score(df.label,pred),getattr(r,unit+'_f1'))
        assert np.isclose(roc_auc_score(df.label,df.score),getattr(r,unit+'_auc'))
        df['miss']=(~pred)&(df.label==1)
        df['alarm']=pred&(df.label==0)
        df['all']='all'
        keys=['all','quality','dataset','type' if unit=='field' else 'field_type']
        if unit=='document':
            df['size']=pd.cut(df.area_percent,[0,.05,.2,1,np.inf],right=False,labels=['<0.05%','0.05 to <0.2%','0.2 to <1%','1% or more']).astype(str)
            df.loc[df.label==0,'size']='clean'
            keys.append('size')
        for key in keys:
            for name,g in df.groupby(key):
                errors.append([r.model,r.condition,unit,t,key,name,len(g),g.label.sum(),len(g)-g.label.sum(),g.miss.sum(),g.alarm.sum()])
pd.DataFrame(errors,columns='model condition unit threshold grouping group n altered clean misses false_positives'.split()).to_csv(out/'errors_by_group.csv',index=False)
p=pd.read_csv(root/'summary/pixel_groups_all_seeds.csv')
for key,labels,axis,file in [('jpeg_',['95','75','50','30'],'JPEG quality','jpeg'),('size_bin_',['0','1','2','3'],'Edited area as a percentage of the image (altered images only)','area')]:
    fig,ax=plt.subplots(figsize=(9,4.7),layout='constrained')
    for (model,condition),g in p[p.group.str.startswith(key)].groupby(['model','condition']):
        y=g.set_index('group').f1.reindex([key+x for x in labels])
        ax.plot(range(len(labels)),y,marker='o' if model=='swin' else 's',linestyle='-' if condition=='A' else '--',color='#143B61' if model=='swin' else '#B94318',lw=2.3,label=model.title()+' '+condition)
    ax.set_xticks(range(len(labels)),labels if file=='jpeg' else ['<0.05%','0.05 to <0.2%','0.2 to <1%','≥1%'])
    ax.set(xlabel=axis,ylabel='Pixel F1',ylim=(-.025,1))
    ax.grid(axis='y',alpha=.25)
    ax.legend(ncol=4,loc='upper center',frameon=False)
    ax.spines[['top','right']].set_visible(False)
    ax.set_title('Seed 42    /    A redraws a digit, B copies a digit from the same receipt',loc='left',pad=14)
    fig.savefig(out/(file+'.png'),dpi=180)
    plt.close(fig)
print('Verified field and document F1 and ROC AUC for all six rows.')
