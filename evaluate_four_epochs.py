"""Evaluate the existing trusted four-epoch Fusion checkpoint without training."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import pandas as pd
import torch
from tamper_detection import reporting, training as t
from tamper_detection.data import load_config

def evaluate(root):
    cfg = load_config(root/'configs/config.yaml')
    cfg['data']['mode'] = 'real'
    manifest = root/'data/processed/real/manifest.jsonl'
    ident = t.config_identity(cfg)+'_'+hashlib.sha256(manifest.read_bytes()).hexdigest()[:12]
    work = root/'evaluation_seed42'/('replay_'+ident)
    dest = work/'results/real/main'
    for name in ['swin','clip','fusion']:
        source = root/'checkpoints/real/main'/name/'42'
        folder = dest/name/'42'
        folder.mkdir(parents=True,exist_ok=True)
        history = pd.read_csv(source/'history.csv')
        expected = 4 if name=='fusion' else 12
        if history.epoch.tolist()!=list(range(1,expected+1)):
            raise ValueError(f'Expected {expected} epochs for {name}')
        shutil.copyfile(source/'history.csv',folder/'history.csv')
        if name!='fusion':
            for file in (root/'results/real/main'/name/'42').iterdir():
                if file.suffix in ['.csv','.json']:
                    shutil.copyfile(file,folder/file.name)
    t.seed_all(42)
    ck = torch.load(root/'checkpoints/real/main/fusion/42/best.pt',map_location='cpu',weights_only=True)
    if ck['config_id']!=ident or ck['epoch']!=3:
        raise ValueError('Checkpoint, dataset and configuration must match the epoch 4 run')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = t.FieldModel('fusion',dict(cfg['training'],pretrained=False))
    model.load_state_dict(ck['model'],strict=True)
    del ck
    model.to(device).eval()
    def fields(split,c=None):
        return t.Fields(manifest,split,cfg['training']['image_size'],cfg['data']['field_padding'],c)
    out = dest/'fusion/42'
    val,_,_ = t.evaluate_set(model,device,fields('val'),cfg)
    (out/'validation.json').write_text(json.dumps(val,indent=2))
    for c in 'BA':
        heat = out/f'heatmaps_{c}'
        heat.mkdir(exist_ok=True)
        r,docs,items = t.evaluate_set(model,device,fields('test',c),cfg,val['field_threshold'],val['pixel_threshold'],heat)
        assert len(docs)==2304 and len(items)==2592
        r.update(model='fusion',seed=42,condition=c,mode='real',variant='main',trained_epochs=4)
        for kind,records in [('documents',docs),('fields',items)]:
            df=pd.DataFrame(records)
            cols=['id','source_id','label','quality']+(['type'] if kind=='fields' else [])
            for other in ['swin','clip']:
                ref=pd.read_csv(dest/other/'42'/f'{kind}_{c}.csv')
                assert sorted(map(tuple,df[cols].astype(str).values))==sorted(map(tuple,ref[cols].astype(str).values))
            df.to_csv(out/f'{kind}_{c}.csv',index=False)
        (out/f'test_{c}.json').write_text(json.dumps(r,indent=2))
    reporting.export(work,'real')
    print(shutil.make_archive(str(work/'replay_seed42'),'zip',work/'results'))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    evaluate(parser.parse_args().root.resolve())
