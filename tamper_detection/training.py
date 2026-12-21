import csv
import json
import random
from collections import defaultdict
from pathlib import Path
import os
import numpy as np
from PIL import Image
from tqdm.auto import tqdm
import torch
from torch.utils.data import Dataset, DataLoader
from .data import read_manifest,padded_box
from .models import FieldModel,criterion
from .metrics import PixelHistogram,classification,best_threshold

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False

def letterbox(image,mask,size):
    scale=size/max(image.size)
    w,h=[max(1,round(v*scale)) for v in image.size]
    x,y=(size-w)//2,(size-h)//2
    im=Image.new("RGB",(size,size),(255,255,255))
    im.paste(image.resize((w,h),Image.Resampling.BILINEAR),(x,y))
    m=Image.new("L",(size,size));m.paste(mask.resize((w,h),Image.Resampling.NEAREST),(x,y))
    return np.array(im).transpose(2,0,1).copy()/255.,(np.array(m)>0).astype(np.float32),[x,y,x+w,y+h]

class Fields(Dataset):
    def __init__(self,manifest,split,size,padding,condition=None,quality=None):
        self.base=Path(manifest).parent;self.size=size;self.padding=padding
        self.rows=[r for r in read_manifest(manifest) if r["split"]==split and
                   (condition is None or r["condition"]==condition) and
                   (quality is None or r["quality"]==quality)]
        self.items=[(ri,fi) for ri,r in enumerate(self.rows) for fi in range(len(r["fields"]))]
    def __len__(self):return len(self.items)
    def __getitem__(self,index):
        ri,fi=self.items[index];r=self.rows[ri];f=r["fields"][fi]
        with Image.open(self.base/r["image"]) as obj:im=obj.convert("RGB")
        with Image.open(self.base/r["mask"]) as obj:m=obj.convert("L")
        box=padded_box(f["box"],im.size,self.padding)
        label=float(np.asarray(m.crop(f["box"])).any())
        x,target,inner=letterbox(im.crop(box),m.crop(box),self.size)
        return {"x":torch.from_numpy(x).float(),"mask":torch.from_numpy(target),
                "label":torch.tensor(label),"type":torch.tensor(0 if f["type"]=="amount" else 1),
                "row":ri,"field":fi,"box":torch.tensor(box),"inner":torch.tensor(inner)}
def loader(ds,cfg,shuffle=False,seed=42):
    g=torch.Generator().manual_seed(seed)
    return DataLoader(ds,batch_size=cfg["batch_size"],shuffle=shuffle,
                      num_workers=cfg["workers"],generator=g,pin_memory=torch.cuda.is_available())

def torch_load(path,device):
    return torch.load(path,map_location=device,weights_only=False)

def save_atomic(obj,path):
    tmp=path.with_suffix(".tmp");torch.save(obj,tmp);os.replace(tmp,path)

def config_identity(cfg):
    import hashlib
    return hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()[:12]

def train_one(root,manifest,cfg,kind,seed,variant="main"):
    root=Path(root);tc=cfg["training"];seed_all(seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path=root/"checkpoints"/cfg["data"]["mode"]/variant/kind/str(seed)
    path.mkdir(parents=True,exist_ok=True)
    model=FieldModel(kind,tc).to(device)
    main=[];backbone=[]
    for name,p in model.named_parameters():
        if p.requires_grad:(backbone if name.startswith("backbone.") else main).append(p)
    groups=[{"params":main,"lr":tc["learning_rate"]}]
    if backbone:groups.append({"params":backbone,"lr":tc["backbone_lr"]})
    opt=torch.optim.AdamW(groups,weight_decay=tc["weight_decay"])
    amp=tc["mixed_precision"] and device.type=="cuda"
    scaler=torch.amp.GradScaler("cuda",enabled=amp)
    train=Fields(manifest,"train",tc["image_size"],cfg["data"]["field_padding"])
    val=Fields(manifest,"val",tc["image_size"],cfg["data"]["field_padding"])
    if not train or not val:raise ValueError("Empty train/validation fields")
    last=path/"last.pt";best=path/"best.pt"
    start,best_loss,history=0,float("inf"),[]
    import hashlib
    identity=config_identity(cfg)+"_"+hashlib.sha256(Path(manifest).read_bytes()).hexdigest()[:12]
    if last.exists():
        ck=torch_load(last,device)
        if ck["config_id"]!=identity:raise ValueError("Checkpoint configuration changed; use another variant name")
        model.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"]);scaler.load_state_dict(ck["scaler"])
        start=ck["epoch"]+1;best_loss=ck["best_loss"];history=ck["history"]
        random.setstate(ck["python_rng"]);np.random.set_state(ck["numpy_rng"]);torch.set_rng_state(ck["torch_rng"].cpu())
        if device.type=="cuda" and ck["cuda_rng"] is not None:torch.cuda.set_rng_state_all([x.cpu() for x in ck["cuda_rng"]])
        print("Resuming",kind,seed,"from epoch",start)
    for epoch in range(start,tc["epochs"]):
        totals={}
        for phase,ds in (("train",train),("val",val)):
            training=phase=="train";model.train(training)
            dl=loader(ds,tc,training,seed+epoch)
            opt.zero_grad(set_to_none=True)
            losses=[];n_sum=0;loss_sum=0
            for i,b in enumerate(tqdm(dl,desc=f"{kind} {seed} {phase} {epoch+1}",leave=False)):
                x,y,label,typ=(b[k].to(device) for k in ("x","mask","label","type"))
                with torch.set_grad_enabled(training),torch.autocast(device_type=device.type,enabled=amp):
                    mask,score=model(x,typ);loss=criterion(mask,score,y,label,tc)
                if training:
                    # Correct scaling for a final incomplete accumulation group.
                    group_start=(i//tc["accumulate"])*tc["accumulate"]
                    group_size=min(tc["accumulate"],len(dl)-group_start)
                    scaler.scale(loss/group_size).backward()
                    if (i+1)%tc["accumulate"]==0 or i+1==len(dl):
                        scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                        scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True)
                loss_sum+=float(loss.detach())*len(x);n_sum+=len(x)
            totals[phase]=loss_sum/n_sum
        history.append({"epoch":epoch+1,"train_loss":totals["train"],"validation_loss":totals["val"]})
        improved=totals["val"]<best_loss
        if improved:best_loss=totals["val"]
        ck={"model":model.state_dict(),"optimizer":opt.state_dict(),"scaler":scaler.state_dict(),
            "epoch":epoch,"best_loss":best_loss,"history":history,"config_id":identity,
            "python_rng":random.getstate(),"numpy_rng":np.random.get_state(),
            "torch_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all() if device.type=="cuda" else None}
        if improved:save_atomic({"model":model.state_dict(),"epoch":epoch,"config_id":identity},best)
        save_atomic(ck,last)
        with open(path/"history.csv","w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=history[0]);writer.writeheader();writer.writerows(history)
        print(kind,seed,history[-1])
    if not best.exists():raise RuntimeError("No best checkpoint")
    model.load_state_dict(torch_load(best,device)["model"]);return model.eval(),device

def infer_fields(model,device,ds,cfg):
    results=defaultdict(list)
    with torch.inference_mode():
        for batch in tqdm(loader(ds,cfg["training"]),desc="Predict fields",leave=False):
            mask,score=model(batch["x"].to(device),batch["type"].to(device))
            score=torch.sigmoid(score).cpu().numpy()
            pred=None if mask is None else torch.sigmoid(mask).cpu().numpy()
            for i,r in enumerate(batch["row"].tolist()):
                item={"index":int(batch["field"][i]),"score":float(score[i]),"label":int(batch["label"][i]),
                      "box":batch["box"][i].tolist(),"inner":batch["inner"][i].tolist()}
                if pred is not None:item["pred"]=pred[i]
                results[r].append(item)
    return results

def compose_heatmap(size,items):
    heat=np.zeros((size[1],size[0]),np.float32)
    for item in items:
        if "pred" not in item:continue
        x0,y0,x1,y1=item["box"];a,b,c,d=item["inner"]
        patch=Image.fromarray(item["pred"][b:d,a:c].astype(np.float32))
        patch=np.asarray(patch.resize((x1-x0,y1-y0),Image.Resampling.BILINEAR))
        heat[y0:y1,x0:x1]=np.maximum(heat[y0:y1,x0:x1],patch)
    return heat

def evaluate_set(model,device,ds,cfg,field_t=None,pixel_t=None,save_dir=None):
    predictions=infer_fields(model,device,ds,cfg)
    pixel=PixelHistogram(cfg["evaluation"]["histogram_bins"])
    has_mask=model.kind!="clip"
    docs=[];fields=[];heatmaps=[]
    groups=defaultdict(lambda:PixelHistogram(cfg["evaluation"]["histogram_bins"]))
    example_count=0
    for ri,row in enumerate(ds.rows):
        items=predictions.get(ri,[])
        docs.append({"id":row["id"],"source_id":row["source_id"],"label":row["label"],
                     "score":max([i["score"] for i in items],default=0.),"dataset":row["dataset"],
                     "quality":row["quality"],"area_percent":row["area_percent"],"field_type":row["field_type"]})
        for i in items:
            fields.append({"id":row["id"],"source_id":row["source_id"],"type":row["fields"][i["index"]]["type"],
                           "label":i["label"],"score":i["score"],"quality":row["quality"],"dataset":row["dataset"]})
        if has_mask:
            with Image.open(ds.base/row["mask"]) as m:target=np.asarray(m.convert("L"))>0
            heat=compose_heatmap((target.shape[1],target.shape[0]),items)
            pixel.add(target,heat)
            groups[f"jpeg_{row['quality']}"].add(target,heat)
            groups[f"dataset_{row['dataset']}"].add(target,heat)
            if row["label"]:
                limits=cfg["evaluation"]["size_bins_percent"]
                bucket=int(np.searchsorted(limits,row["area_percent"],side="right"))
                groups[f"size_bin_{bucket}"].add(target,heat)
            if save_dir and example_count<cfg["evaluation"]["heatmaps"]:
                wrong=(docs[-1]["score"]>=field_t)!=bool(row["label"])
                if wrong or (row["label"] and example_count<3):
                    import matplotlib.pyplot as plt
                    with Image.open(ds.base/row["image"]) as im:img=im.convert("RGB")
                    fig,ax=plt.subplots(1,3,figsize=(10,5))
                    ax[0].imshow(img);ax[0].set_title("Research sample")
                    ax[1].imshow(target,cmap="gray");ax[1].set_title("Reference mask")
                    ax[2].imshow(img);ax[2].imshow(heat,cmap="magma",alpha=.6,vmin=0,vmax=1)
                    ax[2].set_title("Predicted probability")
                    for a in ax:a.axis("off")
                    fig.tight_layout();fig.savefig(save_dir/f"{row['id']}.png",dpi=120);plt.close(fig);example_count+=1
    function=lambda arr,t:classification([x["label"] for x in arr],[x["score"] for x in arr],t)
    if field_t is None:field_t=best_threshold(lambda t:function(fields,t),cfg["evaluation"]["threshold_grid"])
    if pixel_t is None and has_mask:pixel_t=best_threshold(pixel.metrics,cfg["evaluation"]["threshold_grid"])
    report={"field_threshold":field_t,"pixel_threshold":pixel_t,
            "field":function(fields,field_t),"document":function(docs,field_t),
            "pixel":pixel.metrics(pixel_t) if has_mask else None,
            "field_by_type":{k:function([x for x in fields if x["type"]==k],field_t) for k in ("amount","date")},
            "pixel_groups":{k:v.metrics(pixel_t) for k,v in groups.items()} if has_mask else {},
            "document_by_quality":{str(q):function([x for x in docs if x["quality"]==q],field_t) for q in sorted({x["quality"] for x in docs})}}
    return report,docs,fields

def experiment(root,manifest,cfg,kind,seed,variant="main"):
    model,device=train_one(root,manifest,cfg,kind,seed,variant)
    tc=cfg["training"]
    out=Path(root)/"results"/cfg["data"]["mode"]/variant/kind/str(seed)
    out.mkdir(parents=True,exist_ok=True)
    val=Fields(manifest,"val",tc["image_size"],cfg["data"]["field_padding"])
    v,_,_=evaluate_set(model,device,val,cfg)
    (out/"validation.json").write_text(json.dumps(v,indent=2))
    for condition in ("A","B"):
        test=Fields(manifest,"test",tc["image_size"],cfg["data"]["field_padding"],condition)
        if not test.rows:raise RuntimeError(f"No test rows condition {condition}")
        heatdir=out/f"heatmaps_{condition}";heatdir.mkdir(exist_ok=True)
        r,docs,fields=evaluate_set(model,device,test,cfg,v["field_threshold"],v["pixel_threshold"],heatdir)
        r.update({"model":kind,"seed":seed,"condition":condition,"mode":cfg["data"]["mode"],"variant":variant})
        (out/f"test_{condition}.json").write_text(json.dumps(r,indent=2))
        for name,items in [("documents",docs),("fields",fields)]:
            with open(out/f"{name}_{condition}.csv","w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
    del model
    if torch.cuda.is_available():torch.cuda.empty_cache()
