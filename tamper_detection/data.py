"""Dataset adapters and controlled experimental perturbations.

Only use public research datasets or fictional specimens. Generated variants
are research artifacts, not valid financial documents.
"""
import csv
import hashlib
import io
import json
import math
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import yaml

DIGITS = "0123456789"
RESAMPLE = Image.Resampling

def load_config(path):
    with open(path, encoding="utf8") as f:
        return yaml.safe_load(f)

def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "big")

def bbox_from_quad(quad, size):
    try:
        xs = [float(quad[f"x{i}"]) for i in range(1, 5)]
        ys = [float(quad[f"y{i}"]) for i in range(1, 5)]
        return clamp_box([math.floor(min(xs)), math.floor(min(ys)),
                          math.ceil(max(xs))+1, math.ceil(max(ys))+1], size)
    except (KeyError, ValueError, TypeError, OverflowError):
        return None

def clamp_box(box, size):
    w, h = size
    x0, y0, x1, y1 = map(int, box)
    x0, x1 = max(0, x0), min(w, x1)
    y0, y1 = max(0, y0), min(h, y1)
    return [x0,y0,x1,y1] if x1>x0 and y1>y0 else None

def union_box(boxes):
    return [min(b[0] for b in boxes),min(b[1] for b in boxes),
            max(b[2] for b in boxes),max(b[3] for b in boxes)]

def normalized(text):
    return re.sub(r"\s+", "", str(text)).casefold()

def cord_fields(sample):
    gt = sample["ground_truth"]
    if isinstance(gt, str): gt = json.loads(gt)
    size = sample["image"].size
    all_words, fields = [], []
    for line in gt.get("valid_line", []):
        words = []
        for word in line.get("words", []):
            box = bbox_from_quad(word.get("quad",{}), size)
            if box and word.get("text"):
                words.append({"text":str(word["text"]), "box":box})
        all_words.extend(words)
        cat = line.get("category","")
        if words and (cat == "total.total_price" or "date" in cat.lower()):
            text = " ".join(w["text"] for w in words)
            if re.search(r"\d", text):
                fields.append({"type":"amount" if cat=="total.total_price" else "date",
                               "text":text, "box":union_box([w["box"] for w in words]),
                               "words":words})
    return fields, all_words

def sroie_fields(sample):
    """Match entity text to contiguous annotated OCR lines, not OCR predictions."""
    size = sample["image"].size
    words = []
    for text, box in zip(sample["words"], sample["bboxes"]):
        if len(box)==8: box=[min(box[::2]),min(box[1::2]),max(box[::2])+1,max(box[1::2])+1]
        if len(box)!=4: continue
        box = clamp_box(box, size)
        if box and str(text).strip(): words.append({"text":str(text),"box":box})
    entities=sample["entities"]
    if isinstance(entities,str): entities=json.loads(entities)
    fields=[]
    for key,typ in [("total","amount"),("date","date")]:
        target=normalized(entities.get(key,""))
        if not target or not re.search(r"\d",target): continue
        matches=[]
        for i in range(len(words)):
            for j in range(i,min(i+4,len(words))):
                part=words[i:j+1]
                value=normalized("".join(w["text"] for w in part))
                if value==target:
                    matches.append(part)
                elif j==i and target in value:
                    # Entity embedded in a line; crop proportional substring only.
                    raw=words[i]["text"]
                    hit=re.search(re.escape(str(entities[key])),raw,re.I)
                    if hit:
                        x0,y0,x1,y1=words[i]["box"]
                        a=x0+round((x1-x0)*hit.start()/len(raw))
                        b=x0+round((x1-x0)*hit.end()/len(raw))
                        if b>a: matches.append([{"text":hit.group(),"box":[a,y0,b,y1]}])
        # Avoid ambiguous duplicate amounts; keep last match as a candidate only
        # when unique spatial matches exist; skip ambiguous cases instead.
        unique={tuple(union_box([w["box"] for w in m])):m for m in matches}
        if len(unique)==1:
            box,part=next(iter(unique.items()))
            fields.append({"type":typ,"text":" ".join(w["text"] for w in part),
                           "box":list(box),"words":part})
    return fields,words

def mock_receipts(n, font_path):
    """Fixture: fictional research-only images, visually distinct from real data."""
    font=ImageFont.truetype(font_path, 26)
    small=ImageFont.truetype(font_path, 17)
    for i in range(n):
        rng=random.Random(i)
        image=Image.new("RGB",(460,650),(246,245,239))
        draw=ImageDraw.Draw(image)
        draw.text((20,15),"RESEARCH SPECIMEN - NOT VALID",font=small,fill="black")
        draw.text((60,70),f"MOCK LAB {i:03d}",font=font,fill="black")
        annotations=[]
        for y, label, value, typ in [(160,"DATE",f"{rng.randint(10,28)}/12/2026","date"),
                                     (530,"TOTAL",f"{rng.randint(100,999)}.{rng.randint(10,99)}","amount")]:
            draw.text((35,y),label,font=font,fill="black")
            xy=(190,y)
            draw.text(xy,value,font=font,fill=(30,30,30))
            box=list(draw.textbbox(xy,value,font=font))
            w={"text":value,"box":box}
            annotations.append({"type":typ,"text":value,"box":box,"words":[w]})
        for j in range(6):
            draw.text((35,240+j*37),f"Sample item {j+1:02d}",font=small,fill="black")
        yield "mock",f"mock_{i:05d}",image,annotations,[w for f in annotations for w in f["words"]]

def real_receipts(cfg, cache):
    from datasets import load_dataset
    for dataset, hf_id, adapter in [("cord",cfg["cord"],cord_fields),
                                    ("sroie",cfg["sroie"],sroie_fields)]:
        ds=load_dataset(hf_id,cache_dir=str(cache))
        count=0
        for split in ds:
            for i,sample in enumerate(ds[split]):
                if cfg["max_sources_per_dataset"] is not None and count>=cfg["max_sources_per_dataset"]: break
                try:
                    im=sample["image"].convert("RGB")
                    fields,words=adapter(sample)
                except (KeyError,TypeError,ValueError, OSError) as e:
                    print(f"Skipping {dataset}/{split}/{i}: {e}")
                    continue
                count+=1
                yield dataset,f"{dataset}_{split}_{i:05d}",im,fields,words
            if cfg["max_sources_per_dataset"] is not None and count>=cfg["max_sources_per_dataset"]: break

def split_for(source_digest,cfg):
    r=random.Random(stable_seed(cfg["source_seed"],source_digest)).random()
    t,v,_=cfg["splits"]
    return "train" if r<t else "val" if r<t+v else "test"

def digit_box(word, index):
    x0,y0,x1,y1=word["box"]
    n=max(1,len(word["text"]))
    a=x0+round((x1-x0)*index/n)
    b=x0+round((x1-x0)*(index+1)/n)
    return [a,y0,b,y1] if b-a>=3 and y1-y0>=5 else None

def edit_field(image, field, words, method, rng, font_path):
    """Experimental local perturbation. Pixel mask is exact pre-distortion RGB difference.
    Character positions approximate from annotated word boxes, not glyph-level labels.
    """
    candidates=[(wi,j,ch,digit_box(word,j)) for wi,word in enumerate(field["words"])
                for j,ch in enumerate(word["text"]) if ch in DIGITS]
    candidates=[c for c in candidates if c[3] is not None]
    rng.shuffle(candidates)
    for wi,j,old,box in candidates:
        x0,y0,x1,y1=box; w,h=x1-x0,y1-y0
        original=np.array(image.crop(box))
        if method=="A":
            new=rng.choice([c for c in DIGITS if c!=old])
            # Controlled synthetic redraw; no claim of exact font identification.
            bg=tuple(np.percentile(original.reshape(-1,3),85,axis=0).astype(int))
            fg=tuple(np.percentile(original.reshape(-1,3),10,axis=0).astype(int))
            patch=Image.new("RGB",(w,h),bg)
            font=ImageFont.truetype(font_path,max(6,int(h*.95)))
            glyph=Image.new("L",(max(w*3,40),max(h*3,40)),0)
            d=ImageDraw.Draw(glyph)
            l,t,r,b=d.textbbox((0,0),new,font=font)
            d.text((-l+1,-t+1),new,font=font,fill=255)
            bb=glyph.getbbox()
            if bb is None: continue
            shape=glyph.crop(bb).resize((max(1,w-1),max(1,h-1)),RESAMPLE.LANCZOS)
            patch.paste(fg,(0,0),shape)
        else:
            donors=[]
            for donor in words:
                for k,ch in enumerate(donor["text"]):
                    db=digit_box(donor,k)
                    if ch in DIGITS and ch!=old and db is not None:
                        donors.append((ch,db))
            if not donors: continue
            new,db=rng.choice(donors)
            patch=image.crop(db).resize((w,h),RESAMPLE.BILINEAR)
        edited=image.copy(); edited.paste(patch,(x0,y0))
        mask=np.zeros((image.height,image.width),np.uint8)
        mask[y0:y1,x0:x1]=np.any(np.array(patch)!=original,axis=2)*255
        if not mask.any(): continue
        changed=field["words"][wi]["text"]
        replacement=changed[:j]+new+changed[j+1:]
        new_text=" ".join(replacement if k==wi else item["text"] for k,item in enumerate(field["words"]))
        return edited,Image.fromarray(mask),{"old_text":field["text"],"new_text":new_text,
                                           "field_type":field["type"],"edit_box":box,"method":method}
    return None

def transforms(image,mask,fields,max_side,quality,blur,scale=1.0):
    factor=min(1,max_side/max(image.size))*scale
    size=tuple(max(1,round(s*factor)) for s in image.size)
    fx,fy=size[0]/image.width,size[1]/image.height
    image=image.resize(size,RESAMPLE.LANCZOS)
    mask=mask.resize(size,RESAMPLE.NEAREST)
    out=[]
    for f in fields:
        x0,y0,x1,y1=f["box"]
        b=clamp_box([math.floor(x0*fx),math.floor(y0*fy),math.ceil(x1*fx),math.ceil(y1*fy)],size)
        if b: out.append({"type":f["type"],"text":f["text"],"box":b})
    if blur: image=image.filter(ImageFilter.GaussianBlur(blur))
    stream=io.BytesIO();image.save(stream,format="JPEG",quality=quality)
    stream.seek(0)
    return stream.getvalue(),mask,out

def generate(root, cfg, mock_count=40):
    cfg=cfg["data"];root=Path(root);out=root/"data"/"processed"
    out.mkdir(parents=True,exist_ok=True)
    # Separate real/test fixture directories so validation is never confused with research.
    ds_dir=out/cfg["mode"];ds_dir.mkdir(exist_ok=True)
    for d in ["images","masks"]: (ds_dir/d).mkdir(exist_ok=True)
    if cfg["mode"]=="mock": iterator=mock_receipts(mock_count,cfg["font_path"])
    else: iterator=real_receipts(cfg,root/"data"/"hf_cache")
    records=[];seen=set();stats=Counter()
    for dataset,source,image,fields,words in iterator:
        digest=hashlib.sha256(image.tobytes()+str(image.size).encode()).hexdigest()
        if digest in seen: stats["exact_duplicates_skipped"]+=1;continue
        seen.add(digest)
        if not fields: stats[f"{dataset}_no_fields"]+=1;continue
        split=split_for(digest,cfg);stats[f"{dataset}_{split}_sources"]+=1
        methods=["A","B"] if split=="test" else ["A"]
        # Every variant of a source has the same split. Test includes same-
        # method and independently held-out method B, at each JPEG quality.
        for method in methods:
            candidates=[]
            for fi,f in enumerate(fields):
                rng=random.Random(stable_seed(source,method,fi,cfg["source_seed"]))
                e=edit_field(image,f,words,method,rng,cfg["font_path"])
                if e: candidates.append((fi,e))
            if not candidates: stats[f"{dataset}_{split}_{method}_failed"]+=1;continue
            qualities=cfg["qualities"] if split=="test" else [
                random.Random(stable_seed(source,"jpeg",cfg["source_seed"])).choice(cfg["qualities"])]
            for q in qualities:
                rng=random.Random(stable_seed(source,q,cfg["source_seed"]))
                blur=0.0 if split=="test" else rng.choice(cfg["blur_sigma"])
                scale=1.0 if split=="test" else rng.choice([1.0,0.85])
                variants=[("clean",image,Image.new("L",image.size,0),
                           {"old_text":"","new_text":"","field_type":"none","method":"clean"})]
                variants += [(f"field{fi}",*item) for fi,item in candidates]
                for label,im,mask,change in variants:
                    iid=f"{source}_{method}_q{q}_{label}"
                    content,m,scaled=transforms(im,mask,fields,cfg["max_side"],int(q),blur,scale)
                    positive=int(np.count_nonzero(np.asarray(m)))
                    if label!="clean" and positive==0: stats["vanished_edits_skipped"]+=1;continue
                    ip=Path("images")/(iid+".jpg");mp=Path("masks")/(iid+".png")
                    (ds_dir/ip).write_bytes(content);m.save(ds_dir/mp)
                    records.append({"id":iid,"source_id":source,"source_digest":digest,"dataset":dataset,
                                    "split":split,"condition":method,"method":change["method"],"quality":q,
                                    "blur":blur,"scale":scale,"image":str(ip),"mask":str(mp),
                                    "fields":scaled,"field_type":change["field_type"],
                                    "old_text":change["old_text"],"new_text":change["new_text"],
                                    "positive_pixels":positive,"area_percent":100*positive/(m.width*m.height),
                                    "label":int(positive>0)})
        if len(seen)%50==0: print("Sources processed:",len(seen),"variants:",len(records))
    manifest=ds_dir/"manifest.jsonl"
    temporary=manifest.with_suffix(".tmp")
    with open(temporary,"w",encoding="utf8") as f:
        for row in records: f.write(json.dumps(row,ensure_ascii=False)+"\n")
    temporary.replace(manifest)
    audit=validate_manifest(manifest)
    summary={"mode":cfg["mode"],"sample_counts":dict(audit),"generation_counts":dict(stats)}
    (ds_dir/"audit.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
    return manifest

def read_manifest(path):
    with open(path,encoding="utf8") as f:return [json.loads(line) for line in f if line.strip()]

def validate_manifest(path):
    rows=read_manifest(path);split_sets={s:set() for s in ["train","val","test"]}
    stats=Counter()
    ids=set()
    for r in rows:
        assert r["id"] not in ids;ids.add(r["id"])
        split_sets[r["split"]].add(r["source_digest"])
        assert (r["method"] in ["A","clean"] or r["split"]=="test"),"unseen B leaked"
        assert (r["positive_pixels"]>0)==bool(r["label"])
        assert r["quality"] in [95,75,50,30]
        stats[f'{r["split"]}_{r["condition"]}_{r["field_type"]}']+=1
    assert not(split_sets["train"] & split_sets["test"] or split_sets["train"] & split_sets["val"] or split_sets["test"] & split_sets["val"])
    assert all(split_sets.values()),"empty split; increase sample count"
    for s,v in split_sets.items():stats[f"{s}_unique_sources"]=len(v)
    return stats

def padded_box(box,size,padding):
    x0,y0,x1,y1=box;dx=round((x1-x0)*padding);dy=round((y1-y0)*padding)
    return clamp_box([x0-dx,y0-dy,x1+dx,y1+dy],size)
