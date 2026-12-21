"""Human-review demo: EasyOCR proposals, model scores, projected heatmap.
OCR proposes candidates; ground truth is not used by this inference function.
"""
import re
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from .training import letterbox,compose_heatmap,torch_load
from .models import FieldModel
from .data import padded_box

def proposals(image,reader):
    found=[]
    for points,text,confidence in reader.readtext(np.asarray(image),detail=1,paragraph=False):
        stripped=text.strip()
        if re.search(r"\d{1,4}[-./]\d{1,2}[-./]\d{1,4}",stripped):type_name="date"
        elif re.search(r"\d",stripped) and re.search(r"[\d.,]",stripped):type_name="amount"
        else:continue
        xs=[p[0] for p in points];ys=[p[1] for p in points]
        box=[int(min(xs)),int(min(ys)),int(max(xs))+1,int(max(ys))+1]
        box=padded_box(box,image.size,0)
        if box:found.append({"type":type_name,"box":box,"ocr_text":text,"ocr_confidence":float(confidence)})
    return found

def screen(image_path,checkpoint,cfg,field_threshold,kind="fusion",reader=None):
    import easyocr
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image=Image.open(image_path).convert("RGB")
    if reader is None:reader=easyocr.Reader(["en"],gpu=device.type=="cuda")
    fields=proposals(image,reader)
    model=FieldModel(kind,cfg["training"]).to(device)
    model.load_state_dict(torch_load(Path(checkpoint),device)["model"])
    model.eval();items=[]
    with torch.inference_mode():
        for f in fields:
            box=padded_box(f["box"],image.size,cfg["data"]["field_padding"])
            x,_,inner=letterbox(image.crop(box),Image.new("L",(box[2]-box[0],box[3]-box[1])),cfg["training"]["image_size"])
            mask,score=model(torch.tensor(x,dtype=torch.float32)[None].to(device),
                             torch.tensor([0 if f["type"]=="amount" else 1],device=device))
            f["score"]=float(torch.sigmoid(score)[0]);f["flag"]=f["score"]>=field_threshold
            item={"box":box,"inner":inner}
            if mask is not None:item["pred"]=torch.sigmoid(mask)[0].cpu().numpy()
            items.append(item)
    heat=compose_heatmap(image.size,items) if kind!="clip" else None
    return {"status":"review candidates" if fields else "no OCR candidates; inconclusive",
            "document_score":max((x["score"] for x in fields),default=None),
            "fields":fields,"heatmap":heat}
