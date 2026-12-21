"""Three comparable field-crop models. CLIP is frozen in B2 and fusion."""
import torch
from torch import nn
import torch.nn.functional as F
import timm
from transformers import CLIPModel, CLIPTokenizer

def conv(cin,cout,k=3):
    return nn.Sequential(nn.Conv2d(cin,cout,k,padding=k//2,bias=False),
                         nn.GroupNorm(8,cout),nn.ReLU(inplace=True))

def up(x,shape):
    return F.interpolate(x,size=shape,mode="bilinear",align_corners=False)

class UPerHead(nn.Module):
    """UPerNet-style pyramid pooling and feature pyramid neck."""
    def __init__(self,channels,width):
        super().__init__()
        self.pool=nn.ModuleList([nn.Sequential(nn.AdaptiveAvgPool2d(s),conv(channels[-1],width,1))
                                 for s in (1,2,3,6)])
        self.ppm=conv(channels[-1]+4*width,width)
        self.laterals=nn.ModuleList([conv(c,width,1) for c in channels[:-1]])
        self.smooth=nn.ModuleList([conv(width,width) for _ in channels[:-1]])
        self.fuse=conv(4*width,width)
    def forward(self,fs):
        top=fs[-1]
        p=self.ppm(torch.cat([top]+[up(m(top),top.shape[-2:]) for m in self.pool],1))
        levels=[p]
        for i in reversed(range(3)):
            p=self.laterals[i](fs[i])+up(p,fs[i].shape[-2:])
            levels.append(self.smooth[i](p))
        shape=levels[-1].shape[-2:]
        return self.fuse(torch.cat([up(x,shape) for x in levels],1))

class FrozenCLIP(nn.Module):
    def __init__(self,name):
        super().__init__()
        self.clip=CLIPModel.from_pretrained(name)
        self.clip.requires_grad_(False);self.clip.eval()
        self.dim=self.clip.config.projection_dim
        tokenizer=CLIPTokenizer.from_pretrained(name)
        prompts=[f"a photo of an {state} {ft} field on a receipt"
                 for ft in ("amount","date") for state in ("authentic","altered")]
        with torch.no_grad():
            tokens=tokenizer(prompts,padding=True,return_tensors="pt")
            text=self.clip.get_text_features(**tokens)
        self.register_buffer("prompts",F.normalize(text.float(),dim=-1).reshape(2,2,-1))
        self.register_buffer("mean",torch.tensor([.48145466,.4578275,.40821073])[None,:,None,None])
        self.register_buffer("std",torch.tensor([.26862954,.26130258,.27577711])[None,:,None,None])
    def train(self,mode=True):
        super().train(False)
        return self
    @torch.no_grad()
    def forward(self,x,types):
        x=up(x,(224,224))
        visual=F.normalize(self.clip.get_image_features(pixel_values=(x-self.mean)/self.std).float(),dim=-1)
        text=self.prompts[types]
        similarity=torch.einsum("bd,bkd->bk",visual,text)
        return visual,text,similarity

class FieldModel(nn.Module):
    def __init__(self,kind,cfg):
        super().__init__()
        self.kind=kind
        width=cfg["width"]
        if kind in ("clip","fusion"):
            self.semantic=FrozenCLIP(cfg["clip_name"])
            dim=self.semantic.dim
        if kind=="clip":
            self.classifier=nn.Sequential(nn.Linear(dim+2,width),nn.ReLU(),nn.Dropout(.1),nn.Linear(width,1))
        else:
            self.backbone=timm.create_model(cfg["swin_name"],pretrained=cfg["pretrained"],
                                            features_only=True,out_indices=(0,1,2,3),
                                            img_size=cfg["image_size"])
            self.channels=self.backbone.feature_info.channels()
            self.decoder=UPerHead(self.channels,width)
            self.mask=nn.Conv2d(width,1,1)
            self.score=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(width,1))
            self.register_buffer("rgb_mean",torch.tensor([.485,.456,.406])[None,:,None,None])
            self.register_buffer("rgb_std",torch.tensor([.229,.224,.225])[None,:,None,None])
            if kind=="fusion":
                self.context=nn.Linear(dim,width)
                self.condition=nn.Linear(dim*2+1,width)
                self.attn=nn.MultiheadAttention(width,num_heads=4,batch_first=True)
                self.norm=nn.LayerNorm(width)
    def forward(self,x,types):
        if self.kind=="clip":
            visual,text,sim=self.semantic(x,types)
            return None,self.classifier(torch.cat([visual,sim],-1)).squeeze(1)
        features=self.backbone((x-self.rgb_mean)/self.rgb_std)
        fs=[]
        for f,c in zip(features,self.channels):
            if f.shape[1]!=c and f.shape[-1]==c: f=f.permute(0,3,1,2).contiguous()
            if f.shape[1]!=c: raise RuntimeError(f"Unexpected feature shape {f.shape} for {c}")
            fs.append(f)
        z=self.decoder(fs)
        if self.kind=="fusion":
            visual,text,sim=self.semantic(x,types)
            img=visual[:,None,:].expand(-1,2,-1)
            tokens=torch.cat([self.context(visual)[:,None,:],
                              self.condition(torch.cat([img,text,sim[:,:,None]],-1))],dim=1)
            b,c,h,w=z.shape
            query=z.flatten(2).transpose(1,2)
            enhanced,_=self.attn(query,tokens,tokens,need_weights=False)
            z=self.norm(query+enhanced).transpose(1,2).reshape(b,c,h,w)
        return up(self.mask(z),x.shape[-2:]).squeeze(1),self.score(z).squeeze(1)

def criterion(mask_logits,field_logits,target,label,cfg):
    field=F.binary_cross_entropy_with_logits(field_logits,label)
    if mask_logits is None:return field
    bce_map=F.binary_cross_entropy_with_logits(mask_logits,target,reduction="none")
    p=torch.sigmoid(mask_logits)
    dims=(1,2)
    dice=1-((2*(p*target).sum(dims)+1)/(p.sum(dims)+target.sum(dims)+1)).mean()
    pt=torch.where(target>0.5,p,1-p)
    focal=((1-pt).pow(cfg["focal_gamma"])*bce_map).mean()
    return cfg["bce"]*bce_map.mean()+cfg["dice"]*dice+cfg["focal"]*focal+cfg["field_weight"]*field
