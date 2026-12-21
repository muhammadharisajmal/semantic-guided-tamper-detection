import argparse
import copy
from pathlib import Path
from tamper_detection.data import load_config,generate,validate_manifest

def main():
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=["generate","audit","train","report","loss_ablation"])
    p.add_argument("--root",required=True);p.add_argument("--config",default="configs/config.yaml")
    p.add_argument("--mode",choices=["real","mock"])
    p.add_argument("--model",choices=["swin","clip","fusion"])
    p.add_argument("--seed",type=int);p.add_argument("--mock-count",type=int,default=60)
    a=p.parse_args();root=Path(a.root);cfg=load_config(a.config)
    if a.mode:cfg["data"]["mode"]=a.mode
    manifest=root/"data"/"processed"/cfg["data"]["mode"]/"manifest.jsonl"
    if a.command=="generate":generate(root,cfg,a.mock_count)
    elif a.command=="audit":print(validate_manifest(manifest))
    elif a.command=="report":
        from tamper_detection.reporting import export
        export(root,cfg["data"]["mode"])
    else:
        from tamper_detection.training import experiment
        if not manifest.exists():raise FileNotFoundError("Run generate first.")
        if a.command=="loss_ablation":
            c=copy.deepcopy(cfg);c["training"]["focal"]=0
            for seed in ([a.seed] if a.seed is not None else c["training"]["seeds"]):
                experiment(root,manifest,c,"fusion",seed,"no_focal")
        else:
            for model in ([a.model] if a.model else cfg["training"]["models"]):
                for seed in ([a.seed] if a.seed is not None else cfg["training"]["seeds"]):
                    experiment(root,manifest,cfg,model,seed)
if __name__=="__main__":main()
