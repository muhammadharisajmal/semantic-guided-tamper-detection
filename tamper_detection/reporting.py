"""Export measured results only; do not manufacture missing experiments."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def collect(root,mode="real"):
    root=Path(root);base=root/"results"/mode
    runs=[]
    for p in sorted(base.glob("*/*/*/test_*.json")):
        r=json.loads(p.read_text())
        if r["mode"]!=mode:continue
        row={k:r[k] for k in ["variant","model","seed","condition","mode"]}
        for level in ["pixel","field","document"]:
            for k in ["f1","iou","auc","pr_auc","precision","recall","false_alarm_rate"]:
                row[f"{level}_{k}"]=(r[level] or {}).get(k)
        runs.append(row)
    return pd.DataFrame(runs)

def export(root,mode="real"):
    root=Path(root);out=root/"results"/mode/"summary";out.mkdir(parents=True,exist_ok=True)
    df=collect(root,mode)
    if df.empty:
        (out/"STATUS.txt").write_text("No completed experiments. No performance claims can be made.\n")
        print("No experiment results; run the Colab training cells.")
        return
    df.to_csv(out/"all_runs.csv",index=False)
    metrics=[c for c in df.columns if c.startswith(("pixel_","field_","document_"))]
    grouped=df.groupby(["variant","model","condition"])[metrics]
    mean=grouped.agg(["mean","std","count"])
    mean.to_csv(out/"ablation_mean_std_count.csv")
    print(mean.round(4).to_string())
    (out/"STATUS.txt").write_text(f"Actual completed checkpoint evaluations: {len(df)}; verify seed coverage in CSV.\n")
    records=[];field_records=[];doc_records=[]
    for p in sorted((root/"results"/mode).glob("*/*/*/test_*.json")):
        r=json.loads(p.read_text())
        meta={k:r[k] for k in ["variant","model","seed","condition"]}
        for group,value in r["pixel_groups"].items():
            records.append({**meta,"group":group,**value})
        for group,value in r["field_by_type"].items():
            field_records.append({**meta,"field_type":group,**value})
        for group,value in r["document_by_quality"].items():
            doc_records.append({**meta,"quality":int(group),**value})
    if records:
        g=pd.DataFrame(records);g.to_csv(out/"pixel_groups_all_seeds.csv",index=False)
        g.groupby(["variant","model","condition","group"])[["f1","iou","auc","pr_auc"]].agg(["mean","std","count"]).to_csv(out/"pixel_groups_summary.csv")
        j=g[(g.variant=="main")&(g.condition=="B")&g.group.str.startswith("jpeg_")].copy()
        if not j.empty:
            j["quality"]=j.group.str.replace("jpeg_","").astype(int)
            fig,ax=plt.subplots(figsize=(7,4))
            for k,part in j.groupby("model"):
                a=part.groupby("quality").f1.agg(["mean","std"])
                ax.errorbar(a.index,a["mean"],yerr=a["std"].fillna(0),marker="o",label=k)
            ax.set(xlabel="JPEG quality",ylabel="Pixel F1",ylim=(0,1),title="Unseen-method test")
            ax.legend();fig.tight_layout();fig.savefig(out/"jpeg_robustness.png",dpi=180);plt.close(fig)
    if field_records:
        a=pd.DataFrame(field_records);a.to_csv(out/"field_by_type.csv",index=False)
        a.groupby(["variant","model","condition","field_type"])[["precision","recall","f1"]].agg(["mean","std","count"]).to_csv(out/"field_by_type_summary.csv")
    if doc_records:pd.DataFrame(doc_records).to_csv(out/"document_by_quality.csv",index=False)
    mistakes=[]
    for path in sorted((root/"results"/mode).glob("*/*/*/documents_*.csv")):
        run=json.loads((path.parent/("test_"+path.stem.split("_")[-1]+".json")).read_text())
        d=pd.read_csv(path);d["prediction"]=(d.score>=run["field_threshold"]).astype(int)
        d=d[d.prediction!=d.label].copy()
        d["error"]=np.where(d.label==1,"miss","false alarm")
        for k in ["variant","model","seed","condition"]:d[k]=run[k]
        mistakes.append(d)
    if mistakes:pd.concat(mistakes,ignore_index=True).to_csv(out/"document_errors.csv",index=False)
    # This text appendix can be pasted directly into the research report.
    lines=["# Measured experiment results", f"Data mode: {mode}", "",
           "Undefined metrics are N/A; sample standard deviation is unavailable for a single seed.",
           "Pixel AUC/PR-AUC use 4096-bin histogram approximation; CLIP-only has no pixel map.",
           "", "| Model | Condition | Seeds | Pixel F1 | Pixel IoU | Pixel PR-AUC | Field F1 | Document AUC |",
           "|---|---|---:|---|---|---|---|---|"]
    for (variant,model,condition),part in df.groupby(["variant","model","condition"]):
        def fmt(column):
            values=part[column].dropna().astype(float)
            if not len(values):return "N/A"
            if len(values)==1:return f"{values.mean():.4f} (one seed)"
            return f"{values.mean():.4f} ± {values.std(ddof=1):.4f}"
        lines.append("| "+" | ".join([variant+"/"+model,condition,str(part.seed.nunique())]+
                     [fmt(k) for k in ["pixel_f1","pixel_iou","pixel_pr_auc","field_f1","document_auc"]])+" |")
    lines.extend(["","Primary research comparison: condition B (unseen editing method).",
                  "See the CSV files for JPEG quality, tampered-area buckets, field types and errors.",
                  "Do not infer superiority from an incomplete set of seeds."])
    (out/"RESULTS.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print("Saved measured result tables to",out)
