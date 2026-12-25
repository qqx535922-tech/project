"""Build paper-aligned CSV tables and plots only from measured run summaries."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import DATASETS,SEEDS
from utils import read_json,write_csv,write_json

LABEL={"tdrive":"T-Drive","geolife":"GeoLife-GPS","porto":"Porto-GPS",
       "full":"GNN-TrajGAN","no_gat":"w/o GAT","no_attention":"w/o Attention"}
DP=("LGAN-DP","DP-TrajGAN","RNC-DP","full")
NON=("LSTM-TrajGAN","ST-TrajGAN","Diff-RNTraj","full")
METRICS=("HD_km","Segment_JSD","Length_JSD","MI","MIA_AUC","ITR_percent","generation_success")
def key(ds,method,ep): return (ds,method,ep)

def discover(root):
    rows={}
    for path in root.rglob("summary.json"):
        # Never load reports or arbitrary paper-reference tables as measured results.
        s=read_json(path);m=s.get("model",{})
        if not all(k in m for k in ("dataset","variant","target_epsilon","graph_id")) or s.get("runs")!=3: continue
        k=key(m["dataset"],m["variant"],m["target_epsilon"])
        if k in rows: raise ValueError(f"Duplicate summary: {k}")
        rows[k]=s
    return rows

def bars(rows,datasets,methods,ep,metric,path,title):
    if not any(metric in rows.get(key(ds,m,ep),{}) for ds in datasets for m in methods): return False
    fig,ax=plt.subplots(figsize=(max(7,2.2*len(datasets)),4.4))
    x=np.arange(len(datasets));w=.8/len(methods)
    for i,m in enumerate(methods):
        values=[rows.get(key(ds,m,ep),{}).get(metric) for ds in datasets]
        heights=[v["mean"] if v else np.nan for v in values]
        errors=[v["sample_sd"] if v else 0. for v in values]
        pos=x+(i-(len(methods)-1)/2)*w
        ax.bar(pos,heights,w*.92,yerr=errors,capsize=3,label=LABEL.get(m,m))
    ax.set_xticks(x,[LABEL[d] for d in datasets]);ax.set_ylabel("HD (km)" if metric=="HD_km" else metric)
    ax.set_title(title+" — measured runs");ax.legend(fontsize=8);ax.grid(axis="y",alpha=.2)
    fig.tight_layout();fig.savefig(path,dpi=220);plt.close(fig);return True

def main():
    p=argparse.ArgumentParser();p.add_argument("--runs",type=Path,default=Path("runs"));p.add_argument("--out",required=True,type=Path)
    p.add_argument("--datasets",nargs="+",choices=DATASETS,default=list(DATASETS));a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);rows=discover(a.runs);inventory=[]
    for ds in a.datasets:
        for ep,methods in ((.5,DP+("no_gat","no_attention")),(1.,DP+("no_gat","no_attention")),(None,NON)):
            for m in methods:
                s=rows.get(key(ds,m,ep))
                inventory.append({"dataset":ds,"method":m,"epsilon":ep if ep is not None else "non_dp",
                    "status":"available" if s else "not_available","runs":3 if s else 0})
    write_csv(a.out/"inventory.csv",inventory)
    tables=[]
    for name,ep,methods in (("table_V",.5,DP),("table_VI",1.,DP),("table_VII",None,NON)):
        table=[]
        for ds in a.datasets:
            for m in methods:
                s=rows.get(key(ds,m,ep),{})
                r={"dataset":LABEL[ds],"method":LABEL.get(m,m),"status":"measured" if s else "not_available"}
                for metric in METRICS[:3]:
                    for field in ("mean","sample_sd"):
                        r[f"{metric}_{field}"]=s.get(metric,{}).get(field)
                table.append(r)
        write_csv(a.out/f"{name}.csv",table);tables.append(name)
    auc=[]
    for ds in a.datasets:
        for ep in (None,1.,.5):
            v=rows.get(key(ds,"full",ep),{}).get("MIA_AUC",{})
            auc.append({"dataset":LABEL[ds],"epsilon":ep if ep is not None else "non_dp","mean":v.get("mean"),"sample_sd":v.get("sample_sd")})
    write_csv(a.out/"table_VIII.csv",auc)
    ablation=[]
    for m in ("no_gat","no_attention","full"):
        r={"method":LABEL[m],"datasets":len(a.datasets)}
        for metric in METRICS[:3]:
            vals=[rows.get(key(ds,m,.5),{}).get(metric) for ds in a.datasets]
            r[metric]=float(np.mean([v["mean"] for v in vals])) if all(vals) else None
        ablation.append(r)
    write_csv(a.out/"table_IX.csv",ablation)
    sensitivity=[]
    for ds in a.datasets:
        f=a.runs/ds/"full"/"0.5"/"sensitivity.json"
        if f.exists(): sensitivity.extend({"dataset":LABEL[ds],**{k:v for k,v in r.items() if k!="runs"}} for r in read_json(f))
    write_csv(a.out/"table_X.csv",sensitivity, ["dataset","GPS_setting","MSR_percent","Mapped_HD_km","ON_ITR","OFF_ITR","ON_HD","OFF_HD"])
    figures=[]
    for name,ep,methods,metric,title in [
        ("fig2a",.5,DP,"HD_km","Epsilon = 0.5"),("fig2b",1.,DP,"HD_km","Epsilon = 1.0"),("fig2c",None,NON,"HD_km","Non-DP"),
        ("fig3a",.5,DP,"MI","MI, epsilon = 0.5"),("fig3b",1.,DP,"MI","MI, epsilon = 1.0"),
        ("fig4a",.5,("full","no_gat","no_attention"),"HD_km","Ablation, epsilon = 0.5"),
        ("fig4b",1.,("full","no_gat","no_attention"),"HD_km","Ablation, epsilon = 1.0")]:
        if bars(rows,a.datasets,methods,ep,metric,a.out/f"{name}.png",title):figures.append(name)
    write_json(a.out/"report_manifest.json",{"summary_groups":len(rows),"figures":figures,"note":"Only completed three-seed summaries used; unavailable values remain blank."})
if __name__=="__main__":main()
