"""Reproduction driver. Default: print exact plan; --execute explicitly runs it."""
import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from config import DATA, DATASETS, ROOT, SEEDS, PRIVACY_BUDGETS

def plan(datasets, stages, runs, device, raw_root):
    tasks=[]
    def add(name,*args): tasks.append({"task":name,"argv":[sys.executable,str(ROOT/args[0]),*map(str,args[1:])]})
    for ds in datasets:
        if "prepare" in stages:
            add(f"{ds}:preprocess","1_preprocess.py","--dataset",ds,"--raw",raw_root/ds)
            add(f"{ds}:road","road_graph.py","--dataset",ds)
            add(f"{ds}:match","2_map_matching.py","--dataset",ds)
        for variant in ("full","no_gat","no_attention"):
            for budget in ((None,*PRIVACY_BUDGETS) if variant=="full" else PRIVACY_BUDGETS):
                group=runs/ds/variant/("non_dp" if budget is None else str(budget))
                metrics=[]
                for seed in SEEDS:
                    root=group/str(seed); job=f"{ds}:{variant}:{budget}:{seed}"
                    if "train" in stages:
                        opts=["3_train.py","--dataset",ds,"--variant",variant,"--seed",seed,"--device",device,"--out",root]
                        if budget is not None: opts += ["--epsilon",budget]
                        add(job+":train",*opts)
                    if "evaluate" in stages:
                        opts=["4_evaluate.py","--dataset",ds,"--checkpoint",root/"generator.pt","--out",root/"eval","--seed",seed,"--device",device]
                        if variant=="full": opts+=["--mia"]
                        add(job+":evaluate",*opts)
                    metrics.append(root/"eval"/"metrics.json")
                if "evaluate" in stages:
                    add(f"{ds}:{variant}:{budget}:summary","6_summarize.py",*metrics,"--out",group/"summary.json")
        if "sensitivity" in stages:
            root=runs/ds/"full"/"0.5"
            add(f"{ds}:sensitivity","5_sensitivity.py","--dataset",ds,"--checkpoint",*[root/str(s)/"generator.pt" for s in SEEDS],"--out",root/"sensitivity.json","--device",device)
    if "report" in stages: add("report","report.py","--runs",runs,"--out",runs/"report","--datasets",*datasets)
    return tasks

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets",nargs="+",choices=DATASETS,default=list(DATASETS))
    p.add_argument("--stages",nargs="+",choices=["prepare","train","evaluate","sensitivity","report"],default=["prepare","train","evaluate","sensitivity","report"])
    p.add_argument("--runs",type=Path,default=ROOT/"runs")
    p.add_argument("--raw-root",type=Path,default=DATA/"raw")
    p.add_argument("--device",default="cuda");p.add_argument("--execute",action="store_true")
    a=p.parse_args();runs=a.runs.resolve(); tasks=plan(a.datasets,a.stages,runs,a.device,a.raw_root.resolve())
    if not a.execute:
        for t in tasks: print(shlex.join(t["argv"]))
        print(f"Planned {len(tasks)} stages. Add --execute to start.")
        return
    # The manifest and stage logs are internal lab artifacts, not DP releases.
    logdir=runs/"orchestration";logdir.mkdir(parents=True,exist_ok=True)
    session=time.strftime("%Y%m%d-%H%M%S")+f"-{os.getpid()}"
    manifest=logdir/f"{session}.json"
    state={"session":session,"tasks":[dict(t,status="queued") for t in tasks]}
    def save(): manifest.write_text(json.dumps(state,indent=2),encoding="utf-8")
    save()
    for i,t in enumerate(state["tasks"]):
        log=logdir/f"{session}-{i:03d}.log";t.update(status="running",log=str(log));save()
        start=time.monotonic()
        try:
            # Refuse silent overwrite of an existing trained run.
            if t["task"].endswith(":train"):
                out=Path(t["argv"][t["argv"].index("--out")+1])
                if out.exists() and any(out.iterdir()): raise FileExistsError(f"Use fresh --runs or omit train: {out}")
            with log.open("w",encoding="utf-8") as f:
                subprocess.run(t["argv"],cwd=ROOT,check=True,stdout=f,stderr=subprocess.STDOUT)
            t["status"]="completed"
        except BaseException as e:
            t.update(status="failed",error=str(e));raise
        finally:
            t["seconds"]=time.monotonic()-start;save()
        print(f"Completed {t['task']}",flush=True)
if __name__=="__main__":main()
