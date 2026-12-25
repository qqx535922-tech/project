"""Create a command manifest for all paper experiments; does not execute commands."""
import argparse,shlex,sys
from pathlib import Path
from config import DATASETS,SEEDS

def main():
    p=argparse.ArgumentParser();p.add_argument("--device",default="cuda");p.add_argument("--out",type=Path,default=Path("experiment_commands.txt"));a=p.parse_args()
    lines=["# Run only after preparing raw data, graph and map-matched split.", "# MIA reports are private evaluation artifacts."]
    def cmd(*args):lines.append(shlex.join([sys.executable,*map(str,args)]))
    for ds in DATASETS:
        for variant in ("full","no_gat","no_attention"):
            for ep in ([None,.5,1.] if variant=="full" else [.5,1.]):
                outputs=[]
                for seed in SEEDS:
                    root=Path("runs")/ds/variant/("non_dp" if ep is None else str(ep))/str(seed)
                    args=["3_train.py","--dataset",ds,"--variant",variant,"--seed",seed,"--device",a.device,"--out",root]
                    if ep is not None:args+=["--epsilon",ep]
                    cmd(*args)
                    ev=["4_evaluate.py","--dataset",ds,"--checkpoint",root/"generator.pt","--out",root/"eval","--seed",seed,"--device",a.device]
                    if variant=="full":ev+=["--mia"]
                    cmd(*ev);outputs.append(root/"eval"/"metrics.json")
                cmd("6_summarize.py",*outputs,"--out",root.parent/"summary.json")
        root=Path("runs")/ds/"full"/"0.5"
        cmd("5_sensitivity.py","--dataset",ds,"--checkpoint",*[root/str(s)/"generator.pt" for s in SEEDS],"--out",root/"sensitivity.json","--device",a.device)
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text("\n".join(lines)+"\n",encoding="utf-8")
if __name__=="__main__":main()
