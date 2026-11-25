"""Recompute statistics from all archived episodes; no printed result fallback."""
from pathlib import Path
import argparse
import json
import numpy as np


def read_success(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as z:
        key = "episode_successes" if "episode_successes" in z else "successes"
        values = np.asarray(z[key])
    if values.ndim != 1 or not np.isin(values, [0, 1]).all():
        raise ValueError(f"Invalid per-episode flags: {path}")
    return values.astype(bool)


def statistics(repeats):
    if not repeats or any(not len(x) for x in repeats):
        raise ValueError("Empty repeat")
    rates = np.array([np.mean(x)*100 for x in repeats])
    all_values = np.concatenate(repeats)
    return {"episodes":len(all_values), "successes":int(all_values.sum()),
            "success_percent":float(all_values.mean()*100),
            "repeat_percent":rates.tolist(),
            "repeat_sd_percent":float(rates.std(ddof=1)) if len(rates)>1 else None}


def recount(root):
    root = Path(root)
    result = {"scope":"Archived per-episode flags, recomputed without importing paper-reported cells"}
    specs = {
        "pusht": (["frozen","paired","unpaired","shuffled"],
          lambda d,s,m: root/"pusht"/f"repeat_{d}"/f"{m}_seed{s}"/"pusht"/f"{m}_seed{s}.npz", 3),
        "controlled_predictor": (["frozen","wm_factual","wm_paired","policy","predictor"],
          lambda d,s,m: root/"controlled_predictor"/f"dep{d}_split{s}_{m}"/"pusht"/f"dep{d}_split{s}_{m}.npz", 3),
        "cjepa": (["frozen","doppler"],
          lambda d,s,m: root/"cjepa"/f"repeat_{d}"/f"{m}_seed0"/"pusht"/f"{m}_seed0.npz", 1),
        "outcome_source": (["frozen","imagined","executed","terminal"],
          lambda d,s,m: root/"outcome_source"/f"dep{d}_seed{s}_{m}"/"pusht"/f"dep{d}_seed{s}_{m}.npz",3),
        "pushcube_controller": (["frozen","paired","unpaired","shuffled","oracle"],
          lambda d,s,m: root/"pushcube_controller"/f"pushcube_formal_repeated_seed{d}"/f"{m}.npz",1),
        "factual_policy": (["frozen","factual"],
          lambda d,s,m: root/"factual_policy"/f"repeat_{d}"/f"{m}_seed{s}"/"pusht"/f"{m}_seed{s}.npz",3),
        "candidate_count": (["2","4","7"],
          lambda d,s,m: root/"candidate_count"/f"dep{d}_k{m}_split{s}"/"pusht"/f"dep{d}_k{m}_split{s}.npz",3),
        "larger_planner": (["larger"],
          lambda d,s,m: root/"larger_planner"/f"larger_dep{d}_seed{s}"/"pusht"/f"larger_dep{d}_seed{s}.npz",3),
    }
    for suite,(methods,path,splits) in specs.items():
        result[suite]={}
        for method in methods:
            repeats=[np.concatenate([read_success(path(d,s,method)) for s in range(splits)]) for d in range(3)]
            result[suite][method]=statistics(repeats)
    return result


def recount_controller(root, suite):
    root=Path(root)
    tasks=[("Door",root,"evaluation"),("Door_nominal",root,"nominal")] if suite=="door" else [
        (task,root/task,split) for task in ["drawer-open-v2","button-press-v2"] for split in ["shifted","nominal"]]
    result={}
    for task,base,split in tasks:
        buffers={}
        for repeat in range(3):
            directory=base/f"repeat_{repeat}"/split
            files=sorted(directory.glob("*.json"))
            if len(files)!=150:
                raise ValueError(f"Expected all 150 episode records, found {len(files)}: {directory}")
            current={}
            for file in files:
                row=json.loads(file.read_text())
                for method,values in row["methods"].items():
                    current.setdefault(method,{"success_once":[],"success_terminal":[]})
                    current[method]["success_once"].append(bool(values["success"]))
                    current[method]["success_terminal"].append(bool(values["terminal_success"]))
            for method,values in current.items():
                buffers.setdefault(method,{"success_once":[],"success_terminal":[]})
                for metric,flags in values.items():buffers[method][metric].append(np.array(flags))
        result[f"{task}/{split}"]={m:{metric:statistics(values) for metric,values in metrics.items()}
                                    for m,metrics in buffers.items()}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=Path("data/evaluation"))
    parser.add_argument("--assets",type=Path,default=None)
    parser.add_argument("--output",type=Path,default=Path("outputs/recount.json"))
    args=parser.parse_args()
    result=recount(args.data)
    if args.assets:
        for suite in ["door","metaworld"]:result[suite]=recount_controller(args.assets/"results"/suite,suite)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    for suite,methods in result.items():
        if isinstance(methods,dict) and all("success_percent" in x for x in methods.values()):
            print(suite, ", ".join(f"{m}={v['success_percent']:.2f}% (n={v['episodes']})" for m,v in methods.items()))
    print("Wrote",args.output)


if __name__=="__main__":main()
