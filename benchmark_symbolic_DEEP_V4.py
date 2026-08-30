#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
benchmark_symbolic_DEEP_V4.py

Benchmark the symbolic engine on:
A) ARC challenge/solution JSON pair:
   --challenges_json challenges.json --solutions_json solutions.json
B) A directory of task JSON files containing train/test with test outputs:
   --task_dir /path/to/tasks

Outputs:
  per_query.csv
  summary.json
"""

import argparse, json, time
from pathlib import Path
import pandas as pd

from arc_program_synthesis_DEEP_COMPLETE import ARCDeepProgramSynthesisEngine, exact


def load_arc_pair(challenges,solutions):
    ch=json.loads(Path(challenges).read_text())
    sol=json.loads(Path(solutions).read_text())
    rows=[]
    for tid,task in ch.items():
        answers=sol[tid]
        t=json.loads(json.dumps(task))
        for i,a in enumerate(answers):
            t["test"][i]["output"]=a
        rows.append((tid,t))
    return rows


def load_task_dir(root):
    rows=[]
    for p in sorted(Path(root).rglob("*.json")):
        try:t=json.loads(p.read_text())
        except Exception:continue
        if isinstance(t,dict) and "train" in t and "test" in t and all("output" in x for x in t["test"]):
            rows.append((str(p.relative_to(root)),t))
    return rows


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--challenges_json")
    ap.add_argument("--solutions_json")
    ap.add_argument("--task_dir")
    ap.add_argument("--stage",choices=["fast","medium","deep","ultra","auto"],default="auto")
    ap.add_argument("--loo",action="store_true")
    ap.add_argument("--max_tasks",type=int,default=0)
    ap.add_argument("--output_dir",default="./symbolic_benchmark")
    a=ap.parse_args()

    if a.challenges_json and a.solutions_json:
        tasks=load_arc_pair(a.challenges_json,a.solutions_json)
    elif a.task_dir:
        tasks=load_task_dir(a.task_dir)
    else:
        raise SystemExit("Provide challenge+solution JSON or --task_dir")

    if a.max_tasks>0:tasks=tasks[:a.max_tasks]
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    engine=ARCDeepProgramSynthesisEngine()
    rows=[]

    for ti,(tid,task) in enumerate(tasks,1):
        task_all=True
        for qi,test in enumerate(task["test"]):
            t0=time.time()
            r=engine.solve(task["train"],test["input"],stage=a.stage,loo_validate=a.loo)
            ok=exact(r.get("candidate"),test["output"])
            task_all &= bool(ok)
            rows.append({
                "task_id":tid,"query_index":qi,"correct":int(ok),
                "best_program":r.get("best_program"),
                "best_cost":r.get("best_cost"),
                "num_exact_programs":r.get("num_exact_programs",0),
                "unique_test_outputs":r.get("unique_test_outputs",0),
                "candidate_agreement":r.get("candidate_agreement",0.0),
                "hypothesis_entropy":r.get("hypothesis_entropy",0.0),
                "search_stage":r.get("search_stage"),
                "runtime_s":time.time()-t0,
                "loo_accuracy":(r.get("loo") or {}).get("accuracy",0.0),
            })
        print(f"{ti}/{len(tasks)} {tid} all_correct={int(task_all)}",flush=True)

    df=pd.DataFrame(rows);df.to_csv(out/"per_query.csv",index=False)
    by_task=df.groupby("task_id")["correct"].min() if len(df) else pd.Series(dtype=float)
    summary={
        "tasks":len(tasks),"queries":len(df),
        "query_exact_accuracy":float(df["correct"].mean()) if len(df) else 0.0,
        "task_all_correct_accuracy":float(by_task.mean()) if len(by_task) else 0.0,
        "mean_runtime_s":float(df["runtime_s"].mean()) if len(df) else 0.0,
        "stage":a.stage,"loo":bool(a.loo),
    }
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__=="__main__":main()
