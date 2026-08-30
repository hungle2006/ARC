#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from arc_program_synthesis_DEEP_COMPLETE import ARCDeepProgramSynthesisEngine, StageConfig

CFG={
 "fast":StageConfig(4,180,8000,1.0,60,600,100),
 "medium":StageConfig(7,450,25000,2.5,120,1400,220),
 "deep":StageConfig(9,900,70000,5.0,220,3000,450),
 "ultra":StageConfig(11,1600,140000,8.0,350,5000,700),
}
E=ARCDeepProgramSynthesisEngine(CFG)

TESTS=[
 ("crop","fast",
  [
   {"input":[[0,0,0,0],[0,2,2,0],[0,2,2,0],[0,0,0,0]],"output":[[2,2],[2,2]]},
   {"input":[[0,3,3,0,0],[0,3,3,0,0],[0,0,0,0,0]],"output":[[3,3],[3,3]]},
  ],
  [[0,0,0,0,0],[0,4,4,0,0],[0,4,4,0,0],[0,0,0,0,0]],
  [[4,4],[4,4]]),

 ("recolor","fast",
  [
   {"input":[[0,2,0],[2,2,2],[0,2,0]],"output":[[0,4,0],[4,4,4],[0,4,0]]},
   {"input":[[2,0],[0,2]],"output":[[4,0],[0,4]]},
  ],
  [[2,2,0],[0,2,0]],
  [[4,4,0],[0,4,0]]),

 ("translate","medium",
  [
   {"input":[[2,0,0],[0,0,0],[0,0,0]],"output":[[0,2,0],[0,0,0],[0,0,0]]},
   {"input":[[0,0,0],[0,3,0],[0,0,0]],"output":[[0,0,0],[0,0,3],[0,0,0]]},
  ],
  [[0,0,0],[4,0,0],[0,0,0]],
  [[0,0,0],[0,4,0],[0,0,0]]),

 ("repeat","medium",
  [
   {"input":[[1,0],[0,1]],"output":[[1,0,1,0],[0,1,0,1]]},
   {"input":[[2],[0]],"output":[[2,2],[0,0]]},
  ],
  [[3,0],[0,3]],
  [[3,0,3,0],[0,3,0,3]]),

 ("mirror_complete","medium",
  [
   {"input":[[1,0,0,0],[0,0,0,0]],"output":[[1,0,0,1],[0,0,0,0]]},
   {"input":[[0,2,0,0],[0,0,0,0]],"output":[[0,2,2,0],[0,0,0,0]]},
  ],
  [[3,0,0,0],[0,0,0,0]],
  [[3,0,0,3],[0,0,0,0]]),

 ("count_construct","deep",
  [
   {"input":[[1,0,1],[0,0,0],[0,1,0]],"output":[[5,5,5]]},
   {"input":[[2,0,0],[0,0,2],[0,0,0]],"output":[[5,5]]},
  ],
  [[3,0,3,0],[0,0,0,0],[3,0,3,0]],
  [[5,5,5,5]]),
]

for name,stage,pairs,query,target in TESTS:
    r=E.solve(pairs,query,stage=stage)
    assert r["candidate"]==target,(name,r)
    print(f"[OK] {name:18s} | {r['best_program']} | exact={r['num_exact_programs']}")

# LOO generalization
pairs=[
 {"input":[[0,2,0],[0,0,0]],"output":[[0,4,0],[0,0,0]]},
 {"input":[[2,0,0],[0,2,0]],"output":[[4,0,0],[0,4,0]]},
 {"input":[[0,0,2],[2,0,0]],"output":[[0,0,4],[4,0,0]]},
]
r=E.solve(pairs,[[2,2],[0,0]],stage="fast",loo_validate=True)
assert r["candidate"]==[[4,4],[0,0]]
assert r["loo"]["accuracy"]==1.0
print("[OK] leave-one-out symbolic validation")

print("ALL V4 DEEP TESTS PASSED")
