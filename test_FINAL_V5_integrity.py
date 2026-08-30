#!/usr/bin/env python3
import importlib.util, json, tempfile
from pathlib import Path
P=Path(__file__).with_name('ARC_FINAL_V5_SAFE_L4x4.py')
s=importlib.util.spec_from_file_location('v5',P); m=importlib.util.module_from_spec(s); s.loader.exec_module(m)
# Full 30x30 parse.
t='</think>\n'+'\n'.join(''.join(str((r+c)%10) for c in range(30)) for r in range(30))+'\n<|im_end|>'
g,meta=m.parse_grid_robust(t,{(30,30):1.0}); assert (len(g),len(g[0]))==(30,30) and not meta['parse_suspect']
# Truncated prefix must be marked suspect and trigger SafeQLoRA retry at runtime.
t2='</think>\n'+'\n'.join('0'*30 for _ in range(29))+'\n0000'
g2,meta2=m.parse_grid_robust(t2,{(30,30):1.0}); assert meta2['parse_suspect']
# JSON grid.
g3,meta3=m.parse_grid_robust('</think>\n[[1,2],[3,4]]',{(2,2):1.0}); assert g3==[[1,2],[3,4]]
# Wrong-shape symbolic must not beat plausible QLoRA under strong same-shape evidence.
d=[{'input':[[0]*4 for _ in range(4)],'output':[[1]*4 for _ in range(4)]},{'input':[[0]*3 for _ in range(3)],'output':[[1]*3 for _ in range(3)]}]
p=m.CandidatePool(d,[[0]*5 for _ in range(5)]); p.add([[2]*5 for _ in range(4)],'symbolic','symbolic',5.0); p.add([[3]*5 for _ in range(5)],'qlora','qlora',1.5); a1,_,_=p.top2(); assert (len(a1),len(a1[0]))==(5,5)
# Strict IDs reject stale sample keys.
ch={'hidden':{'train':[],'test':[{'input':[[1]]}]}}; sub={'hidden':[{'attempt_1':[[1]],'attempt_2':[[2]]}]}; m.validate_submission_strict(sub,ch)
try: m.validate_submission_strict({'public':sub['hidden'], **sub}, ch); raise AssertionError('extra ID accepted')
except ValueError: pass
print('FINAL V5 STATIC INTEGRITY TESTS: OK')
