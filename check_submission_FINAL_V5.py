#!/usr/bin/env python3
import argparse, json
from pathlib import Path

def valid_grid(g):
    if not isinstance(g,list) or not 1 <= len(g) <= 30: return False
    if not all(isinstance(r,list) and r for r in g): return False
    w=len(g[0])
    if not 1 <= w <= 30 or any(len(r)!=w for r in g): return False
    return all(type(x) is int and 0 <= x <= 9 for r in g for x in r)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--challenge', required=True)
    ap.add_argument('--submission', default='/kaggle/working/submission.json')
    a=ap.parse_args()
    ch=json.load(open(a.challenge))
    sub=json.load(open(a.submission))
    assert set(ch)==set(sub), f'ID mismatch missing={len(set(ch)-set(sub))} extra={len(set(sub)-set(ch))}'
    n=0
    for tid,t in ch.items():
        assert isinstance(sub[tid],list) and len(sub[tid])==len(t['test']), (tid,len(t['test']),len(sub[tid]))
        for i,p in enumerate(sub[tid]):
            assert set(p)=={'attempt_1','attempt_2'}, (tid,i,p.keys())
            assert valid_grid(p['attempt_1']), (tid,i,'attempt_1')
            assert valid_grid(p['attempt_2']), (tid,i,'attempt_2')
            n+=1
    print(f'OK tasks={len(ch)} outputs={n} submission={Path(a.submission)}')
if __name__=='__main__': main()
