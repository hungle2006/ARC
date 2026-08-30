#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
arc_program_synthesis_DEEP_COMPLETE.py
======================================

V4 DEEP: comprehensive typed symbolic / program-synthesis engine for ARC.

This is an engineering-complete reusable solver core, not a mathematical claim
that a finite DSL covers every possible ARC abstraction.

The SAME engine must be used for:
  1. meta-router evidence generation,
  2. final hidden ARC inference.

Major capabilities
------------------
A) Task analysis / priors
   - size / shape relation
   - color transitions
   - connected components (4- and 8-connectivity)
   - object bbox / density / symmetry / border contact
   - repeated size ratios
   - inferred translations
   - inferred recolor / replace / swap
   - output-shape constraints
   - object-count / containment cues

B) Typed DSL
   Types:
     Grid, Objects, Object, Box, Mask, Int

   Families:
     geometry
     crop
     object
     color
     mask
     morphology
     movement
     copy
     connection
     symmetry
     containment
     count
     composition
     pattern

C) Search
   - bottom-up typed program enumeration by cost
   - FAST / MEDIUM / DEEP / ULTRA stages
   - task-conditioned family priors
   - family-aware beam retention
   - output-guided structural scoring
   - immediate execution on all demonstrations
   - semantic/behavior deduplication
   - syntactic canonicalization
   - inferred parameter restriction
   - macro seed programs (verified, never trusted blindly)
   - exact-program pool
   - weighted test-output voting

D) Router evidence
   - exact program count
   - best/second complexity
   - agreement / entropy
   - stage
   - runtime
   - family priors
   - generated/evaluated/pruned/dedup counts
   - optional Leave-One-Out symbolic validation

Main API
--------
    engine = ARCDeepProgramSynthesisEngine()

    result = engine.solve(
        train_pairs=task["train"],
        test_input=task["test"][0]["input"],
        stage="auto",             # fast|medium|deep|ultra|auto
        qlora_guidance=None,      # optional family -> probability
        loo_validate=False,
    )

    all_results = engine.solve_task(task, stage="auto")

CLI
---
    python arc_program_synthesis_DEEP_COMPLETE.py \
      --task_json task.json \
      --stage auto \
      --output_json result.json
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import itertools
import json
import math
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

Grid = List[List[int]]


# =============================================================================
# TYPES
# =============================================================================

class T(str, Enum):
    GRID = "Grid"
    OBJECTS = "Objects"
    OBJECT = "Object"
    BOX = "Box"
    MASK = "Mask"
    INT = "Int"


@dataclass(frozen=True)
class ArcObject:
    """
    Object cells may be multicolored. `color` is the modal non-zero color.
    `colors` stores all colors observed in the object.
    """
    color: int
    cells: Tuple[Tuple[int, int], ...]
    colors: Tuple[int, ...] = ()

    @property
    def size(self) -> int:
        return len(self.cells)

    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        rs=[r for r,_ in self.cells]
        cs=[c for _,c in self.cells]
        return min(rs),max(rs),min(cs),max(cs)

    @property
    def height(self) -> int:
        r0,r1,_,_=self.bbox
        return r1-r0+1

    @property
    def width(self) -> int:
        _,_,c0,c1=self.bbox
        return c1-c0+1

    @property
    def bbox_area(self) -> int:
        return self.height*self.width

    @property
    def density(self) -> float:
        return self.size/max(1,self.bbox_area)

    @property
    def top(self) -> int: return self.bbox[0]
    @property
    def bottom(self) -> int: return self.bbox[1]
    @property
    def left(self) -> int: return self.bbox[2]
    @property
    def right(self) -> int: return self.bbox[3]

    @property
    def centroid(self) -> Tuple[float,float]:
        return (
            sum(r for r,_ in self.cells)/max(1,self.size),
            sum(c for _,c in self.cells)/max(1,self.size),
        )


# =============================================================================
# BASIC GRID HELPERS
# =============================================================================

def is_grid(g:Any)->bool:
    if not isinstance(g,list) or not g:
        return False
    if not all(isinstance(r,list) and r for r in g):
        return False
    h,w=len(g),len(g[0])
    if not(1<=h<=30 and 1<=w<=30):
        return False
    if any(len(r)!=w for r in g):
        return False
    return all(
        isinstance(v,(int,np.integer)) and 0<=int(v)<=9
        for r in g for v in r
    )

def A(g:Grid)->np.ndarray:
    return np.asarray(g,dtype=np.int64)

def gkey(g:Optional[Grid]):
    if g is None or not is_grid(g): return None
    return tuple(tuple(int(v) for v in row) for row in g)

def exact(a:Optional[Grid],b:Optional[Grid])->bool:
    return gkey(a) is not None and gkey(a)==gkey(b)

def grid_colors(g:Grid)->Tuple[int,...]:
    return tuple(sorted(set(int(v) for row in g for v in row)))

def nonzero_colors(g:Grid)->Tuple[int,...]:
    return tuple(c for c in grid_colors(g) if c!=0)

def color_counts(g:Grid)->Counter:
    return Counter(int(v) for row in g for v in row)

def modal_nonzero_color(g:Grid)->int:
    c=Counter(v for row in g for v in row if v!=0)
    return c.most_common(1)[0][0] if c else 1

def rarest_nonzero_color(g:Grid)->int:
    c=Counter(v for row in g for v in row if v!=0)
    if not c: return 1
    return min(c,key=lambda x:(c[x],x))

def bbox_of_mask(mask:np.ndarray):
    rr,cc=np.where(mask)
    if not len(rr): return None
    return int(rr.min()),int(rr.max()),int(cc.min()),int(cc.max())

def crop_box(g:Grid,box)->Optional[Grid]:
    if box is None:return None
    x=A(g);r0,r1,c0,c1=map(int,box)
    if not(0<=r0<=r1<x.shape[0] and 0<=c0<=c1<x.shape[1]):
        return None
    z=x[r0:r1+1,c0:c1+1].tolist()
    return z if is_grid(z) else None

def d4(g:Grid,op:int)->Grid:
    x=A(g)
    if op==0:y=x
    elif op==1:y=np.rot90(x,1)
    elif op==2:y=np.rot90(x,2)
    elif op==3:y=np.rot90(x,3)
    elif op==4:y=np.fliplr(x)
    elif op==5:y=np.flipud(x)
    elif op==6:y=x.T
    elif op==7:y=np.rot90(x.T,2)
    else:raise ValueError(op)
    return np.ascontiguousarray(y).tolist()


# =============================================================================
# CONNECTED COMPONENTS / OBJECTS
# =============================================================================

def _component_neighbors(connectivity:int):
    if connectivity==4:
        return ((1,0),(-1,0),(0,1),(0,-1))
    return (
        (1,0),(-1,0),(0,1),(0,-1),
        (1,1),(1,-1),(-1,1),(-1,-1)
    )

def components_color(g:Grid,connectivity:int=4)->Tuple[ArcObject,...]:
    x=A(g);h,w=x.shape;seen=np.zeros((h,w),bool);out=[]
    neigh=_component_neighbors(connectivity)
    for r in range(h):
        for c in range(w):
            if seen[r,c]:continue
            col=int(x[r,c])
            if col==0:
                seen[r,c]=1
                continue
            q=deque([(r,c)]);seen[r,c]=1;cells=[]
            while q:
                rr,cc=q.popleft();cells.append((rr,cc))
                for dr,dc in neigh:
                    nr,nc=rr+dr,cc+dc
                    if (
                        0<=nr<h and 0<=nc<w and not seen[nr,nc]
                        and int(x[nr,nc])==col
                    ):
                        seen[nr,nc]=1;q.append((nr,nc))
            out.append(ArcObject(col,tuple(sorted(cells)),(col,)))
    return tuple(out)

def components_multicolor(g:Grid,connectivity:int=4)->Tuple[ArcObject,...]:
    x=A(g);h,w=x.shape;seen=np.zeros((h,w),bool);out=[]
    neigh=_component_neighbors(connectivity)
    for r in range(h):
        for c in range(w):
            if seen[r,c]:continue
            if int(x[r,c])==0:
                seen[r,c]=1
                continue
            q=deque([(r,c)]);seen[r,c]=1;cells=[];cols=[]
            while q:
                rr,cc=q.popleft();cells.append((rr,cc));cols.append(int(x[rr,cc]))
                for dr,dc in neigh:
                    nr,nc=rr+dr,cc+dc
                    if (
                        0<=nr<h and 0<=nc<w and not seen[nr,nc]
                        and int(x[nr,nc])!=0
                    ):
                        seen[nr,nc]=1;q.append((nr,nc))
            modal=Counter(cols).most_common(1)[0][0]
            out.append(ArcObject(modal,tuple(sorted(cells)),tuple(sorted(set(cols)))))
    return tuple(out)

def extract_object(obj:ArcObject)->Optional[Grid]:
    if obj is None:return None
    r0,r1,c0,c1=obj.bbox
    z=np.zeros((r1-r0+1,c1-c0+1),dtype=np.int64)
    for r,c in obj.cells:
        z[r-r0,c-c0]=obj.color
    return z.tolist()

def crop_object_from_grid(g:Grid,obj:ArcObject)->Optional[Grid]:
    return None if obj is None else crop_box(g,obj.bbox)

def object_touches_border(obj:ArcObject,h:int,w:int)->bool:
    return obj.top==0 or obj.left==0 or obj.bottom==h-1 or obj.right==w-1

def select_unique_by(xs:Tuple[ArcObject,...],key_fn)->Optional[ArcObject]:
    if not xs:return None
    groups=defaultdict(list)
    for o in xs:groups[key_fn(o)].append(o)
    uniques=[v[0] for v in groups.values() if len(v)==1]
    return uniques[0] if len(uniques)==1 else None


# =============================================================================
# GRID / COLOR / MASK PRIMITIVES
# =============================================================================

def crop_nonzero(g):
    x=A(g);bb=bbox_of_mask(x!=0)
    return g if bb is None else crop_box(g,bb)

def crop_color(g,color):
    x=A(g);bb=bbox_of_mask(x==int(color))
    return None if bb is None else crop_box(g,bb)

def keep_color(g,color):
    x=A(g).copy();x[x!=int(color)]=0;return x.tolist()

def remove_color(g,color):
    x=A(g).copy();x[x==int(color)]=0;return x.tolist()

def replace_color(g,src,dst):
    x=A(g).copy();x[x==int(src)]=int(dst);return x.tolist()

def swap_colors(g,a,b):
    x=A(g).copy();ma=x==int(a);mb=x==int(b);x[ma]=int(b);x[mb]=int(a);return x.tolist()

def apply_recolor_map(g,m):
    return [[int(m.get(int(v),int(v))) for v in row] for row in g]

def normalize_nonzero_to_color(g,color):
    x=A(g).copy();x[x!=0]=int(color);return x.tolist()

def mask_color(g,color):return A(g)==int(color)
def mask_nonzero(g):return A(g)!=0
def invert_mask(m):return ~np.asarray(m,bool)

def mask_and(a,b):
    a,b=np.asarray(a,bool),np.asarray(b,bool)
    return None if a.shape!=b.shape else a&b

def mask_or(a,b):
    a,b=np.asarray(a,bool),np.asarray(b,bool)
    return None if a.shape!=b.shape else a|b

def mask_xor(a,b):
    a,b=np.asarray(a,bool),np.asarray(b,bool)
    return None if a.shape!=b.shape else a^b

def apply_mask(g,m):
    x=A(g);m=np.asarray(m,bool)
    if x.shape!=m.shape:return None
    z=np.zeros_like(x);z[m]=x[m];return z.tolist()

def paint_mask(g,m,color):
    x=A(g).copy();m=np.asarray(m,bool)
    if x.shape!=m.shape:return None
    x[m]=int(color);return x.tolist()

def overlay(a,b):
    x,y=A(a),A(b)
    if x.shape!=y.shape:return None
    z=x.copy();z[y!=0]=y[y!=0];return z.tolist()

def intersection_same(a,b):
    x,y=A(a),A(b)
    if x.shape!=y.shape:return None
    z=np.zeros_like(x);m=(x==y)&(x!=0);z[m]=x[m];return z.tolist()

def difference(a,b):
    x,y=A(a),A(b)
    if x.shape!=y.shape:return None
    z=x.copy();z[y!=0]=0;return z.tolist()

def xor_nonzero(a,b):
    x,y=A(a),A(b)
    if x.shape!=y.shape:return None
    z=np.zeros_like(x);ma=x!=0;mb=y!=0;z[ma&~mb]=x[ma&~mb];z[mb&~ma]=y[mb&~ma];return z.tolist()

def concat_h(a,b):
    x,y=A(a),A(b)
    if x.shape[0]!=y.shape[0] or x.shape[1]+y.shape[1]>30:return None
    return np.concatenate([x,y],1).tolist()

def concat_v(a,b):
    x,y=A(a),A(b)
    if x.shape[1]!=y.shape[1] or x.shape[0]+y.shape[0]>30:return None
    return np.concatenate([x,y],0).tolist()

def repeat_h(g,n):
    x=A(g)
    if n<2 or x.shape[1]*int(n)>30:return None
    return np.tile(x,(1,int(n))).tolist()

def repeat_v(g,n):
    x=A(g)
    if n<2 or x.shape[0]*int(n)>30:return None
    return np.tile(x,(int(n),1)).tolist()

def tile_to_shape(g,h,w):
    x=A(g)
    if not(1<=h<=30 and 1<=w<=30):return None
    rr=math.ceil(h/x.shape[0]);cc=math.ceil(w/x.shape[1])
    return np.tile(x,(rr,cc))[:h,:w].tolist()

def translate(g,dr,dc):
    x=A(g);h,w=x.shape;z=np.zeros_like(x);rr,cc=np.where(x!=0)
    nr,nc=rr+int(dr),cc+int(dc)
    good=(nr>=0)&(nr<h)&(nc>=0)&(nc<w)
    z[nr[good],nc[good]]=x[rr[good],cc[good]]
    return z.tolist()

def copy_translate(g,dr,dc):
    return overlay(g,translate(g,dr,dc))

def move_object_to_boundary(g,obj,direction):
    if obj is None:return None
    x=A(g).copy();h,w=x.shape
    for r,c in obj.cells:x[r,c]=0
    r0,r1,c0,c1=obj.bbox
    shifts={
        "left":(0,-c0),"right":(0,w-1-c1),
        "top":(-r0,0),"bottom":(h-1-r1,0)
    }
    dr,dc=shifts[direction]
    pts=[(r+dr,c+dc) for r,c in obj.cells]
    if any(not(0<=r<h and 0<=c<w) or x[r,c]!=0 for r,c in pts):return None
    for r,c in pts:x[r,c]=obj.color
    return x.tolist()

def center_object(g,obj):
    if obj is None:return None
    x=A(g).copy();h,w=x.shape
    for r,c in obj.cells:x[r,c]=0
    cr=(h-1)/2;cc=(w-1)/2
    orr,occ=obj.centroid
    dr=int(round(cr-orr));dc=int(round(cc-occ))
    pts=[(r+dr,c+dc) for r,c in obj.cells]
    if any(not(0<=r<h and 0<=c<w) or x[r,c]!=0 for r,c in pts):return None
    for r,c in pts:x[r,c]=obj.color
    return x.tolist()


# =============================================================================
# MORPHOLOGY / FRAME / LINE PRIMITIVES
# =============================================================================

def dilate_nonzero(g,radius=1):
    x=A(g);h,w=x.shape;z=x.copy()
    for _ in range(int(radius)):
        y=z.copy()
        rr,cc=np.where(z!=0)
        for r,c in zip(rr,cc):
            col=int(z[r,c])
            for dr,dc in ((1,0),(-1,0),(0,1),(0,-1)):
                nr,nc=r+dr,c+dc
                if 0<=nr<h and 0<=nc<w and y[nr,nc]==0:y[nr,nc]=col
        z=y
    return z.tolist()

def erode_nonzero(g):
    x=A(g);h,w=x.shape;z=x.copy()
    rr,cc=np.where(x!=0)
    for r,c in zip(rr,cc):
        col=int(x[r,c])
        for dr,dc in ((1,0),(-1,0),(0,1),(0,-1)):
            nr,nc=r+dr,c+dc
            if not(0<=nr<h and 0<=nc<w) or int(x[nr,nc])!=col:
                z[r,c]=0;break
    return z.tolist()

def outline_nonzero(g):
    x=A(g);h,w=x.shape;z=np.zeros_like(x)
    rr,cc=np.where(x!=0)
    for r,c in zip(rr,cc):
        col=int(x[r,c]);boundary=False
        for dr,dc in ((1,0),(-1,0),(0,1),(0,-1)):
            nr,nc=r+dr,c+dc
            if not(0<=nr<h and 0<=nc<w) or int(x[nr,nc])!=col:
                boundary=True;break
        if boundary:z[r,c]=col
    return z.tolist()

def fill_holes(g):
    x=A(g).copy();h,w=x.shape;outside=np.zeros((h,w),bool);q=deque()
    for r in range(h):
        for c in (0,w-1):
            if x[r,c]==0 and not outside[r,c]:outside[r,c]=1;q.append((r,c))
    for c in range(w):
        for r in (0,h-1):
            if x[r,c]==0 and not outside[r,c]:outside[r,c]=1;q.append((r,c))
    while q:
        r,c=q.popleft()
        for dr,dc in ((1,0),(-1,0),(0,1),(0,-1)):
            nr,nc=r+dr,c+dc
            if 0<=nr<h and 0<=nc<w and x[nr,nc]==0 and not outside[nr,nc]:
                outside[nr,nc]=1;q.append((nr,nc))
    holes=(x==0)&(~outside)
    # per-hole surrounding modal color
    seen=np.zeros_like(holes)
    for sr,sc in zip(*np.where(holes)):
        if seen[sr,sc]:continue
        q=deque([(int(sr),int(sc))]);seen[sr,sc]=1;cells=[];neigh=[]
        while q:
            r,c=q.popleft();cells.append((r,c))
            for dr,dc in ((1,0),(-1,0),(0,1),(0,-1)):
                nr,nc=r+dr,c+dc
                if 0<=nr<h and 0<=nc<w:
                    if holes[nr,nc] and not seen[nr,nc]:
                        seen[nr,nc]=1;q.append((nr,nc))
                    elif x[nr,nc]!=0:neigh.append(int(x[nr,nc]))
        if neigh:
            col=Counter(neigh).most_common(1)[0][0]
            for r,c in cells:x[r,c]=col
    return x.tolist()

def fill_object_bbox(g,obj):
    if obj is None:return None
    x=A(g).copy();r0,r1,c0,c1=obj.bbox;x[r0:r1+1,c0:c1+1]=obj.color;return x.tolist()

def border_object_bbox(g,obj):
    if obj is None:return None
    x=A(g).copy();r0,r1,c0,c1=obj.bbox;col=obj.color
    x[r0,c0:c1+1]=col;x[r1,c0:c1+1]=col;x[r0:r1+1,c0]=col;x[r0:r1+1,c1]=col
    return x.tolist()

def connect_hv(g):
    x=A(g).copy()
    for col in [int(v) for v in np.unique(x) if v!=0]:
        pts=list(zip(*np.where(x==col)));rows=defaultdict(list);cols=defaultdict(list)
        for r,c in pts:rows[int(r)].append(int(c));cols[int(c)].append(int(r))
        for r,cs in rows.items():
            if len(cs)>=2:
                lo,hi=min(cs),max(cs);seg=x[r,lo:hi+1]
                if np.all((seg==0)|(seg==col)):x[r,lo:hi+1]=col
        for c,rs in cols.items():
            if len(rs)>=2:
                lo,hi=min(rs),max(rs);seg=x[lo:hi+1,c]
                if np.all((seg==0)|(seg==col)):x[lo:hi+1,c]=col
    return x.tolist()

def connect_diagonal(g):
    x=A(g).copy()
    for col in [int(v) for v in np.unique(x) if v!=0]:
        pts=[(int(r),int(c)) for r,c in zip(*np.where(x==col))]
        for i in range(len(pts)):
            for j in range(i+1,len(pts)):
                r1,c1=pts[i];r2,c2=pts[j]
                if abs(r1-r2)==abs(c1-c2) and r1!=r2:
                    dr=1 if r2>r1 else -1;dc=1 if c2>c1 else -1
                    coords=[(r1+k*dr,c1+k*dc) for k in range(abs(r2-r1)+1)]
                    if all(x[r,c] in (0,col) for r,c in coords):
                        for r,c in coords:x[r,c]=col
    return x.tolist()

def extend_h_to_boundary(g):
    x=A(g).copy();h,w=x.shape
    for r in range(h):
        nz=np.where(x[r]!=0)[0]
        if len(nz)>=2 and len(set(int(x[r,c]) for c in nz))==1:
            col=int(x[r,nz[0]]);x[r,:]=col
    return x.tolist()

def extend_v_to_boundary(g):
    x=A(g).copy();h,w=x.shape
    for c in range(w):
        nz=np.where(x[:,c]!=0)[0]
        if len(nz)>=2 and len(set(int(x[r,c]) for r in nz))==1:
            col=int(x[nz[0],c]);x[:,c]=col
    return x.tolist()

def mirror_complete_h(g):return overlay(g,d4(g,4))
def mirror_complete_v(g):return overlay(g,d4(g,5))
def mirror_complete_180(g):return overlay(g,d4(g,2))


# =============================================================================
# COUNT / CONSTRUCTION
# =============================================================================

def count_objects(xs):return len(xs)
def count_grid_colors(g):return len(nonzero_colors(g))

def construct_row(n,color):
    n=int(n)
    return None if not(1<=n<=30) else [[int(color)]*n]

def construct_col(n,color):
    n=int(n)
    return None if not(1<=n<=30) else [[int(color)] for _ in range(n)]

def construct_square(n,color):
    n=int(n)
    return None if not(1<=n<=30) else [[int(color)]*n for _ in range(n)]

def construct_diag(n,color):
    n=int(n)
    if not(1<=n<=30):return None
    z=np.zeros((n,n),dtype=np.int64);np.fill_diagonal(z,int(color));return z.tolist()


# =============================================================================
# ANALYZER
# =============================================================================

def entropy_counter(c):
    n=sum(c.values())
    return 0.0 if n<=0 else float(-sum((v/n)*math.log(v/n+1e-12) for v in c.values()))

def summarize_grid(g):
    x=A(g);h,w=x.shape;objs=components_color(g,4);sizes=[o.size for o in objs]
    return {
        "h":float(h),"w":float(w),"area":float(x.size),"aspect":float(w/max(h,1)),
        "density":float(np.count_nonzero(x)/max(1,x.size)),
        "n_colors":float(len(grid_colors(g))),
        "n_nonzero_colors":float(len(nonzero_colors(g))),
        "color_entropy":entropy_counter(color_counts(g)),
        "n_components4":float(len(objs)),
        "n_components8":float(len(components_color(g,8))),
        "n_multicomponents4":float(len(components_multicolor(g,4))),
        "largest_component_frac":float(max(sizes,default=0)/max(1,x.size)),
        "h_sym":float(np.mean(x==np.fliplr(x))),
        "v_sym":float(np.mean(x==np.flipud(x))),
        "rot_sym":float(np.mean(x==np.rot90(x,2))),
    }

@dataclass
class TaskAnalysis:
    features:Dict[str,float]
    priors:Dict[str,float]
    relevant_colors:Tuple[int,...]
    output_colors:Tuple[int,...]
    recolor_map:Optional[Dict[int,int]]
    replace_pairs:Tuple[Tuple[int,int],...]
    swap_pairs:Tuple[Tuple[int,int],...]
    shifts:Tuple[Tuple[int,int],...]
    repeat_h:Tuple[int,...]
    repeat_v:Tuple[int,...]
    output_shape:Optional[Tuple[int,int]]
    construct_colors:Tuple[int,...]

class TaskAnalyzer:
    FAMILIES=(
        "geometry","crop","object","color","mask","morphology","movement",
        "copy","connection","symmetry","containment","count","composition","pattern"
    )

    def analyze(self,pairs,qlora_guidance=None):
        I=[summarize_grid(p["input"]) for p in pairs]
        O=[summarize_grid(p["output"]) for p in pairs]
        f={"n_demos":float(len(pairs))}
        for k in I[0]:
            f[f"in_{k}_mean"]=float(np.mean([x[k] for x in I]))
            f[f"out_{k}_mean"]=float(np.mean([x[k] for x in O]))
            f[f"in_{k}_std"]=float(np.std([x[k] for x in I]))
            f[f"out_{k}_std"]=float(np.std([x[k] for x in O]))

        same=[];ar=[];cd=[];cold=[];bbox=[];objmatch=[];subset=[]
        all_in=set();all_out=set()
        for p,si,so in zip(pairs,I,O):
            a,b=p["input"],p["output"];ci=set(grid_colors(a));co=set(grid_colors(b))
            all_in|=ci;all_out|=co
            same.append(float(len(a)==len(b) and len(a[0])==len(b[0])))
            ar.append(so["area"]/max(1,si["area"]))
            cd.append(so["n_components4"]-si["n_components4"])
            cold.append(so["n_colors"]-si["n_colors"])
            subset.append(float(co.issubset(ci)))
            oh,ow=len(b),len(b[0]);objs=components_color(a,4)
            bbox.append(float(any(o.height==oh and o.width==ow for o in objs)))
            objmatch.append(float(any(exact(crop_object_from_grid(a,o),b) or exact(extract_object(o),b) for o in objs)))

        f["same_shape_rate"]=float(np.mean(same))
        f["area_ratio_mean"]=float(np.mean(ar))
        f["component_delta_mean"]=float(np.mean(cd))
        f["color_delta_mean"]=float(np.mean(cold))
        f["output_subset_input_color_rate"]=float(np.mean(subset))
        f["component_bbox_output_match_rate"]=float(np.mean(bbox))
        f["exact_object_output_match_rate"]=float(np.mean(objmatch))

        out_shapes=[(len(p["output"]),len(p["output"][0])) for p in pairs]
        out_shape=out_shapes[0] if len(set(out_shapes))==1 else None
        f["output_shape_consistent"]=float(out_shape is not None)

        recolor=self._infer_recolor(pairs)
        replace=self._infer_replace(pairs)
        swap=self._infer_swap(pairs)
        shifts=self._infer_shifts(pairs)
        rh,rv=self._infer_repeats(pairs)

        rel=tuple(sorted(c for c in all_in|all_out if c!=0))
        outc=tuple(sorted(c for c in all_out if c!=0))
        construct=outc[:5] if outc else rel[:5]
        if not construct:construct=(1,)

        pr={k:.06 for k in self.FAMILIES}
        if f["same_shape_rate"]>.8:
            pr["geometry"]+=.18;pr["color"]+=.12;pr["movement"]+=.14;pr["mask"]+=.08
        if f["area_ratio_mean"]<.78:
            pr["crop"]+=.44;pr["object"]+=.36
        if f["component_delta_mean"]<-.35:
            pr["object"]+=.28;pr["crop"]+=.15
        if f["component_bbox_output_match_rate"]>.4:
            pr["object"]+=.45;pr["crop"]+=.45
        if f["exact_object_output_match_rate"]>.4:pr["object"]+=.55
        if recolor or replace:pr["color"]+=.55
        if f["color_delta_mean"]<-.15:pr["mask"]+=.30;pr["color"]+=.15
        if shifts:pr["movement"]+=.48;pr["copy"]+=.10
        if f["component_delta_mean"]>.35 or f["area_ratio_mean"]>1.15:
            pr["copy"]+=.35;pr["composition"]+=.24;pr["pattern"]+=.18
        if rh or rv:pr["copy"]+=.40;pr["pattern"]+=.38
        symgain=((f["out_h_sym_mean"]-f["in_h_sym_mean"])+(f["out_v_sym_mean"]-f["in_v_sym_mean"])+(f["out_rot_sym_mean"]-f["in_rot_sym_mean"]))/3
        if symgain>.08:pr["symmetry"]+=.48;pr["composition"]+=.12
        if f["same_shape_rate"]>.8 and f["out_density_mean"]>f["in_density_mean"]+.035:
            pr["connection"]+=.24;pr["containment"]+=.18;pr["morphology"]+=.12
        if f["area_ratio_mean"]<.28 and f["out_area_mean"]<=100:pr["count"]+=.28

        if qlora_guidance:
            aliases={"extract":"object","selection":"object","recolor":"color","tile":"copy","repeat":"pattern","spatial":"movement","line":"connection","fill":"containment","morph":"morphology"}
            for k,v in qlora_guidance.items():
                kk=aliases.get(k,k)
                if kk in pr:pr[kk]+=.60*max(0,min(1,float(v)))

        mx=max(pr.values())
        if mx>1:pr={k:min(1,v/mx) for k,v in pr.items()}
        return TaskAnalysis(f,pr,rel,outc,recolor,replace,swap,shifts,rh,rv,out_shape,construct)

    @staticmethod
    def _infer_recolor(pairs):
        m={}
        for p in pairs:
            a,b=p["input"],p["output"]
            if len(a)!=len(b) or len(a[0])!=len(b[0]):return None
            for ra,rb in zip(a,b):
                for x,y in zip(ra,rb):
                    x,y=int(x),int(y)
                    if x in m and m[x]!=y:return None
                    m[x]=y
        return m if m and any(m[k]!=k for k in m) else None

    @staticmethod
    def _infer_replace(pairs):
        votes=Counter()
        for p in pairs:
            a,b=p["input"],p["output"]
            if len(a)!=len(b) or len(a[0])!=len(b[0]):continue
            for ra,rb in zip(a,b):
                for x,y in zip(ra,rb):
                    x,y=int(x),int(y)
                    if x!=y:votes[(x,y)]+=1
        return tuple(k for k,_ in votes.most_common(16))

    @staticmethod
    def _infer_swap(pairs):
        out=set()
        for p in pairs:
            ci=set(nonzero_colors(p["input"]));co=set(nonzero_colors(p["output"]))
            if len(ci)==2 and ci==co:out.add(tuple(sorted(ci)))
        return tuple(sorted(out))

    @staticmethod
    def _infer_shifts(pairs):
        votes=Counter()
        for p in pairs:
            a,b=A(p["input"]),A(p["output"])
            if a.shape!=b.shape or np.count_nonzero(a)==0 or np.count_nonzero(b)==0:continue
            ba=bbox_of_mask(a!=0);bb=bbox_of_mask(b!=0)
            if ba and bb:
                d=(bb[0]-ba[0],bb[2]-ba[2])
                if d!=(0,0) and all(-12<=z<=12 for z in d):votes[d]+=1
        common=[x for x,_ in votes.most_common(10)]
        generic=[(-3,0),(-2,0),(-1,0),(1,0),(2,0),(3,0),(0,-3),(0,-2),(0,-1),(0,1),(0,2),(0,3)]
        out=[]
        for s in common+generic:
            if s not in out:out.append(s)
        return tuple(out[:16])

    @staticmethod
    def _infer_repeats(pairs):
        hs=set();vs=set()
        for p in pairs:
            ih,iw=len(p["input"]),len(p["input"][0]);oh,ow=len(p["output"]),len(p["output"][0])
            if ih==oh and ow%iw==0 and 2<=ow//iw<=8:hs.add(ow//iw)
            if iw==ow and oh%ih==0 and 2<=oh//ih<=8:vs.add(oh//ih)
        return tuple(sorted(hs)),tuple(sorted(vs))


# =============================================================================
# DSL
# =============================================================================

@dataclass(frozen=True)
class Expr:
    typ:T
    op:str
    args:Tuple["Expr",...]=()
    params:Tuple[Any,...]=()
    cost:int=0
    family:str="misc"
    def __str__(self):
        if self.op=="Input":return "Input"
        p="["+",".join(map(str,self.params))+"]" if self.params else ""
        return f"{self.op}{p}("+",".join(str(a) for a in self.args)+")"

@dataclass(frozen=True)
class Primitive:
    name:str
    ins:Tuple[T,...]
    out:T
    cost:int
    family:str
    stage:str
    fn:Callable
    params:Tuple[Tuple[Any,...],...]=((),)

STAGE_ORDER={"fast":0,"medium":1,"deep":2,"ultra":3}

class DSL:
    def __init__(self,an:TaskAnalysis):
        self.an=an;self.prims=[];self._build()

    def add(self,n,ins,out,c,f,s,fn,params=((),)):
        self.prims.append(Primitive(n,tuple(ins),out,c,f,s,fn,tuple(params)))

    def _build(self):
        # Geometry
        for n,op in [("Rot90",1),("Rot180",2),("Rot270",3),("FlipH",4),("FlipV",5),("Transpose",6),("AntiTranspose",7)]:
            self.add(n,[T.GRID],T.GRID,1,"geometry","fast",lambda g,op=op:d4(g,op))

        # Object decomposition: 4/8 connectivity, color/multicolor
        self.add("ComponentsColor4",[T.GRID],T.OBJECTS,1,"object","fast",lambda g:components_color(g,4))
        self.add("ComponentsColor8",[T.GRID],T.OBJECTS,2,"object","medium",lambda g:components_color(g,8))
        self.add("ComponentsMulti4",[T.GRID],T.OBJECTS,2,"object","medium",lambda g:components_multicolor(g,4))
        self.add("ComponentsMulti8",[T.GRID],T.OBJECTS,3,"object","deep",lambda g:components_multicolor(g,8))

        selectors=[
            ("Largest",lambda xs:max(xs,key=lambda o:(o.size,-o.top,-o.left)) if xs else None,1,"fast"),
            ("Smallest",lambda xs:min(xs,key=lambda o:(o.size,o.top,o.left)) if xs else None,1,"fast"),
            ("Topmost",lambda xs:min(xs,key=lambda o:(o.top,o.left,-o.size)) if xs else None,1,"medium"),
            ("Bottommost",lambda xs:max(xs,key=lambda o:(o.bottom,-o.left,o.size)) if xs else None,1,"medium"),
            ("Leftmost",lambda xs:min(xs,key=lambda o:(o.left,o.top,-o.size)) if xs else None,1,"medium"),
            ("Rightmost",lambda xs:max(xs,key=lambda o:(o.right,-o.top,o.size)) if xs else None,1,"medium"),
            ("Widest",lambda xs:max(xs,key=lambda o:(o.width,o.size)) if xs else None,1,"medium"),
            ("Tallest",lambda xs:max(xs,key=lambda o:(o.height,o.size)) if xs else None,1,"medium"),
            ("Densest",lambda xs:max(xs,key=lambda o:(o.density,o.size)) if xs else None,2,"deep"),
            ("Sparsest",lambda xs:min(xs,key=lambda o:(o.density,o.size)) if xs else None,2,"deep"),
            ("UniqueSize",lambda xs:select_unique_by(xs,lambda o:o.size),2,"deep"),
            ("UniqueBBoxShape",lambda xs:select_unique_by(xs,lambda o:(o.height,o.width)),2,"deep"),
            ("UniqueColor",lambda xs:select_unique_by(xs,lambda o:o.color),2,"deep"),
        ]
        for n,fn,c,st in selectors:self.add(n,[T.OBJECTS],T.OBJECT,c,"object",st,fn)

        if self.an.relevant_colors:
            self.add("SelectColor",[T.OBJECTS],T.OBJECT,2,"object","medium",
                     lambda xs,c:next((o for o in xs if o.color==int(c)),None),
                     tuple((c,) for c in self.an.relevant_colors))

        self.add("BBox",[T.OBJECT],T.BOX,1,"object","fast",lambda o:o.bbox if o else None)
        self.add("ExtractObject",[T.OBJECT],T.GRID,1,"object","fast",extract_object)
        self.add("CropObjectFromGrid",[T.GRID,T.OBJECT],T.GRID,1,"crop","fast",crop_object_from_grid)
        self.add("CropBox",[T.GRID,T.BOX],T.GRID,1,"crop","fast",crop_box)

        # Crop
        self.add("CropNonZero",[T.GRID],T.GRID,1,"crop","fast",crop_nonzero)
        if self.an.relevant_colors:
            self.add("CropColor",[T.GRID],T.GRID,2,"crop","medium",crop_color,
                     tuple((c,) for c in self.an.relevant_colors))

        # Color / mask
        if self.an.recolor_map:
            m=dict(self.an.recolor_map)
            self.add("InferredRecolor",[T.GRID],T.GRID,1,"color","fast",lambda g,m=m:apply_recolor_map(g,m))
        if self.an.replace_pairs:
            self.add("ReplaceColor",[T.GRID],T.GRID,2,"color","medium",replace_color,
                     tuple(tuple(x) for x in self.an.replace_pairs))
        if self.an.swap_pairs:
            self.add("SwapColors",[T.GRID],T.GRID,2,"color","medium",swap_colors,
                     tuple(tuple(x) for x in self.an.swap_pairs))
        if self.an.output_colors:
            self.add("NormalizeNonZero",[T.GRID],T.GRID,2,"color","medium",normalize_nonzero_to_color,
                     tuple((c,) for c in self.an.output_colors))

        if self.an.relevant_colors:
            self.add("KeepColor",[T.GRID],T.GRID,2,"mask","medium",keep_color,tuple((c,) for c in self.an.relevant_colors))
            self.add("RemoveColor",[T.GRID],T.GRID,2,"mask","medium",remove_color,tuple((c,) for c in self.an.relevant_colors))
            self.add("MaskColor",[T.GRID],T.MASK,1,"mask","medium",mask_color,tuple((c,) for c in self.an.relevant_colors))
        self.add("MaskNonZero",[T.GRID],T.MASK,1,"mask","medium",mask_nonzero)
        self.add("InvertMask",[T.MASK],T.MASK,1,"mask","deep",invert_mask)
        self.add("MaskAnd",[T.MASK,T.MASK],T.MASK,1,"mask","deep",mask_and)
        self.add("MaskOr",[T.MASK,T.MASK],T.MASK,1,"mask","deep",mask_or)
        self.add("MaskXor",[T.MASK,T.MASK],T.MASK,1,"mask","ultra",mask_xor)
        self.add("ApplyMask",[T.GRID,T.MASK],T.GRID,1,"mask","medium",apply_mask)
        if self.an.output_colors:
            self.add("PaintMask",[T.GRID,T.MASK],T.GRID,2,"color","deep",paint_mask,
                     tuple((c,) for c in self.an.output_colors))

        # Composition
        for n,fn,fam,st,cost in [
            ("Overlay",overlay,"composition","medium",2),
            ("Intersection",intersection_same,"mask","medium",2),
            ("Difference",difference,"mask","medium",2),
            ("Xor",xor_nonzero,"mask","deep",2),
            ("ConcatH",concat_h,"copy","medium",2),
            ("ConcatV",concat_v,"copy","medium",2),
        ]:
            self.add(n,[T.GRID,T.GRID],T.GRID,cost,fam,st,fn)

        # Repeat/pattern
        if self.an.repeat_h:
            self.add("RepeatH",[T.GRID],T.GRID,2,"copy","medium",repeat_h,tuple((n,) for n in self.an.repeat_h))
        if self.an.repeat_v:
            self.add("RepeatV",[T.GRID],T.GRID,2,"copy","medium",repeat_v,tuple((n,) for n in self.an.repeat_v))
        if self.an.output_shape:
            oh,ow=self.an.output_shape
            self.add("TileToOutputShape",[T.GRID],T.GRID,3,"pattern","deep",lambda g,oh=oh,ow=ow:tile_to_shape(g,oh,ow))

        # Movement
        if self.an.shifts:
            self.add("Translate",[T.GRID],T.GRID,2,"movement","medium",translate,tuple(tuple(s) for s in self.an.shifts))
            self.add("CopyTranslate",[T.GRID],T.GRID,3,"copy","deep",copy_translate,tuple(tuple(s) for s in self.an.shifts))
        for d in ("left","right","top","bottom"):
            self.add("MoveObjectTo"+d.title(),[T.GRID,T.OBJECT],T.GRID,3,"movement","deep",
                     lambda g,o,d=d:move_object_to_boundary(g,o,d))
        self.add("CenterObject",[T.GRID,T.OBJECT],T.GRID,3,"movement","ultra",center_object)

        # Connection
        self.add("ConnectHV",[T.GRID],T.GRID,2,"connection","medium",connect_hv)
        self.add("ConnectDiagonal",[T.GRID],T.GRID,3,"connection","deep",connect_diagonal)
        self.add("ExtendHToBoundary",[T.GRID],T.GRID,3,"connection","deep",extend_h_to_boundary)
        self.add("ExtendVToBoundary",[T.GRID],T.GRID,3,"connection","deep",extend_v_to_boundary)

        # Symmetry
        self.add("MirrorCompleteH",[T.GRID],T.GRID,2,"symmetry","medium",mirror_complete_h)
        self.add("MirrorCompleteV",[T.GRID],T.GRID,2,"symmetry","medium",mirror_complete_v)
        self.add("MirrorComplete180",[T.GRID],T.GRID,2,"symmetry","medium",mirror_complete_180)

        # Morphology / containment
        self.add("FillHoles",[T.GRID],T.GRID,2,"containment","medium",fill_holes)
        self.add("OutlineNonZero",[T.GRID],T.GRID,2,"morphology","medium",outline_nonzero)
        self.add("Dilate1",[T.GRID],T.GRID,3,"morphology","deep",lambda g:dilate_nonzero(g,1))
        self.add("Erode1",[T.GRID],T.GRID,3,"morphology","deep",erode_nonzero)
        self.add("FillObjectBBox",[T.GRID,T.OBJECT],T.GRID,3,"containment","deep",fill_object_bbox)
        self.add("BorderObjectBBox",[T.GRID,T.OBJECT],T.GRID,3,"containment","deep",border_object_bbox)

        # Count / construct
        self.add("CountObjects",[T.OBJECTS],T.INT,1,"count","medium",count_objects)
        self.add("CountColors",[T.GRID],T.INT,1,"count","deep",count_grid_colors)
        for n,fn,cost in [("ConstructRow",construct_row,2),("ConstructCol",construct_col,2),("ConstructSquare",construct_square,3),("ConstructDiag",construct_diag,3)]:
            self.add(n,[T.INT],T.GRID,cost,"count","deep",fn,tuple((c,) for c in self.an.construct_colors))

    def allowed(self,stage):
        s=STAGE_ORDER[stage]
        return [p for p in self.prims if STAGE_ORDER[p.stage]<=s]


# =============================================================================
# EVALUATOR
# =============================================================================

class Evaluator:
    def __init__(self,dsl):self.map={p.name:p for p in dsl.prims}
    def eval(self,e,g,memo=None):
        if memo is None:memo={}
        k=str(e)
        if k in memo:return memo[k]
        if e.op=="Input":memo[k]=g;return g
        p=self.map[e.op];vals=[self.eval(a,g,memo) for a in e.args]
        if any(v is None for v in vals):memo[k]=None;return None
        try:v=p.fn(*vals,*e.params)
        except Exception:v=None
        if e.typ==T.GRID and v is not None and not is_grid(v):v=None
        elif e.typ==T.OBJECT and v is not None and not isinstance(v,ArcObject):v=None
        elif e.typ==T.OBJECTS and v is not None and not isinstance(v,tuple):v=None
        elif e.typ==T.BOX and v is not None and not(isinstance(v,tuple) and len(v)==4):v=None
        elif e.typ==T.MASK and v is not None:
            try:
                vv=np.asarray(v,bool)
                if vv.ndim!=2 or vv.shape[0]>30 or vv.shape[1]>30:v=None
                else:v=vv
            except Exception:v=None
        elif e.typ==T.INT and v is not None and not isinstance(v,(int,np.integer)):v=None
        memo[k]=v;return v


# =============================================================================
# SCORING
# =============================================================================

def pixel_similarity(a,b):
    if not(is_grid(a) and is_grid(b)):return 0.
    x,y=A(a),A(b)
    if x.shape==y.shape:return float(np.mean(x==y))
    h,w=min(x.shape[0],y.shape[0]),min(x.shape[1],y.shape[1])
    return .22*float(np.mean(x[:h,:w]==y[:h,:w]))*min(x.size,y.size)/max(x.size,y.size)

def jaccard(a,b):
    a,b=set(a),set(b)
    return 1. if not a and not b else len(a&b)/max(1,len(a|b))

def structural_similarity(a,b):
    if not(is_grid(a) and is_grid(b)):return 0.
    sa,sb=summarize_grid(a),summarize_grid(b)
    shape=float(sa["h"]==sb["h"] and sa["w"]==sb["w"])
    color=jaccard(grid_colors(a),grid_colors(b))
    comp=1/(1+abs(sa["n_components4"]-sb["n_components4"]))
    den=1-min(1,abs(sa["density"]-sb["density"]))
    sym=1-min(1,(abs(sa["h_sym"]-sb["h_sym"])+abs(sa["v_sym"]-sb["v_sym"])+abs(sa["rot_sym"]-sb["rot_sym"]))/3)
    return float(.34*shape+.25*color+.17*comp+.14*den+.10*sym)

@dataclass
class EvalRecord:
    expr:Expr
    exact_n:int
    exact_rate:float
    pixel:float
    structural:float
    score:float
    behavior_hash:str


# =============================================================================
# SEARCH CONFIG
# =============================================================================

@dataclass
class StageConfig:
    max_cost:int
    beam_per_type:int
    max_programs:int
    runtime_s:float
    arg_pool:int
    per_primitive_expand:int
    family_quota:int

DEFAULT_STAGE_CONFIG={
    "fast":StageConfig(4,220,12000,2.0,80,900,120),
    "medium":StageConfig(7,900,100000,10.0,240,3500,450),
    "deep":StageConfig(10,3200,450000,35.0,600,9000,1500),
    "ultra":StageConfig(12,6500,1200000,90.0,1100,18000,3000),
}

@dataclass
class SearchStats:
    generated:int=0
    evaluated:int=0
    invalid:int=0
    behavior_dedup:int=0
    syntactic_pruned:int=0
    exact_found:int=0
    kept:int=0
    macro_seed_evaluated:int=0
    family_generated:Dict[str,int]=field(default_factory=dict)
    stage_runtime_s:Dict[str,float]=field(default_factory=dict)


# =============================================================================
# ENGINE
# =============================================================================

class ARCDeepProgramSynthesisEngine:
    def __init__(self,stage_config=None,stop_if_unanimous_exact=True):
        self.stage_config=stage_config or DEFAULT_STAGE_CONFIG
        self.stop_if_unanimous_exact=bool(stop_if_unanimous_exact)
        self.analyzer=TaskAnalyzer()

    def solve(self,train_pairs,test_input,stage="auto",qlora_guidance=None,loo_validate=False):
        self._validate(train_pairs,test_input);t0=time.time()
        an=self.analyzer.analyze(train_pairs,qlora_guidance)
        dsl=DSL(an);evaluator=Evaluator(dsl);stats=SearchStats()
        behavior_best={};exact_pool={}

        stages=["fast","medium","deep"] if stage=="auto" else (
            ["fast","medium","deep","ultra"] if stage=="ultra" else [stage]
        )
        reached=stages[0]

        # Verified macro seeds first.
        for rec in self._macro_seed_records(train_pairs,an,dsl,evaluator,stats,behavior_best):
            if rec.exact_n==len(train_pairs):exact_pool[str(rec.expr)]=rec

        for st in stages:
            reached=st;ss=time.time()
            found=self._search_stage(st,train_pairs,an,dsl,evaluator,stats,behavior_best)
            for r in found:exact_pool[str(r.expr)]=r
            stats.stage_runtime_s[st]=time.time()-ss

            if stage=="auto" and exact_pool and self.stop_if_unanimous_exact:
                outs=[]
                for r in exact_pool.values():
                    z=evaluator.eval(r.expr,test_input)
                    if is_grid(z):outs.append(gkey(z))
                if outs and len(set(outs))==1:break

        exacts=sorted(exact_pool.values(),key=lambda r:(r.expr.cost,-an.priors.get(r.expr.family,0),-r.score,str(r.expr)))
        candidates=[]
        for r in exacts:
            z=evaluator.eval(r.expr,test_input)
            if is_grid(z):candidates.append({"program":str(r.expr),"cost":r.expr.cost,"family":r.expr.family,"score":r.score,"grid":z})

        winner,agreement,entropy,unique=self._vote(candidates,an)
        best_cost=winner["cost"] if winner else None
        costs=sorted(r.expr.cost for r in exacts);second=costs[1] if len(costs)>1 else None

        loo={}
        if loo_validate and len(train_pairs)>=2:
            loo=self._loo_validate(train_pairs,qlora_guidance)

        result={
            "candidate":winner["grid"] if winner else None,
            "best_program":winner["program"] if winner else None,
            "best_cost":best_cost,
            "second_best_cost":second,
            "complexity_margin":float(second-best_cost) if second is not None and best_cost is not None else 0.,
            "num_exact_programs":len(exacts),
            "unique_test_outputs":unique,
            "candidate_agreement":agreement,
            "hypothesis_entropy":entropy,
            "search_stage":reached,
            "runtime_s":float(time.time()-t0),
            "family_priors":an.priors,
            "task_features":an.features,
            "inferred_parameters":{
                "relevant_colors":list(an.relevant_colors),"output_colors":list(an.output_colors),
                "replace_pairs":[list(x) for x in an.replace_pairs],"swap_pairs":[list(x) for x in an.swap_pairs],
                "shifts":[list(x) for x in an.shifts],"repeat_h":list(an.repeat_h),"repeat_v":list(an.repeat_v),
                "output_shape":list(an.output_shape) if an.output_shape else None,"recolor_map":an.recolor_map,
            },
            "exact_programs":[{"program":str(r.expr),"cost":r.expr.cost,"family":r.expr.family,"score":r.score} for r in exacts[:500]],
            "candidate_programs":candidates[:500],
            "loo":loo,
            "stats":dataclasses.asdict(stats),
        }
        return result

    def solve_task(self,task,stage="auto",qlora_guidance=None,loo_validate=False):
        return {
            "test_results":[self.solve(task["train"],t["input"],stage,qlora_guidance,loo_validate) for t in task["test"]]
        }

    def _vote(self,candidates,an):
        if not candidates:return None,0.,0.,0
        groups=defaultdict(list)
        for c in candidates:groups[gkey(c["grid"])].append(c)
        weights={}
        for k,rows in groups.items():
            weights[k]=sum(
                math.exp(-.30*r["cost"])*(1+max(0,r["score"]))*(1+.30*an.priors.get(r["family"],0))
                for r in rows
            )
        wk=max(weights,key=weights.get)
        rows=sorted(groups[wk],key=lambda r:(r["cost"],-r["score"],r["program"]))
        cnt=np.array([len(v) for v in groups.values()],float);p=cnt/cnt.sum()
        return rows[0],float(cnt.max()/cnt.sum()),float(-(p*np.log(p+1e-12)).sum()),len(groups)

    def _macro_seed_records(self,pairs,an,dsl,evaluator,stats,behavior_best):
        """
        High-value program templates. They are merely search seeds and must pass
        the exact same execution/verification as enumerated programs.
        """
        I=Expr(T.GRID,"Input",cost=0,family="input")
        seeds=[]

        def E(t,op,args=(),params=(),cost=1,family="misc"):
            return Expr(t,op,tuple(args),tuple(params),cost,family)

        # Crop object templates using ComponentsColor4.
        comps=E(T.OBJECTS,"ComponentsColor4",(I,),cost=1,family="object")
        for sel in ("Largest","Smallest"):
            obj=E(T.OBJECT,sel,(comps,),cost=2,family="object")
            seeds.append(E(T.GRID,"ExtractObject",(obj,),cost=3,family="object"))
            seeds.append(E(T.GRID,"CropObjectFromGrid",(I,obj),cost=3,family="crop"))

        # Geometry + crop
        for op in ("Rot90","Rot180","Rot270","FlipH","FlipV"):
            z=E(T.GRID,op,(I,),cost=1,family="geometry")
            seeds.append(E(T.GRID,"CropNonZero",(z,),cost=2,family="crop"))

        # Symmetric concat
        fh=E(T.GRID,"FlipH",(I,),cost=1,family="geometry")
        fv=E(T.GRID,"FlipV",(I,),cost=1,family="geometry")
        seeds += [
            E(T.GRID,"ConcatH",(I,fh),cost=3,family="copy"),
            E(T.GRID,"ConcatH",(fh,I),cost=3,family="copy"),
            E(T.GRID,"ConcatV",(I,fv),cost=3,family="copy"),
            E(T.GRID,"ConcatV",(fv,I),cost=3,family="copy"),
        ]

        # Count -> construct
        cnt=E(T.INT,"CountObjects",(comps,),cost=2,family="count")
        for c in an.construct_colors[:3]:
            seeds += [
                E(T.GRID,"ConstructRow",(cnt,),params=(c,),cost=4,family="count"),
                E(T.GRID,"ConstructCol",(cnt,),params=(c,),cost=4,family="count"),
                E(T.GRID,"ConstructSquare",(cnt,),params=(c,),cost=5,family="count"),
            ]

        out=[]
        for e in seeds:
            # Only evaluate if all ops exist in this task's DSL.
            names=self._expr_ops(e)
            if not all(n=="Input" or n in evaluator.map for n in names):
                continue
            stats.macro_seed_evaluated+=1
            r=self._evaluate(e,pairs,an,evaluator,stats,behavior_best)
            if r is not None:out.append(r)
        return out

    @staticmethod
    def _expr_ops(e):
        out=[e.op]
        for a in e.args:out.extend(ARCDeepProgramSynthesisEngine._expr_ops(a))
        return out

    def _search_stage(self,stage,pairs,an,dsl,evaluator,stats,behavior_best):
        cfg=self.stage_config[stage];deadline=time.time()+cfg.runtime_s
        pools={t:defaultdict(list) for t in T}
        I=Expr(T.GRID,"Input",cost=0,family="input");pools[T.GRID][0]=[I]
        self._evaluate(I,pairs,an,evaluator,stats,behavior_best)
        prims=sorted(dsl.allowed(stage),key=lambda p:(-an.priors.get(p.family,0),p.cost,p.name))
        exacts={}

        for total in range(1,cfg.max_cost+1):
            if time.time()>=deadline or stats.generated>=cfg.max_programs:break
            family_kept=defaultdict(int)

            for p in prims:
                if p.cost>total:continue
                if family_kept[p.family]>=cfg.family_quota:continue

                for costs in self._splits(total-p.cost,len(p.ins)):
                    lists=[];ok=True
                    for typ,c in zip(p.ins,costs):
                        xs=pools[typ].get(c,[])
                        if not xs:ok=False;break
                        lists.append(self._rank(xs,behavior_best,an,cfg.arg_pool))
                    if not ok:continue

                    made=0
                    for args in itertools.product(*lists):
                        if (
                            made>=cfg.per_primitive_expand
                            or time.time()>=deadline
                            or stats.generated>=cfg.max_programs
                            or family_kept[p.family]>=cfg.family_quota
                        ):break

                        if self._redundant(p,args):
                            stats.syntactic_pruned+=1;continue

                        for params in p.params:
                            e=Expr(p.out,p.name,tuple(args),tuple(params),total,p.family)
                            stats.generated+=1;stats.family_generated[p.family]=stats.family_generated.get(p.family,0)+1
                            r=self._evaluate(e,pairs,an,evaluator,stats,behavior_best)
                            if r is None or behavior_best.get(r.behavior_hash) is not r:continue
                            pools[e.typ][total].append(e);stats.kept+=1;made+=1;family_kept[p.family]+=1
                            if e.typ==T.GRID and r.exact_n==len(pairs):exacts[str(e)]=r;stats.exact_found+=1

            # Global type beam + family diversity.
            for typ in T:
                xs=pools[typ].get(total,[])
                if len(xs)>cfg.beam_per_type:
                    pools[typ][total]=self._diverse_rank(xs,behavior_best,an,cfg.beam_per_type)
        return list(exacts.values())

    def _evaluate(self,e,pairs,an,evaluator,stats,best):
        stats.evaluated+=1;raw=[];ex=0;ps=[];ss=[]
        for p in pairs:
            v=evaluator.eval(e,p["input"])
            if v is None:stats.invalid+=1;return None
            if e.typ==T.GRID:
                if not is_grid(v):stats.invalid+=1;return None
                raw.append(gkey(v));ex+=int(exact(v,p["output"]));ps.append(pixel_similarity(v,p["output"]));ss.append(structural_similarity(v,p["output"]))
            elif e.typ==T.OBJECT:raw.append(("o",v.color,v.cells))
            elif e.typ==T.OBJECTS:raw.append(tuple(("o",o.color,o.cells) for o in v))
            elif e.typ==T.BOX:raw.append(tuple(v))
            elif e.typ==T.MASK:raw.append(("m",tuple(tuple(int(x) for x in row) for row in np.asarray(v,bool).astype(int).tolist())))
            else:raw.append(("i",int(v)))

        bh=hashlib.sha1(repr(tuple(raw)).encode()).hexdigest();prior=an.priors.get(e.family,.04)
        if e.typ==T.GRID:
            er=ex/len(pairs);pix=float(np.mean(ps));st=float(np.mean(ss))
            # Strong output constraint bonus.
            shape_bonus=0.
            if an.output_shape:
                oh,ow=an.output_shape
                shape_bonus=float(all(v is not None and len(v)==oh and len(v[0])==ow for v in [evaluator.eval(e,p["input"]) for p in pairs]))
            score=4.7*er+1.35*pix+1.10*st+.85*prior+.35*shape_bonus-.16*e.cost
            if e.cost>=5 and er==0 and pix<.02 and st<.11:stats.invalid+=1;return None
        else:
            er=pix=st=0.;score=.90*prior-.11*e.cost

        r=EvalRecord(e,ex,er,pix,st,float(score),bh);old=best.get(bh)
        if old is not None:
            better=e.cost<old.expr.cost or (e.cost==old.expr.cost and r.score>old.score)
            if not better:stats.behavior_dedup+=1;return None
            stats.behavior_dedup+=1
        best[bh]=r;return r

    @staticmethod
    def _rank(xs,best,an,n):
        lk={str(r.expr):r for r in best.values()}
        return sorted(xs,key=lambda e:(-(lk[str(e)].score if str(e) in lk else -999),-an.priors.get(e.family,0),e.cost,str(e)))[:n]

    @staticmethod
    def _diverse_rank(xs,best,an,n):
        lk={str(r.expr):r for r in best.values()}
        buckets=defaultdict(list)
        for e in xs:buckets[e.family].append(e)
        for fam in buckets:
            buckets[fam]=sorted(buckets[fam],key=lambda e:(-(lk[str(e)].score if str(e) in lk else -999),e.cost,str(e)))
        out=[]
        fams=sorted(buckets,key=lambda f:-an.priors.get(f,0))
        while len(out)<n and fams:
            new=[]
            for fam in fams:
                if buckets[fam]:
                    out.append(buckets[fam].pop(0))
                    if len(out)>=n:break
                if buckets[fam]:new.append(fam)
            fams=new
        return out

    @staticmethod
    def _splits(total,n):
        if n==0:
            if total==0:yield()
        elif n==1:yield(total,)
        else:
            for x in range(total+1):
                for z in ARCDeepProgramSynthesisEngine._splits(total-x,n-1):yield(x,)+z

    @staticmethod
    def _redundant(p,args):
        if len(args)==1:
            a=args[0]
            if (p.name,a.op) in {
                ("FlipH","FlipH"),("FlipV","FlipV"),("Transpose","Transpose"),
                ("Rot180","Rot180"),("Rot90","Rot270"),("Rot270","Rot90")
            }:return True
            if p.name=="CropNonZero" and a.op=="CropNonZero":return True
            if p.name=="OutlineNonZero" and a.op=="OutlineNonZero":return True
        if p.name in {"Overlay","Intersection","Xor","MaskAnd","MaskOr","MaskXor"} and len(args)==2 and str(args[0])>str(args[1]):return True
        if len(args)==2 and str(args[0])==str(args[1]) and p.name in {"Difference","Xor","MaskXor"}:return True
        return False

    def _loo_validate(self,pairs,qlora_guidance):
        """
        Expensive but useful symbolic generalization evidence.
        Uses a reduced FAST budget independently for each held-out demo.
        """
        cfg=dict(self.stage_config)
        fast=cfg["fast"]
        small=StageConfig(
            max_cost=min(fast.max_cost,4),
            beam_per_type=min(fast.beam_per_type,140),
            max_programs=min(fast.max_programs,7000),
            runtime_s=min(fast.runtime_s,1.5),
            arg_pool=min(fast.arg_pool,70),
            per_primitive_expand=min(fast.per_primitive_expand,700),
            family_quota=min(fast.family_quota,100),
        )
        child=ARCDeepProgramSynthesisEngine({**cfg,"fast":small},stop_if_unanimous_exact=True)
        oks=[];agreements=[]
        for i,p in enumerate(pairs):
            train=[q for j,q in enumerate(pairs) if j!=i]
            r=child.solve(train,p["input"],stage="fast",qlora_guidance=qlora_guidance,loo_validate=False)
            oks.append(int(exact(r.get("candidate"),p["output"])))
            agreements.append(float(r.get("candidate_agreement",0.0)))
        return {
            "n":len(oks),
            "correct":int(sum(oks)),
            "accuracy":float(np.mean(oks)) if oks else 0.0,
            "mean_agreement":float(np.mean(agreements)) if agreements else 0.0,
        }

    @staticmethod
    def _validate(pairs,test):
        if not pairs:raise ValueError("Need >=1 train pair")
        for i,p in enumerate(pairs):
            if not is_grid(p.get("input")) or not is_grid(p.get("output")):raise ValueError(f"Invalid train pair {i}")
        if not is_grid(test):raise ValueError("Invalid test input")


# =============================================================================
# ROUTER FEATURE ADAPTER
# =============================================================================

def symbolic_result_to_features(result,prefix="symbolic"):
    stats=result.get("stats",{}) or {};best=result.get("best_cost");second=result.get("second_best_cost")
    loo=result.get("loo",{}) or {}
    out={
        f"{prefix}_available":float(result.get("candidate") is not None),
        f"{prefix}_best_train_fit":float(result.get("num_exact_programs",0)>0),
        f"{prefix}_exact_programs":float(result.get("num_exact_programs",0)),
        f"{prefix}_unique_outputs":float(result.get("unique_test_outputs",0)),
        f"{prefix}_output_top_share":float(result.get("candidate_agreement",0.0)),
        f"{prefix}_hypothesis_entropy":float(result.get("hypothesis_entropy",0.0)),
        f"{prefix}_best_complexity":float(best if best is not None else 99),
        f"{prefix}_second_complexity":float(second if second is not None else 99),
        f"{prefix}_complexity_margin":float(second-best if second is not None and best is not None else 0.),
        f"{prefix}_runtime_s":float(result.get("runtime_s",0.0)),
        f"{prefix}_generated":float(stats.get("generated",0)),
        f"{prefix}_evaluated":float(stats.get("evaluated",0)),
        f"{prefix}_invalid":float(stats.get("invalid",0)),
        f"{prefix}_behavior_dedup":float(stats.get("behavior_dedup",0)),
        f"{prefix}_syntactic_pruned":float(stats.get("syntactic_pruned",0)),
        f"{prefix}_exact_found":float(stats.get("exact_found",0)),
        f"{prefix}_macro_seed_evaluated":float(stats.get("macro_seed_evaluated",0)),
        f"{prefix}_loo_accuracy":float(loo.get("accuracy",0.0)),
        f"{prefix}_loo_mean_agreement":float(loo.get("mean_agreement",0.0)),
        f"{prefix}_loo_n":float(loo.get("n",0)),
    }
    for fam,v in (result.get("family_priors",{}) or {}).items():out[f"{prefix}_prior_{fam}"]=float(v)
    return out


# =============================================================================
# CLI
# =============================================================================

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--task_json",required=True)
    ap.add_argument("--stage",choices=["auto","fast","medium","deep","ultra"],default="auto")
    ap.add_argument("--test_index",type=int,default=None)
    ap.add_argument("--guidance_json",default=None)
    ap.add_argument("--loo",action="store_true")
    ap.add_argument("--output_json",default=None)
    a=ap.parse_args()
    task=json.loads(Path(a.task_json).read_text(encoding="utf-8"))
    guidance=json.loads(Path(a.guidance_json).read_text(encoding="utf-8")) if a.guidance_json else None
    engine=ARCDeepProgramSynthesisEngine()
    if a.test_index is None:r=engine.solve_task(task,a.stage,guidance,a.loo)
    else:r=engine.solve(task["train"],task["test"][a.test_index]["input"],a.stage,guidance,a.loo)
    txt=json.dumps(r,ensure_ascii=False,indent=2);print(txt)
    if a.output_json:Path(a.output_json).write_text(txt,encoding="utf-8")

if __name__=="__main__":main()
