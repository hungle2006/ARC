#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
meta_router_runtime_DEEP_V4.py

Runtime loader for routers trained by train_meta_router_DEEP_V4.py.
"""

from pathlib import Path
from typing import Dict, Any, Tuple, List
import joblib
import numpy as np
import pandas as pd


def _prob(model,X):
    p=model.predict_proba(X)
    return np.asarray(p[:,1] if p.ndim>1 else p,float)


def _cal(method,cal,p):
    p=np.asarray(p,float)
    if method=="raw" or cal is None:return np.clip(p,0,1)
    if method=="platt":
        eps=1e-6
        z=np.log(np.clip(p,eps,1-eps)/(1-np.clip(p,eps,1-eps))).reshape(-1,1)
        return cal.predict_proba(z)[:,1]
    if method=="isotonic":return np.asarray(cal.predict(p),float)
    raise ValueError(method)


class MetaRouterRuntimeV4:
    def __init__(self,root):
        self.root=Path(root)
        self.cache={}

    def available_stages(self)->List[str]:
        return sorted(p.parent.name for p in self.root.glob("*/router.joblib"))

    def load(self,stage):
        if stage not in self.cache:
            p=self.root/stage/"router.joblib"
            if not p.exists():raise FileNotFoundError(p)
            self.cache[stage]=joblib.load(p)
        return self.cache[stage]

    def stage_info(self,stage)->Dict[str,Any]:
        b=self.load(stage)
        return {
            "stage":stage,
            "architecture":b.get("architecture"),
            "threshold":float(b.get("threshold",0.5)),
            "decision_mode":b.get("decision_mode"),
            "n_features":len(b.get("feature_columns",[])),
            "member_names":b.get("member_names",[]),
        }

    def _frame(self,b,feature_dict):
        cols=b["feature_columns"]
        row={}
        missing=[]
        for c in cols:
            short=c[len("feature_"):] if c.startswith("feature_") else c
            if c in feature_dict:row[c]=feature_dict[c]
            elif short in feature_dict:row[c]=feature_dict[short]
            else:row[c]=np.nan;missing.append(c)
        return pd.DataFrame([row],columns=cols),missing

    def predict(self,stage,feature_dict,return_details=False):
        b=self.load(stage);X,missing=self._frame(b,feature_dict)
        if b["architecture"]=="softvote_top3":
            raw=np.array([float(np.mean([_prob(m,X)[0] for m in b["models"]]))])
            p=_cal(b["ensemble_calibration"],b["ensemble_calibrator"],raw)
        else:
            raw=_prob(b["model"],X)
            p=_cal(b["calibration"],b["calibrator"],raw)
        prob=float(p[0]);thr=float(b["threshold"]);decision=bool(prob>=thr)
        if return_details:
            return {
                "stage":stage,"probability":prob,"threshold":thr,
                "decision":decision,"architecture":b["architecture"],
                "missing_features":missing,
            }
        return prob,decision

    def predict_many(self,stage,rows):
        return [self.predict(stage,r,return_details=True) for r in rows]
