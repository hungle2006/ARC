#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
adaptive_routing_policy_DEEP_V4.py

Small policy layer around MetaRouterRuntimeV4.
It decides WHICH expensive stages are worth running.
It does not itself execute QLoRA/D4/color/program synthesis.
"""

class AdaptiveRoutingPolicyV4:
    def __init__(self,router_runtime):
        self.r=router_runtime
        self.available=set(self.r.available_stages())

    def _ask(self,stage,features):
        if stage not in self.available:
            return None
        return self.r.predict(stage,features,return_details=True)

    def initial_decisions(self,features):
        """
        Features available:
          static + symbolic FAST + QLoRA original/cheap.
        """
        out={}
        for stage in (
            "symbolic_fast_correct",
            "qlora_cheap_correct",
            "symbolic_deep_gain",
            "d4_gain",
        ):
            x=self._ask(stage,features)
            if x is not None:out[stage]=x
        return out

    def after_deep(self,features):
        """
        Features may now include symbolic_deep_*.
        """
        out={}
        x=self._ask("symbolic_ultra_gain",features)
        if x is not None:out["symbolic_ultra_gain"]=x
        return out

    def before_color(self,features):
        """
        Features may include deep/ultra symbolic and full D4 evidence.
        """
        out={}
        x=self._ask("color_gain",features)
        if x is not None:out["color_gain"]=x
        return out

    def before_ttt(self,features):
        out={}
        x=self._ask("ttt_gain",features)
        if x is not None:out["ttt_gain"]=x
        return out
