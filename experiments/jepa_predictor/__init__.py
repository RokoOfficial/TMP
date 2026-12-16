"""Experimental JEPA-inspired latent predictor for TMP.

This is a deterministic research scaffold, NOT an implementation of JEPA
and not a neural world model. It provides a replaceable interface for
later V-JEPA 2-AC integration.
"""
from .predictor import LatentStateEncoder, TransitionPredictor, CandidatePlanner

__all__ = ["LatentStateEncoder", "TransitionPredictor", "CandidatePlanner"]
