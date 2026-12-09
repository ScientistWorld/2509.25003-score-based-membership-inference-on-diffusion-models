"""Compatibility shim: the target architecture now lives in data/target_model.py."""
from data.target_model import ResBlock, TinyUNet, sinusoidal_embedding  # noqa: F401
