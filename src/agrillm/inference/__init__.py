"""
AgriLLM Inference Package

The HTTP server lives in agrillm.inference.server and is intentionally NOT imported
here, so the core package works without FastAPI installed.
"""

from agrillm.inference.generator import AgriGenerator

__all__ = ["AgriGenerator"]
