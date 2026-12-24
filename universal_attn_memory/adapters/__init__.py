# SPDX-License-Identifier: Apache-2.0
"""Serving-stack adapters for Sinter (HF transformers, PyTorch, vLLM, SGLang)."""

from .hf_transformers import (
    HFModelSinterHandle,
    attach_hf_model,
    calibrate_hf_model,
    discover_hf_layers,
    project_residual_rows_for_hf_layer,
)
from .vllm_sglang import (
    VLLMSGLangSinterAdapter,
    sglang_integration_snippet,
    vllm_integration_snippet,
)

__all__ = [
    "HFModelSinterHandle",
    "VLLMSGLangSinterAdapter",
    "attach_hf_model",
    "calibrate_hf_model",
    "discover_hf_layers",
    "project_residual_rows_for_hf_layer",
    "sglang_integration_snippet",
    "vllm_integration_snippet",
]
