"""Portable MoE computation with the fused checkpoint's packed weight layout."""
import torch
import torch.nn.functional as F


def torch_moe(hidden, routing_weights, selected_experts, gate, up, down):
    # All experts compute the small action sequence in batched GEMMs. No weight
    # conversion, token dispatch kernels or Triton driver is needed.
    intermediate = F.silu(hidden @ gate.transpose(-1, -2)) * (hidden @ up.transpose(-1, -2))
    outputs = intermediate @ down.transpose(-1, -2)  # experts, tokens, hidden
    weights = routing_weights.new_zeros(hidden.shape[0], gate.shape[0])
    weights = weights.scatter_add(1, selected_experts, routing_weights)
    return torch.einsum("end,ne->nd", outputs, weights)
