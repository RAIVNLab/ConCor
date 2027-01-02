"""Exact key-padding removal to enable PyTorch Flash SDPA on long bidirectional sequences.

Queries keep their original positions and padding; only masked K/V rows are removed.
The dense masked softmax and this operation have identical mathematical semantics.
Floating-point reductions can differ by normal BF16 kernel rounding.
"""
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel


def flash_key_padding_attention(module, query, key, value, attention_mask,
                                dropout=0., scaling=None, is_causal=None, **kwargs):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    if (query.device.type!='cuda' or query.shape[2]<=2048 or dropout!=0.
        or is_causal is not False or attention_mask is None
        or attention_mask.dtype!=torch.bool or attention_mask.shape[1:3]!=(1,1)):
        return sdpa_attention_forward(module,query,key,value,attention_mask,
                                      dropout=dropout,scaling=scaling,is_causal=is_causal,**kwargs)
    results=[]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        # unbind has ONE stack backward. Repeated query[i:i+1] slicing would
        # allocate/zero a full-batch gradient B times, producing O(B^2) traffic.
        for q,k,v,mask in zip(query.unbind(0),key.unbind(0),value.unbind(0),attention_mask.unbind(0)):
            valid=mask[0,0].nonzero().flatten()
            k=k.index_select(1,valid).unsqueeze(0)
            v=v.index_select(1,valid).unsqueeze(0)
            results.append(torch.nn.functional.scaled_dot_product_attention(
                q.unsqueeze(0),k,v,attn_mask=None,dropout_p=0.,is_causal=False,
                scale=scaling,enable_gqa=query.shape[1]!=key.shape[1]))
    return torch.cat(results).transpose(1,2).contiguous(),None


def install(text_model, name="gam_sdpa", function=flash_key_padding_attention):
    """Select a private backend only on GAM language attention modules."""
    from copy import copy

    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    ALL_ATTENTION_FUNCTIONS.register(name, function)
    for layer in text_model.layers:
        if layer.layer_type == "full_attention":
            layer.self_attn.config = copy(layer.self_attn.config)
            layer.self_attn.config._attn_implementation = name
