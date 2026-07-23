

from collections.abc import Callable

import torch
from torch.nn.attention.flex_attention import AuxRequest, flex_attention

from dms.cache import DMSCombinedCacheLayer
from dms.logging import get_logger

logger = get_logger("AttentionPrefill")




def rewrite_cache_in_left_padding_style(
    compressed_attention_mask: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    eviction_info: torch.Tensor,
):
    pass


@torch.compile()
def _rewrite_cache_in_left_padding_style_aux(
    compressed_attention_mask: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    eviction_info: torch.Tensor,
    heads_kv: int,
    head_dim: int,
    new_space_size: int,
):
    pass




def wrapped_flex_attention(query, key, value, score_mod, scale, enable_gqa):
    pass


@torch.compile()
def compiled_flex_attention(*args, **kwargs):
    pass


def get_mask(
    dms_window_size: int,
    compressed_attention_mask: torch.Tensor,
    q_seq_len: int,
    gqa_factor: int,
    flex_attention_fn: Callable,
):
    pass


def dms_prefill_flex(
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    decisions: torch.Tensor,
    attn_mask: torch.Tensor,
    cache: DMSCombinedCacheLayer,
    attn_scaling: float,
    flash_attn_fn: Callable,
    q_flash: torch.Tensor,
    flex_attention_fn: Callable = compiled_flex_attention,
):
    pass


def dms_run_prefill_flex(
    q_flash: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    decisions: torch.Tensor,
    attn_mask: torch.Tensor,
    cache: DMSCombinedCacheLayer,
    attn_scaling: float,
    flash_attn_fn: Callable,
    flex_attention_fn: Callable = compiled_flex_attention,
):
    pass
