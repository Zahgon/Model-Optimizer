

import functools
from enum import Enum
from typing import Any

import torch
from transformers import CacheLayerMixin
from transformers.cache_utils import Cache

from dms.cache_paged import DMSPagedCacheLayer



class DMSContCacheLayer(CacheLayerMixin):

    def __init__(
        self,
        dms_window_size: int,
        max_context_length: int,
        block_size: int = 256,
        growth_factor: float = 1.5,
        accommodate_min_initial_context_length: int = 4096,
        disable_eviction: bool = False,
    ):
        """Initialize contiguous cache layer."""
        super().__init__()
        self.dms_window_size = dms_window_size
        self.max_context_length = max_context_length
        self.block_size = block_size
        self.growth_factor = growth_factor
        self.min_initial_context_length = accommodate_min_initial_context_length
        self.disable_eviction = disable_eviction

        self.key_cache = None
        self.value_cache = None
        self.eviction_info = None
        self.cache_seq_lengths = None
        self.cumulative_length = 0

        self.device = None

    def offload(self):
        pass

    def prefetch(self):
        pass

    def reset(self):
        """Reset cache to uninitialized state."""
        self.key_cache = None
        self.value_cache = None
        self.eviction_info = None
        self.cache_seq_lengths = None
        self.cumulative_length = 0

    def reorder_cache(self, beam_idx: torch.LongTensor):
        """Reorder cache for beam search (not supported)."""
        raise NotImplementedError("Beam search is not supported")

    def lazy_initialization(self, key_states: torch.Tensor):
        """Lazy initialization placeholder."""
        return None

    def update(self):
        """Update cache (not implemented for contiguous cache)."""
        raise NotImplementedError("update method is not implemented")

    def is_initialized(self) -> bool:
        """Check if the cache has been initialized."""
        return self.key_cache is not None

    def replace(
        self, key_states: torch.Tensor, value_states: torch.Tensor, cache_kwargs: dict[str, Any]
    ):
        """Replace the entire cache contents."""
        if self.device is None:
            self.device = key_states.device
        eviction_info = cache_kwargs["eviction_info"]
        seq_lengths = cache_kwargs["sequence_lengths"]
        cumulative_length = cache_kwargs["cumulative_length"]

        assert key_states is not None, "key_states is None"
        assert value_states is not None, "value_states is None"
        assert eviction_info is not None, "eviction_info is None"
        assert seq_lengths is not None, "seq_lengths is None"

        self.cumulative_length = cumulative_length
        self.key_cache = key_states
        self.value_cache = value_states
        self.eviction_info = eviction_info
        self.cache_seq_lengths = seq_lengths

    def get_cache(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Get the cached key, value, sequence lengths, and eviction info."""
        return (
            self.key_cache,
            self.value_cache,
            self.cache_seq_lengths,
            self.eviction_info,
        )

    def get_mask_sizes(self, cache_position: torch.Tensor) -> tuple[int, int]:
        pass

    def get_seq_length(self) -> int:
        """Returns the sequence length of the cached states."""
        return self.cumulative_length

    def get_max_cache_shape(self) -> int:
        pass




class Mode(Enum):

    START = 0
    PREFILL = 1
    INFERENCE = 2


class DMSCombinedCacheLayer(CacheLayerMixin):

    def __init__(
        self,
        dms_window_size: int,
        max_context_length: int,
        block_size: int = 256,
        growth_factor: float = 1.5,
        accommodate_min_initial_context_length: int = 4096,
        disable_eviction: bool = False,
    ):
        """Initialize combined cache with contiguous and paged sub-caches."""
        super().__init__()
        self.dms_window_size = dms_window_size
        self.block_size = block_size
        self.disable_eviction = disable_eviction
        self.paged_cache = DMSPagedCacheLayer(
            dms_window_size=dms_window_size,
            max_context_length=max_context_length,
            block_size=block_size,
            growth_factor=growth_factor,
            accommodate_min_initial_context_length=accommodate_min_initial_context_length,
            disable_eviction=True,
        )  # For prefill & inference
        self.cont_cache = DMSContCacheLayer(
            dms_window_size=dms_window_size,
            max_context_length=max_context_length,
            block_size=block_size,
            growth_factor=growth_factor,
            accommodate_min_initial_context_length=accommodate_min_initial_context_length,
            disable_eviction=True,
        )  # For prefill

        self.max_context_length = max_context_length

        self.current_mode = Mode.START
        self.cumulative_length = 0

    def offload(self):
        pass

    def prefetch(self):
        pass

    def reset(self):
        """Reset both sub-caches and return to start mode."""
        self.paged_cache.reset()
        self.cont_cache.reset()
        self.current_mode = Mode.START
        self.cumulative_length = 0

    def reorder_cache(self, beam_idx: torch.LongTensor):
        """Reorder cache for beam search (not supported)."""
        raise NotImplementedError("Beam search is not supported")

    def lazy_initialization(self, key_states: torch.Tensor):
        """Lazy initialization placeholder."""
        return None

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        cache_kwargs: dict[str, Any],
    ):
        """Update the cache with new key-value states and eviction info."""
        assert self.current_mode != Mode.START

        batch, head, seq_len, _head_dim = key_states.size()
        seq_lengths = cache_kwargs["sequence_lengths"]
        eviction_info = cache_kwargs["eviction_info"]
        cumulative_length = cache_kwargs["cumulative_length"]
        self.cumulative_length += cumulative_length

        assert value_states.size() == key_states.size(), (
            f"value_states.size: {value_states.size()} != key_states.size: {key_states.size()}"
        )
        assert seq_lengths is None or seq_lengths.size() == (batch, head), (
            f"seq_lengths.size: {seq_lengths.size()} != (batch, head): {(batch, head)}"
        )
        assert eviction_info.size() == (
            batch,
            head,
            seq_len,
        ), (
            f"eviction info size: {eviction_info.size()} should be {(batch, head, seq_len)}"
        )  # Eviction info is right shifted by 1

        if self.current_mode == Mode.PREFILL:
            assert seq_lengths is not None

            keys_recent = key_states[:, :, -self.cont_cache.dms_window_size :, :]
            keys_to_paged_cache = key_states[:, :, : -self.cont_cache.dms_window_size, :]

            values_recent = value_states[:, :, -self.cont_cache.dms_window_size :, :]
            values_to_paged_cache = value_states[:, :, : -self.cont_cache.dms_window_size, :]

            eviction_info_recent = eviction_info[..., -self.cont_cache.dms_window_size :]

            seq_lengths_recent = torch.clamp(seq_lengths, max=self.cont_cache.dms_window_size)
            seq_lengths_to_paged_cache = (seq_lengths - self.cont_cache.dms_window_size).clamp(
                min=0
            )


            cumulative_length_to_paged_cache = keys_to_paged_cache.shape[2]

            if cumulative_length_to_paged_cache > 0 and seq_lengths_to_paged_cache.max() > 0:
                self.paged_cache.fast_update_ignore_eviction(
                    key_states=keys_to_paged_cache,
                    value_states=values_to_paged_cache,
                    sequence_lengths=seq_lengths_to_paged_cache,
                )

            self.cont_cache.replace(
                key_states=keys_recent,
                value_states=values_recent,
                cache_kwargs={
                    "eviction_info": eviction_info_recent,
                    "sequence_lengths": seq_lengths_recent,
                    "cumulative_length": keys_recent.shape[2],
                },
            )
        elif self.current_mode == Mode.INFERENCE:
            assert seq_lengths is None, "seq_lengths is not None in inference mode"
            assert cumulative_length == 1, f"cumulative_length: {cumulative_length} != 1"
            assert self.cont_cache.cumulative_length == 0

            self.paged_cache.update(
                key_states=key_states,
                value_states=value_states,
                cache_kwargs={
                    "eviction_info": eviction_info,
                    "sequence_lengths": None,
                    "cumulative_length": 1,
                },
            )
        else:
            raise ValueError(f"Invalid mode: {self.current_mode}")

    def prefill_mode(self):
        """Switch to prefill mode."""
        if self.current_mode == Mode.PREFILL:
            pass
        elif self.current_mode == Mode.INFERENCE:
            raise NotImplementedError("Cannot revert to prefill mode from inference mode")
        elif self.current_mode == Mode.START:
            pass
        else:
            raise ValueError(f"Invalid mode: {self.current_mode}")

        self.paged_cache.enable_prefill_mode()
        self.current_mode = Mode.PREFILL

    def inference_mode(self):
        """Switch to inference mode."""
        if self.current_mode == Mode.INFERENCE:
            pass
        elif self.current_mode == Mode.PREFILL:
            key_states, value_states, seq_lengths, eviction_info = self.cont_cache.get_cache()

            self.current_mode = Mode.INFERENCE

            self.paged_cache.disable_prefill_mode(disable_eviction=self.disable_eviction)

            self.paged_cache.update(
                key_states=key_states,
                value_states=value_states,
                cache_kwargs={
                    "eviction_info": eviction_info,
                    "sequence_lengths": seq_lengths,
                    "cumulative_length": self.cont_cache.cumulative_length,
                },
            )
            self.cont_cache.reset()

        elif self.current_mode == Mode.START:
            self.current_mode = Mode.INFERENCE
        else:
            raise ValueError(f"Invalid mode: {self.current_mode}")

    def start_mode(self):
        """Assert that the cache is in start mode."""
        assert self.current_mode == Mode.START, (
            f"current_mode: {self.current_mode} is not Mode.START"
        )

    def get_recent_cache(self):
        pass

    def get_recent_cache_csize(self):
        pass

    def get_paged_cache_csize(self):
        pass

    def get_paged_cache(self):
        pass

    def is_inference_mode(self):
        """Check if in inference mode."""
        return self.current_mode == Mode.INFERENCE

    def is_prefill_mode(self):
        """Check if in prefill mode."""
        return self.current_mode == Mode.PREFILL

    def is_start_mode(self):
        pass

    def get_mask_sizes(self, cache_position: torch.Tensor) -> tuple[int, int]:
        pass

    def get_seq_length(self) -> int:
        """Returns the sequence length of the cached states."""
        return self.cumulative_length

    def get_max_cache_shape(self) -> int:
        pass




class DMSCache(Cache):

    def __init__(
        self,
        dms_window_size: int,
        max_context_length: int,
        offloading: bool = False,
        offload_only_non_sliding: bool = False,
        accommodate_min_initial_context_length: int = 4096,
        disable_eviction: bool = False,
        block_size: int = 256,
    ):
        """Initialize the DMS cache."""
        super().__init__(
            layer_class_to_replicate=functools.partial(
                DMSCombinedCacheLayer,
                dms_window_size=dms_window_size,
                max_context_length=max_context_length,
                accommodate_min_initial_context_length=accommodate_min_initial_context_length,
                disable_eviction=disable_eviction,
                block_size=block_size,
            ),
            offloading=offloading,
            offload_only_non_sliding=offload_only_non_sliding,
        )

        self.current_mode = Mode.START

    def to_legacy_cache(self) -> tuple[tuple[torch.Tensor, torch.Tensor]]:
        """Convert to legacy cache format (not supported)."""
        raise NotImplementedError("Not Supported")

    def _match_single_layer_mode(self, layer: DMSCombinedCacheLayer):
        if self.current_mode == Mode.PREFILL:
            layer.prefill_mode()
        elif self.current_mode == Mode.INFERENCE:
            layer.inference_mode()
        elif self.current_mode == Mode.START:
            layer.start_mode()
        else:
            raise ValueError(f"Invalid mode: {self.current_mode}")

    def _match_all_layers_mode(self):
        for layer in self.layers:
            assert isinstance(layer, DMSCombinedCacheLayer)
            self._match_single_layer_mode(layer)

    def prefill_mode(self):
        """Set all layers to prefill mode."""
        self.current_mode = Mode.PREFILL
        self._match_all_layers_mode()

    def inference_mode(self):
        """Set all layers to inference mode."""
        self.current_mode = Mode.INFERENCE
        self._match_all_layers_mode()

    def is_prefill_mode(self):
        """Check if in prefill mode."""
        return self.current_mode == Mode.PREFILL

    def is_inference_mode(self):
        """Check if in inference mode."""
        return self.current_mode == Mode.INFERENCE

    def is_start_mode(self):
        pass

    @classmethod
    def from_legacy_cache(cls, past_key_values: tuple[tuple[torch.Tensor, torch.Tensor]]):
        """Create from legacy cache (not supported)."""
        raise NotImplementedError("Not Supported")

    def early_initialization(
        self,
        batch_size: int,
        num_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ):
        pass

    def __iter__(self):
        raise NotImplementedError("Not Supported")

    def __getitem__(self, layer_idx: int):
        while layer_idx >= len(self.layers):
            self.layers.append(self.layer_class_to_replicate())
            self._match_single_layer_mode(self.layers[-1])
        return self.layers[layer_idx]

    def __setitem__(self, layer_idx: int, value: DMSCombinedCacheLayer):
        while layer_idx >= len(self.layers):
            self.layers.append(self.layer_class_to_replicate())
            self._match_single_layer_mode(self.layers[-1])
        self.layers[layer_idx] = value
        self._match_single_layer_mode(self.layers[layer_idx])

    def get_cr(self, get_per_layer_cr: bool = False) -> float | tuple[float, list[float]]:
        """Compute the compression ratio across all cache layers."""
        per_elem = []
        for layer in self.layers:
            assert isinstance(layer, DMSCombinedCacheLayer)
            cum_seq_len = layer.get_seq_length()
            if layer.paged_cache.cache_seq_lengths is None:
                return 1.0
            sizes = layer.paged_cache.cache_seq_lengths.cpu()

            frac = sizes / max(cum_seq_len, 1)
            per_elem.append(frac)

        per_elem = torch.stack(per_elem, dim=0)
        total_cr = 1 / per_elem.mean()

        if get_per_layer_cr:
            per_layer_cr = 1 / per_elem.mean(dim=-1)
            return total_cr.item(), per_layer_cr.tolist()
        else:
            return total_cr.item()
