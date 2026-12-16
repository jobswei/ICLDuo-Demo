from __future__ import annotations
from collections.abc import Callable, Sequence
from typing import Any
import torch
import einops
from torch import nn
from einops import rearrange
from ..models.wan_video_dit import WanModel, sinusoidal_embedding_1d
from ..models.iclduo_dit import WanVideoTransferDiT


def model_fn_wan_video(dit: WanModel,
                       latents: torch.Tensor | None = None,
                       timestep: torch.Tensor | None = None,
                       context: torch.Tensor | None = None,
                       fuse_vae_embedding_in_latents: bool = False,
                       batch_size_per_device: int = 1,
                       num_views: int = 1,
                       self_attention_mask: torch.Tensor | None = None,
                       **kwargs) -> torch.Tensor:
    clean_frames = int(fuse_vae_embedding_in_latents)
    if dit.seperated_timestep and clean_frames:
        num_tokens_per_frame = latents.shape[3] // dit.patch_size[1] * (
            latents.shape[4] // dit.patch_size[2])
        timestep_values = timestep.reshape(-1)
        if timestep_values.numel() == 1:
            timestep = torch.cat([
                torch.zeros((clean_frames, num_tokens_per_frame),
                            dtype=latents.dtype,
                            device=latents.device),
                torch.ones((latents.shape[2] - clean_frames, num_tokens_per_frame),
                           dtype=latents.dtype,
                           device=latents.device) * timestep
            ]).flatten()
            time_emb = dit.time_embedding(
                sinusoidal_embedding_1d(dit.freq_dim, timestep).unsqueeze(0))
            time_mod = dit.time_projection(time_emb).unflatten(2, (6, dit.dim))
        else:
            batch_size = timestep_values.shape[0]
            zeros = torch.zeros((batch_size, clean_frames, num_tokens_per_frame),
                                dtype=latents.dtype,
                                device=latents.device)
            ones = torch.ones(
                (batch_size, latents.shape[2] - clean_frames, num_tokens_per_frame),
                dtype=latents.dtype,
                device=latents.device) * timestep_values[:, None, None]
            per_token_timestep = torch.cat([zeros, ones], dim=1)
            time_emb = dit.time_embedding(
                sinusoidal_embedding_1d(dit.freq_dim, per_token_timestep.reshape(-1)))
            time_emb = time_emb.reshape(batch_size, -1, dit.dim)
            time_mod = dit.time_projection(time_emb).unflatten(2, (6, dit.dim))
    else:
        time_emb = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep))
        time_mod = dit.time_projection(time_emb).unflatten(1, (6, dit.dim))
    if context is not None:
        context = dit.text_embedding(context)
    hidden_states = latents
    if context is not None and hidden_states.shape[0] != context.shape[0]:
        if hidden_states.shape[0] == context.shape[0] * num_views:
            context = context.repeat_interleave(num_views, dim=0)
        else:
            hidden_states = torch.cat([hidden_states] * context.shape[0], dim=0)
    if context is not None and timestep.shape[0] != context.shape[0]:
        timestep = torch.cat([timestep] * context.shape[0], dim=0)
    if num_views <= 0:
        raise ValueError(f'num_views must be positive, got {num_views}')
    batch_size = batch_size_per_device
    hidden_states = dit.patchify(hidden_states)
    num_frames, height, width = hidden_states.shape[2:]
    hidden_states = rearrange(hidden_states, 'b c f h w -> b (f h w) c').contiguous()
    freqs = torch.cat([
        dit.freqs[0][:num_frames].view(num_frames, 1, 1, -1).expand(
            num_frames, height, width, -1), dit.freqs[1][:height].view(
                1, height, 1, -1).expand(num_frames, height, width, -1),
        dit.freqs[2][:width].view(1, 1, width, -1).expand(num_frames, height, width, -1)
    ],
                      dim=-1).reshape(num_frames * height * width, 1,
                                      -1).to(hidden_states.device)
    block_kwargs = {
        'self_attention_mask': self_attention_mask
    } if self_attention_mask is not None else {}
    for block in dit.blocks:
        hidden_states = block(hidden_states, context, time_mod, freqs, num_frames,
                              batch_size, **block_kwargs)
    hidden_states = dit.head(hidden_states, time_emb)
    hidden_states = dit.unpatchify(hidden_states, (num_frames, height, width))
    return hidden_states


def _source_attention_forward(norm: torch.nn.Module, attention: torch.nn.Module,
                              hidden_states: torch.Tensor, source_tokens: torch.Tensor,
                              freqs: torch.Tensor, source_freqs: torch.Tensor,
                              source_mask: torch.Tensor | None) -> torch.Tensor:
    return hidden_states + attention(norm(hidden_states), source_tokens, freqs,
                                     source_freqs, source_mask)


def model_fn_wan_video_transfer(dit: WanVideoTransferDiT,
                                latents: torch.Tensor | None = None,
                                timestep: torch.Tensor | None = None,
                                context: torch.Tensor | None = None,
                                icl_latents: torch.Tensor | None = None,
                                icl_padding_mask: torch.Tensor | None = None,
                                icl_dino_tokens: torch.Tensor | None = None,
                                icl_dino_padding_mask: torch.Tensor | None = None,
                                icl_dino_time_indices: torch.Tensor | None = None,
                                fuse_vae_embedding_in_latents: bool = False,
                                batch_size_per_device: int = 1,
                                num_views: int = 1,
                                **kwargs) -> torch.Tensor:
    if icl_latents is not None:
        latents = dit.fuse_demo_latents(latents, icl_latents, icl_padding_mask)
    if icl_dino_tokens is None:
        return model_fn_wan_video(
            dit=dit,
            latents=latents,
            timestep=timestep,
            context=context,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
            batch_size_per_device=batch_size_per_device,
            num_views=num_views,
            **kwargs)
    pooled_source_tokens = dit.pool_dino_tokens(
        icl_dino_tokens.to(dtype=dit.dino_projector[0].weight.dtype))
    source_tokens = dit.dino_projector(pooled_source_tokens)
    tokens_per_frame = dit.dino_grid[0] * dit.dino_grid[1]
    if icl_dino_time_indices is None:
        num_dino_frames = source_tokens.shape[1] // tokens_per_frame
        icl_dino_time_indices = torch.arange(num_dino_frames) // 4
    source_freqs = dit.build_source_freqs(icl_dino_time_indices, latents.device)
    source_mask = None
    if icl_dino_padding_mask is not None:
        source_mask = (~icl_dino_padding_mask).to(device=latents.device)
        source_mask = source_mask.repeat_interleave(tokens_per_frame, dim=1)[:, None]
    if dit.seperated_timestep and fuse_vae_embedding_in_latents:
        num_tokens_per_frame = latents.shape[3] // dit.patch_size[1] * (
            latents.shape[4] // dit.patch_size[2])
        timestep_values = timestep.reshape(-1)
        if timestep_values.numel() == 1:
            timestep = torch.cat([
                torch.zeros((1, num_tokens_per_frame),
                            dtype=latents.dtype,
                            device=latents.device),
                torch.ones((latents.shape[2] - 1, num_tokens_per_frame),
                           dtype=latents.dtype,
                           device=latents.device) * timestep
            ]).flatten()
            time_emb = dit.time_embedding(
                sinusoidal_embedding_1d(dit.freq_dim, timestep).unsqueeze(0))
            time_mod = dit.time_projection(time_emb).unflatten(2, (6, dit.dim))
        else:
            batch_size = timestep_values.shape[0]
            zeros = torch.zeros((batch_size, 1, num_tokens_per_frame),
                                dtype=latents.dtype,
                                device=latents.device)
            ones = torch.ones((batch_size, latents.shape[2] - 1, num_tokens_per_frame),
                              dtype=latents.dtype,
                              device=latents.device) * timestep_values[:, None, None]
            per_token_timestep = torch.cat([zeros, ones], dim=1)
            time_emb = dit.time_embedding(
                sinusoidal_embedding_1d(dit.freq_dim, per_token_timestep.reshape(-1)))
            time_emb = time_emb.reshape(batch_size, -1, dit.dim)
            time_mod = dit.time_projection(time_emb).unflatten(2, (6, dit.dim))
    else:
        time_emb = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep))
        time_mod = dit.time_projection(time_emb).unflatten(1, (6, dit.dim))
    if context is not None:
        context = dit.text_embedding(context)
    hidden_states = latents
    if context is not None and hidden_states.shape[0] != context.shape[0]:
        if hidden_states.shape[0] == context.shape[0] * num_views:
            context = context.repeat_interleave(num_views, dim=0)
        else:
            hidden_states = torch.cat([hidden_states] * context.shape[0], dim=0)
    if context is not None and timestep.shape[0] != context.shape[0]:
        timestep = torch.cat([timestep] * context.shape[0], dim=0)
    batch_size = batch_size_per_device
    hidden_states = dit.patchify(hidden_states)
    num_frames, height, width = hidden_states.shape[2:]
    hidden_states = einops.rearrange(hidden_states,
                                     'b c f h w -> b (f h w) c').contiguous()
    freqs = torch.cat([
        dit.freqs[0][:num_frames].view(num_frames, 1, 1, -1).expand(
            num_frames, height, width, -1), dit.freqs[1][:height].view(
                1, height, 1, -1).expand(num_frames, height, width, -1),
        dit.freqs[2][:width].view(1, 1, width, -1).expand(num_frames, height, width, -1)
    ],
                      dim=-1).reshape(num_frames * height * width, 1,
                                      -1).to(hidden_states.device)
    sparse_attn_by_layer = dict(
        zip(dit.attn3_sparse_indices, range(len(dit.attn3_sparse_indices))))
    for index, block in enumerate(dit.blocks):
        hidden_states = block(hidden_states, context, time_mod, freqs, num_frames,
                              batch_size)
        sparse_index = sparse_attn_by_layer.get(index)
        if sparse_index is not None:
            source_inputs = (dit.attn3_norms[sparse_index],
                             dit.attn3_attns[sparse_index], hidden_states,
                             source_tokens, freqs, source_freqs, source_mask)
            hidden_states = _source_attention_forward(*source_inputs)
    hidden_states = dit.head(hidden_states, time_emb)
    hidden_states = dit.unpatchify(hidden_states, (num_frames, height, width))
    return hidden_states


def _capture_wan_video_features(
    dit: nn.Module,
    source_layer_ids: Sequence[int],
    model_inputs: dict[str, Any],
    video_model_fn: Callable[..., torch.Tensor] = model_fn_wan_video
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    captured: dict[int, torch.Tensor] = {}

    def capture(layer_id: int) -> Callable[..., None]:

        def hook(_: nn.Module, __: tuple[Any, ...], output: torch.Tensor) -> None:
            captured[layer_id] = output

        return hook

    handles = [
        dit.blocks[layer_id].register_forward_hook(capture(layer_id))
        for layer_id in sorted(set(source_layer_ids))
    ]
    try:
        video_prediction = video_model_fn(dit=dit, **model_inputs)
    finally:
        for handle in handles:
            handle.remove()
    missing = [layer_id for layer_id in source_layer_ids if layer_id not in captured]
    if missing:
        raise RuntimeError(f'Wan video feature taps were not captured: {missing}.')
    return (video_prediction, [captured[layer_id] for layer_id in source_layer_ids])


def model_fn_wan2_2_4dit_icl(dit: nn.Module,
                             action_model: nn.Module,
                             latents: torch.Tensor,
                             action_latents: torch.Tensor,
                             timestep: torch.Tensor,
                             action_tap_layers: list[int],
                             context: torch.Tensor | None = None,
                             action_masks: list[str] | None = None,
                             icl_dino_tokens: torch.Tensor | None = None,
                             icl_dino_padding_mask: torch.Tensor | None = None,
                             icl_dino_time_indices: torch.Tensor | None = None,
                             icl_latents: torch.Tensor | None = None,
                             icl_padding_mask: torch.Tensor | None = None,
                             fuse_vae_embedding_in_latents: bool = False,
                             batch_size_per_device: int = 1,
                             num_views: int = 1,
                             video_model_fn: Callable[
                                 ..., torch.Tensor] = model_fn_wan_video_transfer,
                             **_: Any) -> tuple[torch.Tensor, torch.Tensor]:
    video_prediction, video_features = _capture_wan_video_features(
        dit,
        action_tap_layers, {
            'latents': latents,
            'timestep': timestep,
            'context': context,
            'icl_dino_tokens': icl_dino_tokens,
            'icl_dino_padding_mask': icl_dino_padding_mask,
            'icl_dino_time_indices': icl_dino_time_indices,
            'icl_latents': icl_latents,
            'icl_padding_mask': icl_padding_mask,
            'fuse_vae_embedding_in_latents': fuse_vae_embedding_in_latents,
            'batch_size_per_device': batch_size_per_device,
            'num_views': num_views
        },
        video_model_fn=video_model_fn)
    if timestep.ndim != 1:
        raise ValueError(
            f'Wan2.2 4DiT ICL action timesteps must be one-dimensional, got {tuple(timestep.shape)}.'
        )
    action_time = timestep.reshape(-1).to(dtype=torch.float32)
    action_dtype = next(action_model.parameters()).dtype
    action_prediction = action_model(
        noisy_actions=action_latents.to(dtype=action_dtype),
        timesteps=action_time,
        text_features=context.to(dtype=action_dtype) if context is not None else None,
        video_features=[feature.to(dtype=action_dtype) for feature in video_features],
        context_attention_mask=None,
        **{'action_masks': action_masks} if action_masks is not None else {})
    return (video_prediction, action_prediction)
