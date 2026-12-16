import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Tuple
from einops import rearrange
try:
    import flash_attn_interface
    FLASH_ATTN_3_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_3_AVAILABLE = False
try:
    import flash_attn
    FLASH_ATTN_2_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_2_AVAILABLE = False
if FLASH_ATTN_3_AVAILABLE:
    _flash_varlen_func = flash_attn_interface.flash_attn_varlen_func
elif FLASH_ATTN_2_AVAILABLE:
    _flash_varlen_func = flash_attn.flash_attn_varlen_func
else:
    _flash_varlen_func = None
try:
    from sageattention import sageattn
    SAGE_ATTN_AVAILABLE = True
except ModuleNotFoundError:
    SAGE_ATTN_AVAILABLE = False


def _flash_attention_varlen(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                            num_heads: int, key_mask: torch.Tensor) -> torch.Tensor:
    """Pack valid keys for cross-attention with full-length queries."""
    batch_size, query_length = query.shape[:2]
    key_lengths = key_mask.sum(dim=1, dtype=torch.int32)
    key_indices = torch.nonzero(rearrange(key_mask, 'b s -> (b s)'), as_tuple=True)[0]
    query = rearrange(query, 'b s (h d) -> (b s) h d', h=num_heads)
    key = rearrange(key, 'b s (h d) -> (b s) h d', h=num_heads)
    value = rearrange(value, 'b s (h d) -> (b s) h d', h=num_heads)
    key = key.index_select(0, key_indices)
    value = value.index_select(0, key_indices)
    if key.shape[0] == 0:
        output = query * 0 + (key.sum() + value.sum()) * 0
        return rearrange(output, '(b s) h d -> b s (h d)', b=batch_size)
    cu_seqlens_q = torch.arange(0, (batch_size + 1) * query_length,
                                query_length,
                                dtype=torch.int32,
                                device=query.device)
    cu_seqlens_k = F.pad(key_lengths.cumsum(dim=0, dtype=torch.int32), (1, 0))
    output = _flash_varlen_func(query, key, value, cu_seqlens_q, cu_seqlens_k,
                                query_length, int(key_lengths.max()))
    if isinstance(output, tuple):
        output = output[0]
    return rearrange(output, '(b s) h d -> b s (h d)', b=batch_size)


def flash_attention(q: torch.Tensor,
                    k: torch.Tensor,
                    v: torch.Tensor,
                    num_heads: int,
                    compatibility_mode=False,
                    attn_mask: torch.Tensor | None = None):
    force_torch_attention = os.environ.get('DIFFSYNTH_ATTENTION_IMPLEMENTATION',
                                           '').lower() == 'torch'
    if attn_mask is not None and attn_mask.dtype == torch.bool and (attn_mask.shape in {
        (q.shape[0], 1, k.shape[1]), (q.shape[0], 1, 1, k.shape[1])
    }) and q.is_cuda and (q.dtype in {
            torch.float16, torch.bfloat16
    }) and (_flash_varlen_func
            is not None) and (not compatibility_mode) and (not force_torch_attention):
        key_mask = attn_mask[:, 0] if attn_mask.ndim == 3 else attn_mask[:, 0, 0]
        return _flash_attention_varlen(q, k, v, num_heads, key_mask)
    if attn_mask is not None:
        q = rearrange(q, 'b s (n d) -> b n s d', n=num_heads)
        k = rearrange(k, 'b s (n d) -> b n s d', n=num_heads)
        v = rearrange(v, 'b s (n d) -> b n s d', n=num_heads)
        if attn_mask.dim() == 2:
            attn_mask = attn_mask[None, None]
        elif attn_mask.dim() == 3:
            attn_mask = attn_mask[:, None]
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = rearrange(x, 'b n s d -> b s (n d)', n=num_heads)
    elif compatibility_mode or force_torch_attention:
        q = rearrange(q, 'b s (n d) -> b n s d', n=num_heads)
        k = rearrange(k, 'b s (n d) -> b n s d', n=num_heads)
        v = rearrange(v, 'b s (n d) -> b n s d', n=num_heads)
        x = F.scaled_dot_product_attention(q, k, v)
        x = rearrange(x, 'b n s d -> b s (n d)', n=num_heads)
    elif FLASH_ATTN_3_AVAILABLE:
        q = rearrange(q, 'b s (n d) -> b s n d', n=num_heads)
        k = rearrange(k, 'b s (n d) -> b s n d', n=num_heads)
        v = rearrange(v, 'b s (n d) -> b s n d', n=num_heads)
        x = flash_attn_interface.flash_attn_func(q, k, v)
        if isinstance(x, tuple):
            x = x[0]
        x = rearrange(x, 'b s n d -> b s (n d)', n=num_heads)
    elif FLASH_ATTN_2_AVAILABLE:
        q = rearrange(q, 'b s (n d) -> b s n d', n=num_heads)
        k = rearrange(k, 'b s (n d) -> b s n d', n=num_heads)
        v = rearrange(v, 'b s (n d) -> b s n d', n=num_heads)
        x = flash_attn.flash_attn_func(q, k, v)
        x = rearrange(x, 'b s n d -> b s (n d)', n=num_heads)
    elif SAGE_ATTN_AVAILABLE:
        q = rearrange(q, 'b s (n d) -> b n s d', n=num_heads)
        k = rearrange(k, 'b s (n d) -> b n s d', n=num_heads)
        v = rearrange(v, 'b s (n d) -> b n s d', n=num_heads)
        x = sageattn(q, k, v)
        x = rearrange(x, 'b n s d -> b s (n d)', n=num_heads)
    else:
        q = rearrange(q, 'b s (n d) -> b n s d', n=num_heads)
        k = rearrange(k, 'b s (n d) -> b n s d', n=num_heads)
        v = rearrange(v, 'b s (n d) -> b n s d', n=num_heads)
        x = F.scaled_dot_product_attention(q, k, v)
        x = rearrange(x, 'b n s d -> b s (n d)', n=num_heads)
    return x


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor):
    return x * (1 + scale) + shift


def sinusoidal_embedding_1d(dim, position):
    sinusoid = torch.outer(
        position.type(torch.float64),
        torch.pow(
            10000, -torch.arange(dim // 2, dtype=torch.float64,
                                 device=position.device).div(dim // 2)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x.to(position.dtype)


def precompute_freqs_cis_3d(dim: int, end: int = 1024, theta: float = 10000.0):
    f_freqs_cis = precompute_freqs_cis(dim - 2 * (dim // 3), end, theta)
    h_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    w_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    return (f_freqs_cis, h_freqs_cis, w_freqs_cis)


def precompute_freqs_cis(dim: int, end: int = 1024, theta: float = 10000.0):
    freqs = 1.0 / theta**(torch.arange(0, dim, 2)[:dim // 2].double() / dim)
    freqs = torch.outer(torch.arange(end, device=freqs.device), freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    return freqs_cis


def rope_apply(x, freqs, num_heads):
    x = rearrange(x, 'b s (n d) -> b s n d', n=num_heads)
    x_out = torch.view_as_complex(
        x.to(torch.float64).reshape(x.shape[0], x.shape[1], x.shape[2], -1, 2))
    x_out = torch.view_as_real(x_out * freqs).flatten(2)
    return x_out.to(x.dtype)


class RMSNorm(nn.Module):

    def __init__(self, dim, eps=1e-05):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

    def forward(self, x):
        dtype = x.dtype
        return self.norm(x.float()).to(dtype) * self.weight


class SelfAttention(nn.Module):

    def __init__(self, dim: int, num_heads: int, eps: float = 1e-06):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)

    def forward(self, x, freqs, attn_mask=None):
        q = rope_apply(self.norm_q(self.q(x)), freqs, self.num_heads)
        k = rope_apply(self.norm_k(self.k(x)), freqs, self.num_heads)
        v = self.v(x)
        return self.o(flash_attention(q, k, v, self.num_heads, attn_mask=attn_mask))


class CrossAttention(nn.Module):

    def __init__(self,
                 dim: int,
                 num_heads: int,
                 eps: float = 1e-06):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)

    def forward(self, x: torch.Tensor, context: torch.Tensor):
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(context))
        v = self.v(context)
        return self.o(flash_attention(q, k, v, self.num_heads))


class DiTBlock(nn.Module):

    def __init__(self,
                 dim: int,
                 num_heads: int,
                 ffn_dim: int,
                 eps: float = 1e-06):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim
        self.self_attn = SelfAttention(dim, num_heads, eps)
        self.cross_attn = CrossAttention(dim,
                                         num_heads,
                                         eps)
        self.norm1 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(dim, eps=eps)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(approximate='tanh'),
                                 nn.Linear(ffn_dim, dim))
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def _modulation_chunks(self, t_mod: torch.Tensor):
        has_seq = len(t_mod.shape) == 4
        chunk_dim = 2 if has_seq else 1
        chunks = (self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) +
                  t_mod).chunk(6, dim=chunk_dim)
        if not has_seq:
            return chunks
        return tuple((chunk.squeeze(2) for chunk in chunks))

    def forward(self,
                x,
                context,
                t_mod,
                freqs,
                num_frames: int | None = None,
                batch_size: int = 1,
                **block_kwargs):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self._modulation_chunks(
            t_mod)
        input_x = modulate(self.norm1(x), shift_msa, scale_msa)
        x_msa = self.self_attn(input_x, freqs, attn_mask=block_kwargs.get('self_attention_mask'))
        x = x + gate_msa * x_msa
        if context is not None:
            x = x + self.cross_attn(self.norm3(x), context)
        input_x = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp * self.ffn(input_x)
        return x


class Head(nn.Module):

    def __init__(self, dim: int, out_dim: int, patch_size: Tuple[int, int, int],
                 eps: float):
        super().__init__()
        self.dim = dim
        self.patch_size = patch_size
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(dim, out_dim * math.prod(patch_size))
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, t_mod):
        if len(t_mod.shape) == 3:
            shift, scale = (self.modulation.unsqueeze(0).to(dtype=t_mod.dtype,
                                                            device=t_mod.device) +
                            t_mod.unsqueeze(2)).chunk(2, dim=2)
            x = self.head(self.norm(x) * (1 + scale.squeeze(2)) + shift.squeeze(2))
        else:
            shift, scale = (self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) +
                            t_mod).chunk(2, dim=1)
            x = self.head(self.norm(x) * (1 + scale) + shift)
        return x


class WanModel(torch.nn.Module):

    def __init__(self,
                 dim: int,
                 in_dim: int,
                 ffn_dim: int,
                 out_dim: int,
                 text_dim: int,
                 freq_dim: int,
                 eps: float,
                 patch_size: Tuple[int, int, int],
                 num_heads: int,
                 num_layers: int,
                 seperated_timestep: bool = False,
                 fuse_vae_embedding_in_latents: bool = False):
        super().__init__()
        self.dim = dim
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.freq_dim = freq_dim
        self.num_heads = num_heads
        self.patch_size = patch_size
        self.seperated_timestep = seperated_timestep
        self.fuse_vae_embedding_in_latents = fuse_vae_embedding_in_latents
        self.patch_embedding = nn.Conv3d(in_dim,
                                         dim,
                                         kernel_size=patch_size,
                                         stride=patch_size)
        self.text_embedding = nn.Sequential(nn.Linear(text_dim, dim),
                                            nn.GELU(approximate='tanh'),
                                            nn.Linear(dim, dim))
        self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(),
                                            nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList([
            DiTBlock(dim,
                     num_heads,
                     ffn_dim,
                     eps)
            for _ in range(num_layers)
        ])
        self.head = Head(dim, out_dim, patch_size, eps)
        head_dim = dim // num_heads
        self.freqs = precompute_freqs_cis_3d(head_dim)

    def patchify(self, x: torch.Tensor):
        return self.patch_embedding(x)

    def unpatchify(self, x: torch.Tensor, grid_size: torch.Tensor):
        return rearrange(x,
                         'b (f h w) (x y z c) -> b c (f x) (h y) (w z)',
                         f=grid_size[0],
                         h=grid_size[1],
                         w=grid_size[2],
                         x=self.patch_size[0],
                         y=self.patch_size[1],
                         z=self.patch_size[2])
