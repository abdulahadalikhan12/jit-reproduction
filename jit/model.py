"""JiT: "Just image Transformer" (Li & He, CVPR 2026), reimplemented from the paper.

A plain ViT that maps a noisy image z_t (in pixel space) and a time t to a
prediction of the clean image x (or eps / v, for the ablation). Components follow
Sec. 4 of the paper and the official repo (github.com/LTH14/JiT):

  * Bottleneck patch embedding: a low-rank linear map  p*p*3 -> r -> hidden.
  * adaLN-Zero transformer blocks (DiT style) conditioned on t + class.
  * SwiGLU MLP, RMSNorm, qk-norm and 2D rotary position embeddings (RoPE).
  * In-context class tokens: K copies of the class embedding (plus a learned
    position embedding) are prepended to the token sequence at block
    `in_context_start` and dropped again before the output head.
  * Linear un-patchify head that outputs a full image (p*p*3 values per patch).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- utils
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6, affine=True):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if affine else None

    def forward(self, x):
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * self.weight if self.weight is not None else x


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def sincos_2d(embed_dim, grid):
    """Fixed 2D sine-cosine absolute position embedding, shape (grid*grid, D)."""
    def _1d(dim, pos):
        omega = 1.0 / 10000 ** (torch.arange(dim // 2, dtype=torch.float64) / (dim / 2.0))
        out = pos.reshape(-1).double()[:, None] * omega[None]
        return torch.cat([out.sin(), out.cos()], dim=1)

    ys, xs = torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij")
    emb = torch.cat([_1d(embed_dim // 2, ys), _1d(embed_dim // 2, xs)], dim=1)
    return emb.float()


class Rope2D(nn.Module):
    """2D axial rotary embedding over a grid of image tokens.

    Extra (class) tokens placed in front of the image tokens get position 0
    (identity rotation), mirroring how the official code skips them.
    """

    def __init__(self, head_dim, grid, theta=10000.0):
        super().__init__()
        quarter = head_dim // 4  # half of the head dim for y, half for x, as (cos,sin) pairs
        freqs = 1.0 / theta ** (torch.arange(quarter).float() / quarter)
        ys, xs = torch.meshgrid(torch.arange(grid).float(), torch.arange(grid).float(), indexing="ij")
        ang = torch.cat([ys.reshape(-1, 1) * freqs, xs.reshape(-1, 1) * freqs], dim=1)  # (N, head_dim/2)
        self.register_buffer("cos", ang.cos(), persistent=False)
        self.register_buffer("sin", ang.sin(), persistent=False)

    def forward(self, x, n_prefix=0):
        # x: (B, H, L, Dh) with L = n_prefix + grid*grid
        cos, sin = self.cos, self.sin
        if n_prefix:
            cos = torch.cat([torch.ones(n_prefix, cos.shape[1]), cos], 0)
            sin = torch.cat([torch.zeros(n_prefix, sin.shape[1]), sin], 0)
        x1, x2 = x[..., 0::2], x[..., 1::2]
        out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
        return out.flatten(-2)


# --------------------------------------------------------------------------- embedders
class TimestepEmbedder(nn.Module):
    def __init__(self, hidden, freq_dim=256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(nn.Linear(freq_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))

    def forward(self, t):
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device).float() / half)
        # t in [0,1]; scale up so the sinusoid covers a useful range of frequencies
        args = (t.float() * 1000)[:, None] * freqs[None]
        return self.mlp(torch.cat([args.cos(), args.sin()], dim=-1))


class BottleneckPatchEmbed(nn.Module):
    """Linear patch embedding factorised through a low-rank bottleneck (no nonlinearity)."""

    def __init__(self, patch, in_ch, bottleneck, hidden):
        super().__init__()
        self.proj1 = nn.Conv2d(in_ch, bottleneck, patch, stride=patch, bias=False)
        self.proj2 = nn.Conv2d(bottleneck, hidden, 1)

    def forward(self, x):
        return self.proj2(self.proj1(x)).flatten(2).transpose(1, 2)  # (B, N, hidden)


# --------------------------------------------------------------------------- blocks
class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.q_norm = RMSNorm(dim // heads)
        self.k_norm = RMSNorm(dim // heads)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, rope, n_prefix):
        B, L, D = x.shape
        q, k, v = self.qkv(x).reshape(B, L, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = rope(q, n_prefix), rope(k, n_prefix)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(B, L, D))


class SwiGLU(nn.Module):
    def __init__(self, dim, mlp_ratio=4.0):
        super().__init__()
        h = int(dim * mlp_ratio * 2 / 3)
        self.w12 = nn.Linear(dim, 2 * h)
        self.w3 = nn.Linear(h, dim)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class JiTBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm1 = RMSNorm(dim, affine=False)
        self.attn = Attention(dim, heads)
        self.norm2 = RMSNorm(dim, affine=False)
        self.mlp = SwiGLU(dim)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))

    def forward(self, x, c, rope, n_prefix):
        s1, g1, a1, s2, g2, a2 = self.ada(c).chunk(6, dim=-1)
        x = x + a1.unsqueeze(1) * self.attn(modulate(self.norm1(x), s1, g1), rope, n_prefix)
        x = x + a2.unsqueeze(1) * self.mlp(modulate(self.norm2(x), s2, g2))
        return x


class FinalLayer(nn.Module):
    def __init__(self, dim, out_dim):
        super().__init__()
        self.norm = RMSNorm(dim, affine=False)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.linear = nn.Linear(dim, out_dim)

    def forward(self, x, c):
        shift, scale = self.ada(c).chunk(2, dim=-1)
        return self.linear(modulate(self.norm(x), shift, scale))


# --------------------------------------------------------------------------- model
class JiT(nn.Module):
    def __init__(self, img_size=32, patch=4, in_ch=3, hidden=256, depth=6, heads=4,
                 bottleneck=128, num_classes=10, in_context_len=8, in_context_start=2):
        super().__init__()
        self.img_size, self.patch, self.in_ch = img_size, patch, in_ch
        self.grid = img_size // patch
        self.num_classes = num_classes
        self.in_context_len, self.in_context_start = in_context_len, in_context_start

        self.x_embed = BottleneckPatchEmbed(patch, in_ch, bottleneck, hidden)
        self.t_embed = TimestepEmbedder(hidden)
        self.y_embed = nn.Embedding(num_classes + 1, hidden)  # last index = "null" class for CFG
        self.register_buffer("pos", sincos_2d(hidden, self.grid)[None], persistent=False)
        self.ctx_pos = nn.Parameter(torch.randn(1, in_context_len, hidden) * 0.02) if in_context_len else None
        self.rope = Rope2D(hidden // heads, self.grid)
        self.blocks = nn.ModuleList([JiTBlock(hidden, heads) for _ in range(depth)])
        self.final = FinalLayer(hidden, patch * patch * in_ch)
        self._init()

    def _init(self):
        def _xavier(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        self.apply(_xavier)
        for conv in (self.x_embed.proj1, self.x_embed.proj2):
            nn.init.xavier_uniform_(conv.weight.view(conv.weight.shape[0], -1))
        nn.init.normal_(self.y_embed.weight, std=0.02)
        nn.init.normal_(self.t_embed.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embed.mlp[2].weight, std=0.02)
        for b in self.blocks:  # adaLN-Zero
            nn.init.zeros_(b.ada[-1].weight); nn.init.zeros_(b.ada[-1].bias)
        nn.init.zeros_(self.final.ada[-1].weight); nn.init.zeros_(self.final.ada[-1].bias)
        nn.init.zeros_(self.final.linear.weight); nn.init.zeros_(self.final.linear.bias)

    def unpatchify(self, x):
        B, p, g, C = x.shape[0], self.patch, self.grid, self.in_ch
        x = x.reshape(B, g, g, p, p, C).permute(0, 5, 1, 3, 2, 4)
        return x.reshape(B, C, g * p, g * p)

    def forward(self, z, t, y):
        """z: (B,C,H,W) noisy image, t: (B,) in [0,1], y: (B,) class ids (num_classes = null)."""
        x = self.x_embed(z) + self.pos
        y_emb = self.y_embed(y)
        c = self.t_embed(t) + y_emb
        n_prefix = 0
        for i, blk in enumerate(self.blocks):
            if self.in_context_len and i == self.in_context_start:
                ctx = y_emb.unsqueeze(1) + self.ctx_pos
                x = torch.cat([ctx, x], dim=1)
                n_prefix = self.in_context_len
            x = blk(x, c, self.rope, n_prefix)
        x = x[:, n_prefix:]
        return self.unpatchify(self.final(x, c))


class ToyMLP(nn.Module):
    """5-layer ReLU MLP with 256 hidden units (the toy generator of Sec. 3.3)."""

    def __init__(self, D, hidden=256, layers=5):
        super().__init__()
        dims = [D + 1] + [hidden] * (layers - 1)
        mods = []
        for a, b in zip(dims[:-1], dims[1:]):
            mods += [nn.Linear(a, b), nn.ReLU()]
        mods.append(nn.Linear(hidden, D))
        self.net = nn.Sequential(*mods)

    def forward(self, z, t, y=None):
        return self.net(torch.cat([z, t[:, None]], dim=1))
