import math
import os
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from functools import partial
from hydra.utils import instantiate
from torch.utils.checkpoint import checkpoint


class ViT(nn.Module):
    """
    A vision transformer network.
    """

    def __init__(
        self,
        in_shape: list[int],
        patch_shape: list[int],
        hidden_dim: int,
        summary_dim: int,
        out_act: str,
        depth: int,
        num_heads: int,
        mlp_ratio: float,
        attn_drop: float,
        proj_drop: float,
        mlp_drop: float,
        learn_pos_encoding: bool,
        checkpoint_grads: bool,
        use_head: bool,
        head: nn.Module = None,
    ):

        super().__init__()

        self.patch_shape = patch_shape
        in_channels, *axis_sizes = in_shape
        dim = hidden_dim

        # check consistency of arguments
        check_shapes(in_shape, patch_shape, hidden_dim, num_heads)

        # embedding layer
        self.patch_dim = math.prod(patch_shape) * in_channels
        self.embedding = nn.Linear(self.patch_dim, dim)

        # position encoding
        fourier_dim = dim // 6  # sin/cos features for each dim
        w = torch.arange(fourier_dim) / (fourier_dim - 1)
        w = (1.0 / (10_000**w)).repeat(3)
        self.pos_encoding_freqs = nn.Parameter(
            w.log() if learn_pos_encoding else w,
            requires_grad=learn_pos_encoding,
        )
        self.learn_pos_encoding = learn_pos_encoding
        self.init_pos_grid(axis_sizes, patch_shape)

        # transformer stack
        self.blocks = nn.ModuleList(
            [
                Block(
                    dim,
                    num_heads,
                    mlp_ratio=mlp_ratio,
                    mlp_drop=mlp_drop,
                    checkpoint_grads=checkpoint_grads,
                    attn_drop=attn_drop,
                    proj_drop=proj_drop,
                )
                for _ in range(depth)
            ]
        )

        # norm layer
        self.out_norm = nn.LayerNorm(dim, eps=1e-6)

        # optionally initialize a task head, input pooling, or mask token
        if use_head:
            self.head = head
            # self.init_head(head)

    def init_head(self, cfg):
        self.head = instantiate(cfg)

    def init_pos_grid(self, axis_sizes, patch_shape):
        self.num_patches = [s // p for s, p in zip(axis_sizes, patch_shape)]
        for i, n in enumerate(self.num_patches):  # axis values for each dim
            self.register_buffer(f"grid_{i}", torch.arange(n) * (2 * math.pi / n))

    def pos_encoding(self):  # TODO: Simplify for fixed dim=3
        grids = [getattr(self, f"grid_{i}") for i in range(3)]
        coords = torch.meshgrid(*grids, indexing="ij")

        if self.learn_pos_encoding:
            freqs = self.pos_encoding_freqs.exp().chunk(3)
        else:
            freqs = self.pos_encoding_freqs.chunk(3)

        features = [
            trig_fn(x.flatten()[:, None] * w[None, :])
            for (x, w) in zip(coords, freqs)
            for trig_fn in (torch.sin, torch.cos)
        ]
        return torch.cat(features, dim=1)

    def forward(self, x):
        """
        Forward pass of ViT.
        :param x   : tensor of spatial inputs with shape (batch_size, channels, *axis_sizes)
        :param mask: a tensor of patch indices that should be masked out of `x`.
        """
        x = self.to_patches(x)

        # embed
        # x -> (batch_size, number_of_patches, embedding_dim)
        if hasattr(self, "extra_proj"):
            x = self.extra_proj(x)
        x = self.embedding(x)

        # apply position encoding
        x = x + self.pos_encoding()

        # process patches with transformer blocks
        for block in self.blocks:
            x = block(x)
        x = self.out_norm(x)

        # aggregate patch features
        x = torch.mean(x, axis=1)
        if hasattr(self, "head"):
            #  and apply task head
            # x -> (batch_size, out_channels)
            x = self.head(x)
        return x

    def to_patches(self, x):
        x = rearrange(
            x,
            "b c (x p1) (y p2) (z p3) -> b (x y z) (p1 p2 p3 c)",
            **dict(zip(("p1", "p2", "p3"), self.patch_shape)),
        )
        return x

    def apply_mask_tokens(self, x, mask_idcs):
        """
        Replaces patch embeddings in `x` with the network's mask token at indices speficied by `mask`.

        :param x   : input tensor with shape (B [batch size], T [number of patches], D [embed dim])
        :param mask: tensor with shape (B, T) containing indices in the range [0,T)
        """
        B, T = x.shape[:2]
        full_mask_token = repeat(self.mask_token, "d -> b t d", b=B, t=T)
        # construct boolean mask
        mask = torch.zeros((B, T), device=x.device).scatter_(-1, mask_idcs, 1).bool()
        return torch.where(mask[..., None], full_mask_token, x)

    def transfer_overlapping_weights(self, src_ckpt_path: str) -> None:
        """
        Functionality in the Code for the CNN summary net, which just loads the network in the vit case
        """
        ckpt = torch.load(src_ckpt_path)
        # check if the head is present in the state dict
        if hasattr(self, "head") and "head" in ckpt["summary_state_dict"]:
            logging.info("Loading VIT with head.")
            self.load_state_dict(ckpt["summary_state_dict"])
        elif not hasattr(self, "head") and "head" in ckpt["summary_state_dict"]:
            del ckpt["summary_state_dict"]["head"]
            logging.info("Removed head from the loaded VIT")
            self.load_state_dict(ckpt["summary_state_dict"], strict=False)
        else:
            logging.info("Loading VIT without head.")
            self.load_state_dict(ckpt["summary_state_dict"], strict=False)

    @property
    def out_dim(self):
        """
        Returns the output dimension of the network.
        If a head is present, it returns the output dimension of the head.
        Otherwise, it returns the hidden dimension of the network.
        """
        if hasattr(self, "head"):
            return self.head.out_dim
        else:
            return self.embedding.out_features


class Block(nn.Module):
    def __init__(
        self,
        hidden_size,
        num_heads,
        mlp_ratio=4.0,
        mlp_drop=0.0,
        checkpoint_grads=False,
        **attn_kwargs,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(
            hidden_size, num_heads=num_heads, qkv_bias=True, **attn_kwargs
        )
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(
            in_features=hidden_size,
            hidden_features=mlp_hidden_dim,
            act_layer=approx_gelu,
            drop=mlp_drop,
        )
        self.checkpoint_grads = checkpoint_grads

    def forward(self, x):
        if self.checkpoint_grads:
            x = x + checkpoint(self.attn, self.norm1(x), use_reentrant=False)
        else:
            x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class Attention(nn.Module):

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        norm_layer: nn.Module = nn.LayerNorm,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, "dim should be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)

        x = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.attn_drop.p if self.training else 0.0,
        )

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Mlp(nn.Module):
    """MLP as used in Vision Transformer, MLP-Mixer and related networks"""

    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        norm_layer=None,
        bias=True,
        drop=0.0,
        use_conv=False,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        linear_layer = partial(nn.Conv2d, kernel_size=1) if use_conv else nn.Linear

        self.fc1 = linear_layer(in_features, hidden_features, bias=bias)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        self.norm = (
            norm_layer(hidden_features) if norm_layer is not None else nn.Identity()
        )
        self.fc2 = linear_layer(hidden_features, out_features, bias=bias)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.norm(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


def check_shapes(in_shape, patch_shape, hidden_dim, num_heads):
    for i, (s, p) in enumerate(zip(in_shape[1:], patch_shape)):
        assert (
            not s % p
        ), f"Input size ({s}) should be divisible by patch size ({p}) in axis {i}."
    assert (
        not hidden_dim % 6
    ), f"Hidden dim should be divisible by 6 (for fourier position embeddings)"
    assert (
        hidden_dim % (num_heads * 4) == 0
    ), f"Hidden dim ({hidden_dim}) should be divisible by 4 * num_heads ({num_heads * 4})."
