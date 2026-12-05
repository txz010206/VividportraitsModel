import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
from timm.models.layers import DropPath, trunc_normal_


class LayerNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-5):
        super(LayerNorm, self).__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.eps = eps
    
    def forward(self, x: torch.Tensor):
        dtype = x.dtype
        x = x.float()
        u = x.mean(-1, keepdim=True)
        s = (x - u).pow(2).mean(-1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight * x.to(dtype) + self.bias

class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)
    
class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model, n_head, attn_mask: torch.Tensor = None, drop_path=0.):
        super(ResidualAttentionBlock, self).__init__()
        
        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.norm1 = LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ('fc', nn.Linear(d_model, d_model * 4)),
            ('gelu', QuickGELU()),
            ('proj', nn.Linear(d_model * 4, d_model))
        ]))
        self.norm2 = LayerNorm(d_model)
        self.attn_mask = attn_mask
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
    
    def attention(self, x: torch.Tensor):
        self.attn_mask = self.attn_mask.to(dtype=x.dtype, device=x.device) \
            if self.attn_mask != None else None
        return self.attn(x, x, x, need_weights=False, attn_mask=self.attn_mask)[0]

    def forward(self, x: torch.Tensor):
        x = x + self.drop_path(self.attention(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x

class Transformer(nn.Module):
    def __init__(self,
                 d_model: int,
                 n_head: int,
                 layers: int,
                 attn_mask: torch.Tensor=None,
                 drop_path: float=0.):
        super(Transformer, self).__init__()
        dpr = [x.item() for x in torch.linspace(0., drop_path, layers)]
        self.resattnblocks = nn.ModuleList([
            ResidualAttentionBlock(d_model, n_head, attn_mask, dpr[i]) \
                for i in range(layers)
        ])
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
    
    def forward(self, x: torch.Tensor):
        for block in self.resattnblocks:
            x = block(x)
        return x

class VisualTransformer(nn.Module):
    def __init__(self,
                 input_resolution: int,
                 patch_size: int,
                 d_model: int,
                 n_head: int,
                 layers: int,
                 output_dim: int,
                 attn_mask: torch.Tensor=None,
                 pool_type: str='defalt',
                 skip_cls: bool=False,
                 drop_path: float=0.
                 ):
        super(VisualTransformer, self).__init__()
        self.pool_type = pool_type
        self.skip_cls = skip_cls
        self.conv1 = nn.Conv2d(
            in_channels=3,
            out_channels=d_model,
            kernel_size=patch_size,
            stride=patch_size,
            bias=False
        )
        self.sequence_length = (input_resolution // patch_size) ** 2 + 1
        self.conv_pool = None
        if self.pool_type == 'linear':
            self.conv_pool = nn.Conv1d(
                in_channels=d_model,
                out_channels=d_model,
                kernel_size=self.sequence_length if skip_cls==False else self.sequence_length - 1,
                stride=self.sequence_length,
                groups=d_model)
        self.scale = d_model ** -0.5
        self.cls_embedding = nn.Parameter(self.scale * torch.randn(d_model))
        self.positional_embedding = nn.Parameter(
            self.scale * torch.randn(self.sequence_length, d_model)
        )
        self.norm1 = LayerNorm(d_model)
        self.transformer = Transformer(d_model, n_head, layers, attn_mask, drop_path)
        self.proj = nn.Parameter(self.scale * torch.randn(d_model, output_dim))
        self.norm2 = LayerNorm(output_dim)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Conv2d, nn.Conv1d)):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
    
    def forward(self, x: torch.Tensor):
        x = self.conv1(x)  # (N, d_model, grid, grid)
        x = x.reshape(x.shape[0], x.shape[1], -1)  # (N, d_model, grid * grid)
        x = x.permute(0, 2, 1)  # (N, grid * grid, N)
        x = torch.cat([self.cls_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1],
                                                                      dtype=x.dtype, device=x.device), x], dim=1)  # (N, grid * grid + 1, d_model)
        x = x + self.positional_embedding.to(x.dtype)
        x = self.norm1(x)
        x = x.permute(1, 0, 2)  # (L, N, D), L = grid * grid + 1, D = d_model
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # (N, L, D)
        if self.pool_type == 'average':
            if self.skip_cls:
                x = x[:, 1:, :]
            x = torch.mean(x, dim=1)  # (N, D)
        elif self.pool_type == 'linear':
            if self.skip_cls:
                x = x[:, 1:, :]
            x = x.permute(0, 2, 1)  # (N, D, L)
            x = self.conv_pool(x)  # (N, D, 1)
            x = x.permute(0, 2, 1).squeeze()  # (N, 1, D) -> (N, D)
        else:
            x = x[:, 0, :]  # (N, D)
        x = x @ self.proj
        x = self.norm2(x)
        x = F.normalize(x, p=2, dim=-1)
        return x
