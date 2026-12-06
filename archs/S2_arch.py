import numpy as np

import archs.common as common
from ldm.ddpm import DDPM
import torch
import torch.nn as nn
import torch.nn.functional as F
import numbers
from einops import rearrange
import math
from timm.models.layers import DropPath, trunc_normal_

def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')

def to_4d(x,h,w):
    return rearrange(x, 'b (h w) c -> b c h w',h=h,w=w)

class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma+1e-5) * self.weight

class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma+1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type =='BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        return self.body(x)


class DGFN(nn.Module):
    """Dynamic Gated Feed-forward Network (DGFN)."""
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(DGFN, self).__init__()

        hidden_features = int(dim*ffn_expansion_factor)

        self.project_in = nn.Conv2d(dim, hidden_features*2, kernel_size=1, bias=bias)

        self.dwconv = nn.Conv2d(hidden_features*2, hidden_features*2, kernel_size=3, stride=1, padding=1, groups=hidden_features*2, bias=bias)

        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

        self.kernel = nn.Sequential(
            nn.Linear(256, dim*2, bias=False),
        )
    def forward(self, x,Z,x_size):
        H, W = x_size
        x = to_4d(x,H,W)
        b,c,h,w = x.shape
        Z=self.kernel(Z).view(-1,c*2,1,1)
        Z_scale,Z_shift=Z.chunk(2, dim=1)
        x = x*Z_scale+Z_shift
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        x = to_3d(x)
        return x

def img2windows(img, H_sp, W_sp):
    """
    Input: Image (B, C, H, W)
    Output: Window Partition (B', N, C)
    """
    B, C, H, W = img.shape
    img_reshape = img.view(B, C, H // H_sp, H_sp, W // W_sp, W_sp)
    img_perm = img_reshape.permute(0, 2, 4, 3, 5, 1).contiguous().reshape(-1, H_sp* W_sp, C)
    return img_perm

def windows2img(img_splits_hw, H_sp, W_sp, H, W):
    """
    Input: Window Partition (B', N, C)
    Output: Image (B, H, W, C)
    """
    B = int(img_splits_hw.shape[0] / (H * W / H_sp / W_sp))

    img = img_splits_hw.view(B, H // H_sp, W // W_sp, H_sp, W_sp, -1)
    img = img.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return img

class DynamicPosBias(nn.Module):
    # The implementation builds on Crossformer code https://github.com/cheerss/CrossFormer/blob/main/models/crossformer.py
    """ Dynamic Relative Position Bias.
    Args:
        dim (int): Number of input channels.
        num_heads (int): Number of attention heads.
        residual (bool):  If True, use residual strage to connect conv.
    """
    def __init__(self, dim, num_heads, residual):
        super().__init__()
        self.residual = residual
        self.num_heads = num_heads
        self.pos_dim = dim // 4
        self.pos_proj = nn.Linear(2, self.pos_dim)
        self.pos1 = nn.Sequential(
            nn.LayerNorm(self.pos_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.pos_dim, self.pos_dim),
        )
        self.pos2 = nn.Sequential(
            nn.LayerNorm(self.pos_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.pos_dim, self.pos_dim)
        )
        self.pos3 = nn.Sequential(
            nn.LayerNorm(self.pos_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.pos_dim, self.num_heads)
        )
    def forward(self, biases):
        if self.residual:
            pos = self.pos_proj(biases) # 2Gh-1 * 2Gw-1, heads
            pos = pos + self.pos1(pos)
            pos = pos + self.pos2(pos)
            pos = self.pos3(pos)
        else:
            pos = self.pos3(self.pos2(self.pos1(self.pos_proj(biases))))
        return pos

class WindowAttention(nn.Module):
    def __init__(self, dim, idx, split_size=[8,8], dim_out=None, num_heads=6, attn_drop=0., proj_drop=0., qk_scale=None, position_bias=True):
        super().__init__()
        self.dim = dim
        self.dim_out = dim_out or dim
        self.split_size = split_size
        self.num_heads = num_heads
        self.idx = idx
        self.position_bias = position_bias

        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        if idx == 0:
            H_sp, W_sp = self.split_size[0], self.split_size[1]
        elif idx == 1:
            W_sp, H_sp = self.split_size[0], self.split_size[1]
        else:
            print ("ERROR MODE", idx)
            exit(0)
        self.H_sp = H_sp
        self.W_sp = W_sp

        if self.position_bias:
            self.pos = DynamicPosBias(self.dim // 4, self.num_heads, residual=False)
            # generate mother-set
            position_bias_h = torch.arange(1 - self.H_sp, self.H_sp)
            position_bias_w = torch.arange(1 - self.W_sp, self.W_sp)
            biases = torch.stack(torch.meshgrid([position_bias_h, position_bias_w]))
            biases = biases.flatten(1).transpose(0, 1).contiguous().float()
            self.register_buffer('rpe_biases', biases)

            # get pair-wise relative position index for each token inside the window
            coords_h = torch.arange(self.H_sp)
            coords_w = torch.arange(self.W_sp)
            coords = torch.stack(torch.meshgrid([coords_h, coords_w]))
            coords_flatten = torch.flatten(coords, 1)
            relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
            relative_coords = relative_coords.permute(1, 2, 0).contiguous()
            relative_coords[:, :, 0] += self.H_sp - 1
            relative_coords[:, :, 1] += self.W_sp - 1
            relative_coords[:, :, 0] *= 2 * self.W_sp - 1
            relative_position_index = relative_coords.sum(-1)
            self.register_buffer('relative_position_index', relative_position_index)

        self.attn_drop = nn.Dropout(attn_drop)

    def im2win(self, x, H, W):
        B, N, C = x.shape
        x = x.transpose(-2,-1).contiguous().view(B, C, H, W)
        x = img2windows(x, self.H_sp, self.W_sp)
        x = x.reshape(-1, self.H_sp* self.W_sp, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3).contiguous()
        return x

    def forward(self, qkv, H, W, mask=None):
        """
        Input: qkv: (B, 3*L, C), H, W, mask: (B, N, N), N is the window size
        Output: x (B, H, W, C)
        """
        q,k,v = qkv[0], qkv[1], qkv[2]

        B, L, C = q.shape
        assert L == H * W, "flatten img_tokens has wrong size"

        # partition the q,k,v, image to window
        q = self.im2win(q, H, W)
        k = self.im2win(k, H, W)
        v = self.im2win(v, H, W)

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))  # B head N C @ B head C N --> B head N N

        # calculate drpe
        if self.position_bias:
            pos = self.pos(self.rpe_biases)
            # select position bias
            relative_position_bias = pos[self.relative_position_index.view(-1)].view(
                self.H_sp * self.W_sp, self.H_sp * self.W_sp, -1)
            relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
            attn = attn + relative_position_bias.unsqueeze(0)

        N = attn.shape[3]

        # use mask for shift window
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)

        attn = nn.functional.softmax(attn, dim=-1, dtype=attn.dtype)
        attn = self.attn_drop(attn)

        x = (attn @ v)
        x = x.transpose(1, 2).reshape(-1, self.H_sp* self.W_sp, C)  # B head N N @ B head N C

        # merge the window, window to image
        x = windows2img(x, self.H_sp, self.W_sp, H, W)  # B H' W' C

        return x

class GL_SA(nn.Module):
    """Guided Local Self-Attention (GL-SA)."""
    # The implementation builds on CAT code https://github.com/zhengchen1999/CAT/blob/main/basicsr/archs/cat_arch.py
    def __init__(self, dim, num_heads,
                 split_size=[2,4], shift_size=[1,2], qkv_bias=False, qk_scale=None,
                 drop=0., attn_drop=0., idx=0, reso=64, rs_id=0):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.split_size = split_size
        self.shift_size = shift_size
        self.idx = idx
        self.rs_id = rs_id
        self.patches_resolution = reso
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.kernel = nn.Sequential(
            nn.Linear(256, dim*2, bias=False),
        )
        assert 0 <= self.shift_size[0] < self.split_size[0], "shift_size must in 0-split_size0"
        assert 0 <= self.shift_size[1] < self.split_size[1], "shift_size must in 0-split_size1"

        self.branch_num = 2

        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(drop)

        if num_heads == 1:
            self.attns = nn.ModuleList([
                WindowAttention(dim//2, idx=i, split_size=split_size, dim_out=dim//2, num_heads=num_heads, attn_drop=attn_drop, proj_drop=drop, qk_scale=qk_scale, position_bias=True)
                for i in range(self.branch_num)])
        else:
            self.attns = nn.ModuleList([
                WindowAttention(dim//2, idx=i, split_size=split_size, num_heads=num_heads//2, dim_out=dim//2,
                                qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop, position_bias=True)
                for i in range(self.branch_num)])

        if (self.rs_id % 2 == 0 and self.idx > 0 and (self.idx - 2) % 4 == 0) or (self.rs_id % 2 != 0 and self.idx % 4 == 0):
            attn_mask = self.calculate_mask(self.patches_resolution, self.patches_resolution)

            self.register_buffer("attn_mask_0", attn_mask[0])
            self.register_buffer("attn_mask_1", attn_mask[1])
        else:
            attn_mask = None

            self.register_buffer("attn_mask_0", None)
            self.register_buffer("attn_mask_1", None)

        self.get_v = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1,groups=dim) # DW Conv

    def calculate_mask(self, H, W):
        # The implementation builds on Swin Transformer code https://github.com/microsoft/Swin-Transformer/blob/main/models/swin_transformer.py
        # calculate attention mask for Rwin
        img_mask_0 = torch.zeros((1, H, W, 1))  # 1 H W 1 idx=0
        img_mask_1 = torch.zeros((1, H, W, 1))  # 1 H W 1 idx=1
        h_slices_0 = (slice(0, -self.split_size[0]),
                      slice(-self.split_size[0], -self.shift_size[0]),
                      slice(-self.shift_size[0], None))
        w_slices_0 = (slice(0, -self.split_size[1]),
                      slice(-self.split_size[1], -self.shift_size[1]),
                      slice(-self.shift_size[1], None))

        h_slices_1 = (slice(0, -self.split_size[1]),
                      slice(-self.split_size[1], -self.shift_size[1]),
                      slice(-self.shift_size[1], None))
        w_slices_1 = (slice(0, -self.split_size[0]),
                      slice(-self.split_size[0], -self.shift_size[0]),
                      slice(-self.shift_size[0], None))
        cnt = 0
        for h in h_slices_0:
            for w in w_slices_0:
                img_mask_0[:, h, w, :] = cnt
                cnt += 1
        cnt = 0
        for h in h_slices_1:
            for w in w_slices_1:
                img_mask_1[:, h, w, :] = cnt
                cnt += 1

        # calculate mask for H-Shift
        img_mask_0 = img_mask_0.view(1, H // self.split_size[0], self.split_size[0], W // self.split_size[1], self.split_size[1], 1)
        img_mask_0 = img_mask_0.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, self.split_size[0], self.split_size[1], 1) # nW, sw[0], sw[1], 1
        mask_windows_0 = img_mask_0.view(-1, self.split_size[0] * self.split_size[1])
        attn_mask_0 = mask_windows_0.unsqueeze(1) - mask_windows_0.unsqueeze(2)
        attn_mask_0 = attn_mask_0.masked_fill(attn_mask_0 != 0, float(-100.0)).masked_fill(attn_mask_0 == 0, float(0.0))

        # calculate mask for V-Shift
        img_mask_1 = img_mask_1.view(1, H // self.split_size[1], self.split_size[1], W // self.split_size[0], self.split_size[0], 1)
        img_mask_1 = img_mask_1.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, self.split_size[1], self.split_size[0], 1) # nW, sw[1], sw[0], 1
        mask_windows_1 = img_mask_1.view(-1, self.split_size[1] * self.split_size[0])
        attn_mask_1 = mask_windows_1.unsqueeze(1) - mask_windows_1.unsqueeze(2)
        attn_mask_1 = attn_mask_1.masked_fill(attn_mask_1 != 0, float(-100.0)).masked_fill(attn_mask_1 == 0, float(0.0))

        return attn_mask_0, attn_mask_1

    def forward(self, x, Z, H, W):
        """
        Input: x: (B, H*W, C), x_size: (H, W)
        Output: x: (B, H*W, C)
        """

        B, L, C = x.shape
        assert L == H * W, "flatten img_tokens has wrong size"

        # Guided by prior Z: affine modulation of qkv (Eq. 4)
        Z=self.kernel(Z).view(-1,C*2,1,1)
        Z_scale,Z_shift=Z.chunk(2, dim=1)
        x = to_4d(x,H,W)
        x = x*Z_scale+Z_shift
        x = to_3d(x)

        qkv = self.qkv(x).reshape(B, -1, 3, C).permute(2, 0, 1, 3) # 3, B, HW, C
        # v without partition
        v = qkv[2].transpose(-2,-1).contiguous().view(B, C, H, W)


        max_split_size = max(self.split_size[0], self.split_size[1])
        pad_l = pad_t = 0
        pad_r = (max_split_size - W % max_split_size) % max_split_size
        pad_b = (max_split_size - H % max_split_size) % max_split_size

        qkv = qkv.reshape(3*B, H, W, C).permute(0, 3, 1, 2) # 3B C H W
        qkv = F.pad(qkv, (pad_l, pad_r, pad_t, pad_b)).reshape(3, B, C, -1).transpose(-2, -1) # l r t b
        _H = pad_b + H
        _W = pad_r + W
        _L = _H * _W

        if (self.rs_id % 2 == 0 and self.idx > 0 and (self.idx - 2) % 4 == 0) or (self.rs_id % 2 != 0 and self.idx % 4 == 0):
            qkv = qkv.view(3, B, _H, _W, C)
            # H-Shift
            qkv_0 = torch.roll(qkv[:,:,:,:,:C//2], shifts=(-self.shift_size[0], -self.shift_size[1]), dims=(2, 3))
            qkv_0 = qkv_0.view(3, B, _L, C//2)
            # V-Shift
            qkv_1 = torch.roll(qkv[:,:,:,:,C//2:], shifts=(-self.shift_size[1], -self.shift_size[0]), dims=(2, 3))
            qkv_1 = qkv_1.view(3, B, _L, C//2)

            if self.patches_resolution != _H or self.patches_resolution != _W:
                mask_tmp = self.calculate_mask(_H, _W)
                # H-Rwin
                x1_shift = self.attns[0](qkv_0, _H, _W, mask=mask_tmp[0].to(x.device))
                # V-Rwin
                x2_shift = self.attns[1](qkv_1, _H, _W, mask=mask_tmp[1].to(x.device))

            else:
                # H-Rwin
                x1_shift = self.attns[0](qkv_0, _H, _W, mask=self.attn_mask_0)
                # V-Rwin
                x2_shift = self.attns[1](qkv_1, _H, _W, mask=self.attn_mask_1)

            x1 = torch.roll(x1_shift, shifts=(self.shift_size[0], self.shift_size[1]), dims=(1, 2))
            x2 = torch.roll(x2_shift, shifts=(self.shift_size[1], self.shift_size[0]), dims=(1, 2))
            x1 = x1[:, :H, :W, :].reshape(B, L, C//2)
            x2 = x2[:, :H, :W, :].reshape(B, L, C//2)
            # Concat
            attened_x = torch.cat([x1,x2], dim=2)
        else:
            # V-Rwin
            x1 = self.attns[0](qkv[:,:,:,:C//2], _H, _W)[:, :H, :W, :].reshape(B, L, C//2)
            # H-Rwin
            x2 = self.attns[1](qkv[:,:,:,C//2:], _H, _W)[:, :H, :W, :].reshape(B, L, C//2)
            # Concat
            attened_x = torch.cat([x1,x2], dim=2)

        # mix
        lcm = self.get_v(v)
        lcm = lcm.permute(0, 2, 3, 1).contiguous().view(B, L, C)

        x = attened_x + lcm

        x = self.proj(x)
        x = self.proj_drop(x)

        return x

class GRG_SA(nn.Module):
    """
    Guided Recursive-Generalized Self-Attention (GRG-SA).
    Args:
        dim (int): Number of input channels.
        num_heads (int): Number of attention heads.
        qkv_bias (bool, optional):  If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set
        attn_drop (float, optional): Dropout ratio of attention weight. Default: 0.0
        proj_drop (float, optional): Dropout ratio of output. Default: 0.0
        c_ratio (float): channel adjustment factor.
    """
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., c_ratio=0.5):
        super(GRG_SA, self).__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."
        self.num_heads = num_heads
        head_dim = dim // num_heads

        self.cr = int(dim * c_ratio) # scaled channel dimension

        # self.scale = qk_scale or head_dim ** -0.5
        self.scale = qk_scale or (head_dim * c_ratio) ** -0.5

        self.kernel = nn.Sequential(
            nn.Linear(256, dim*2, bias=False),
        ) # 

        # RGM
        self.reduction1 = nn.Conv2d(dim, dim, kernel_size=4, stride=4, groups=dim)
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1,groups=dim)
        self.conv = nn.Conv2d(dim, self.cr, kernel_size=1, stride=1)
        self.norm_act = nn.Sequential(
            nn.LayerNorm(self.cr),
            nn.GELU())
        # CA
        self.q = nn.Linear(dim, self.cr, bias=qkv_bias)
        self.k = nn.Linear(self.cr, self.cr, bias=qkv_bias)
        self.v = nn.Linear(self.cr, dim, bias=qkv_bias)

        # CPE
        self.cpe = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim)

        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, Z, H, W):
        B, N, C = x.shape

        _scale = 1
        # guided by prior Z (Eq. 4)
        Z=self.kernel(Z).view(-1,C*2,1,1)
        Z_scale,Z_shift=Z.chunk(2, dim=1)
        x = to_4d(x,H,W)
        x = x*Z_scale+Z_shift
        x = to_3d(x)

        # reduction
        _x = x.permute(0, 2, 1).reshape(B, C, H, W).contiguous()

        if self.training:
            _time = max(int(math.log(H//4, 4)), int(math.log(W//4, 4)))
        else:
            _time = max(int(math.log(H//16, 4)), int(math.log(W//16, 4)))
            if _time < 2: _time = 2 # testing _time must equal or larger than training _time (2)

        _scale = 4 ** _time

        # Recursion xT
        for _ in range(_time):
            _x = self.reduction1(_x)

        _x = self.conv(self.dwconv(_x)).reshape(B, self.cr, -1).permute(0, 2, 1).contiguous()  # shape=(B, N', C')
        _x = self.norm_act(_x)

        # q, k, v, where q_shape=(B, N, C'), k_shape=(B, N', C'), v_shape=(B, N', C)
        q = self.q(x).reshape(B, N, self.num_heads, int(self.cr / self.num_heads)).permute(0, 2, 1, 3)
        k = self.k(_x).reshape(B, -1, self.num_heads, int(self.cr / self.num_heads)).permute(0, 2, 1, 3)
        v = self.v(_x).reshape(B, -1, self.num_heads, int(C / self.num_heads)).permute(0, 2, 1, 3)

        # corss-attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        # CPE
        # v_shape=(B, H, N', C//H)
        v = v + self.cpe(v.transpose(1, 2).reshape(B, -1, C).transpose(1, 2).contiguous().view(B, C, H // _scale, W // _scale)).view(B, C, -1).view(B, self.num_heads, int(C / self.num_heads), -1).transpose(-1, -2)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        return x

class PGTB(nn.Module):
    """Prior Guided Transformer Block (PGTB), composed of DRLA and DGFN."""
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0.,
                 attn_drop=0., drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, idx=0,
                 rs_id=0, split_size=[2,4], shift_size=[1,2], reso=64, c_ratio=0.5, layerscale_value=1e-4):
        super(PGTB, self).__init__()

        self.norm1 = LayerNorm(dim, LayerNorm_type)
        # DRLA: dynamically alternates GL-SA (even idx) and GRG-SA (odd idx)
        if idx % 2 == 0:
            self.drla = GL_SA(
                dim, split_size=split_size, shift_size=shift_size, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop,
                drop=drop, idx=idx, reso=reso, rs_id=rs_id
            )
        else:
            self.drla = GRG_SA(
                dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop,
                proj_drop=drop, c_ratio=c_ratio
            )
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.dgfn = DGFN(dim, ffn_expansion_factor, bias)

        # HFI (Eq. 12): learnable alpha_l weights the residual of the l-th PGTB
        self.alpha = nn.Parameter(layerscale_value * torch.ones((dim)), requires_grad=True)

    def forward(self, y, x_size):
        x = y[0]
        Z = y[1]
        H , W = x_size
        res = x
        #print('ttttttttttttx.shape',x.shape)
        x = x + self.drop_path(self.drla(self.norm1(x), Z, H, W))
        x = x + self.drop_path(self.dgfn(self.norm2(x), Z, x_size))

        x = x + (res * self.alpha)

        return x



class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super(OverlapPatchEmbed, self).__init__()

        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x):
        x = self.proj(x)

        return x



class Downsample(nn.Module):
    def __init__(self, n_feat):
        super(Downsample, self).__init__()

        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat//2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelUnshuffle(2))

    def forward(self, x):
        return self.body(x)

class Upsample(nn.Module):
    def __init__(self, n_feat):
        super(Upsample, self).__init__()

        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat*2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelShuffle(2))

    def forward(self, x):
        return self.body(x)

class GDAformerLayer(nn.Module):

    def __init__(   self,
                    dim,
                    reso,
                    num_heads,
                    ffn_expansion_factor,
                    bias,
                    LayerNorm_type,
                    mlp_ratio=4.,
                    qkv_bias=False,
                    qk_scale=None,
                    drop=0.,
                    attn_drop=0.,
                    drop_paths=None,
                    act_layer=nn.GELU,
                    norm_layer=nn.LayerNorm,
                    depth=2,
                    use_chk=False,
                    rs_id=0,
                    split_size=[2,4],
                    c_ratio = 0.5):
        super().__init__()
        self.use_chk = use_chk
        self.reso = reso
        self.num_transformer_blocks = depth
        print(f"GDAformerLayer {self.reso}x{self.reso} has {self.num_transformer_blocks} TransformerBlocks")
        self.blocks = nn.ModuleList([
            PGTB(
                dim=dim,
                num_heads=num_heads,
                ffn_expansion_factor=ffn_expansion_factor,
                bias=bias,
                LayerNorm_type=LayerNorm_type,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop,
                attn_drop=attn_drop,
                drop_path=drop_paths[i],
                act_layer=act_layer,
                norm_layer=norm_layer,
                idx = i,
                rs_id = rs_id,
                split_size = split_size,
                shift_size = [split_size[0]//2, split_size[1]//2],
                c_ratio = c_ratio,
            )for i in range(depth)])
        self.conv = nn.Conv2d(dim, dim, 3, 1, 1)


    def forward(self,y):
        """
        Input: x: (B, H*W, C), x_size: (H, W)
        Output: x: (B, H*W, C)
        """
        x=y[0]
        Z=y[1]
        H, W = y[2]
        #print('rrr11111111111111111',x.shape)
        x = to_3d(x)
        #print('r22222222222222',x.shape)
        res = x
        for blk in self.blocks:
            x = blk([x,Z],[H, W])
        x = rearrange(x, "b (h w) c -> b c h w", h=H, w=W)
        x = self.conv(x)
        x = rearrange(x, "b c h w -> b (h w) c")
        x = res + x

        x = to_4d(x, H, W)
        return x

class GDAformer(nn.Module):
    """Guided Dynamic Attention Transformer (GDAformer)."""
    def __init__(self,
                 inp_channels=4,
                 out_channels=3,
                 dim = 48,
                 num_blocks = [4,6,6,8],
                 num_refinement_blocks = 4,
                 heads = [1,2,4,8],
                 ffn_expansion_factor = 2.66,
                 bias = False,
                 LayerNorm_type = 'WithBias',   ## Other option 'BiasFree'
                 dual_pixel_task = False,        ## True for dual-pixel defocus deblurring only. Also set inp_channels=6
                 mlp_ratio=4.,
                 qkv_bias=True,
                 qk_scale=None,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.1,
                 act_layer=nn.GELU,
                 norm_layer=nn.LayerNorm,
                 use_chk=False,
                 split_size=[8,32],
                 c_ratio=0.5,
                 ):

        super(GDAformer, self).__init__()

        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, np.sum(num_blocks))]

        self.encoder_level1 = nn.Sequential(*[GDAformerLayer(dim=dim,
                                                            num_heads=heads[0],
                                                            ffn_expansion_factor=ffn_expansion_factor,
                                                            bias=bias,
                                                            LayerNorm_type=LayerNorm_type,
                                                            reso=256,
                                                            mlp_ratio=mlp_ratio,
                                                            qkv_bias=qkv_bias,
                                                            qk_scale=qk_scale,
                                                            drop=drop_rate,
                                                            attn_drop=attn_drop_rate,
                                                            drop_paths=dpr[sum(num_blocks[:0]):sum(num_blocks[:0 + 1])],
                                                            act_layer=act_layer,
                                                            norm_layer=norm_layer,
                                                            depth=num_blocks[0],
                                                            use_chk=use_chk,
                                                            rs_id=0,
                                                            split_size=split_size,
                                                            c_ratio=c_ratio

                                                            ) ])

        self.down1_2 = Downsample(dim) ## From Level 1 to Level 2
        self.encoder_level2 = nn.Sequential(*[GDAformerLayer(dim=int(dim*2**1),
                                                            num_heads=heads[1],
                                                            ffn_expansion_factor=ffn_expansion_factor,
                                                            bias=bias,
                                                            LayerNorm_type=LayerNorm_type,
                                                            reso=256,
                                                            mlp_ratio=mlp_ratio,
                                                            qkv_bias=qkv_bias,
                                                            qk_scale=qk_scale,
                                                            drop=drop_rate,
                                                            attn_drop=attn_drop_rate,
                                                            drop_paths=dpr[sum(num_blocks[:1]):sum(num_blocks[:1 + 1])],
                                                            act_layer=act_layer,
                                                            norm_layer=norm_layer,
                                                            depth=num_blocks[1],
                                                            use_chk=use_chk,
                                                            rs_id=1,
                                                            split_size=split_size,
                                                            c_ratio=c_ratio
                                                            )])

        self.down2_3 = Downsample(int(dim*2**1)) ## From Level 2 to Level 3
        self.encoder_level3 = nn.Sequential(*[GDAformerLayer(dim=int(dim*2**2),
                                                            num_heads=heads[2],
                                                            ffn_expansion_factor=ffn_expansion_factor,
                                                            bias=bias,
                                                            LayerNorm_type=LayerNorm_type,
                                                            mlp_ratio=mlp_ratio,
                                                            reso=256,
                                                            qkv_bias=qkv_bias,
                                                            qk_scale=qk_scale,
                                                            drop=drop_rate,
                                                            attn_drop=attn_drop_rate,
                                                            drop_paths=dpr[sum(num_blocks[:2]):sum(num_blocks[:2 + 1])],
                                                            act_layer=act_layer,
                                                            norm_layer=norm_layer,
                                                            depth=num_blocks[2],
                                                            use_chk=use_chk,
                                                            rs_id=2,
                                                            split_size=split_size,
                                                            c_ratio=c_ratio
                                                            )])

        self.down3_4 = Downsample(int(dim*2**2)) ## From Level 3 to Level 4
        self.latent = nn.Sequential(*[GDAformerLayer(dim=int(dim*2**3),
                                                    num_heads=heads[3],
                                                    ffn_expansion_factor=ffn_expansion_factor,
                                                    bias=bias,
                                                    LayerNorm_type=LayerNorm_type,
                                                    reso=256,
                                                    mlp_ratio=mlp_ratio,
                                                    qkv_bias=qkv_bias,
                                                    qk_scale=qk_scale,
                                                    drop=drop_rate,
                                                    attn_drop=attn_drop_rate,
                                                    drop_paths=dpr[sum(num_blocks[:3]):sum(num_blocks[:3 + 1])],
                                                    act_layer=act_layer,
                                                    norm_layer=norm_layer,
                                                    depth=num_blocks[3],
                                                    use_chk=use_chk,
                                                    rs_id=3,
                                                    split_size=split_size,
                                                    c_ratio=c_ratio
                                                    )])

        self.up4_3 = Upsample(int(dim*2**3)) ## From Level 4 to Level 3
        self.reduce_chan_level3 = nn.Conv2d(int(dim*2**3), int(dim*2**2), kernel_size=1, bias=bias)
        self.decoder_level3 = nn.Sequential(*[GDAformerLayer(dim=int(dim*2**2),
                                                            num_heads=heads[2],
                                                            ffn_expansion_factor=ffn_expansion_factor,
                                                            bias=bias, LayerNorm_type=LayerNorm_type,
                                                            reso=256,
                                                            mlp_ratio=mlp_ratio,
                                                            qkv_bias=qkv_bias,
                                                            qk_scale=qk_scale,
                                                            drop=drop_rate,
                                                            attn_drop=attn_drop_rate,
                                                            drop_paths=dpr[sum(num_blocks[:2]):sum(num_blocks[:2 + 1])],
                                                            act_layer=act_layer,
                                                            norm_layer=norm_layer,
                                                            depth=num_blocks[2],
                                                            use_chk=use_chk,
                                                            rs_id=2,
                                                            split_size=split_size,
                                                            c_ratio=c_ratio
                                                            )])


        self.up3_2 = Upsample(int(dim*2**2)) ## From Level 3 to Level 2
        self.reduce_chan_level2 = nn.Conv2d(int(dim*2**2), int(dim*2**1), kernel_size=1, bias=bias)
        self.decoder_level2 = nn.Sequential(*[GDAformerLayer(dim=int(dim*2**1),
                                                            num_heads=heads[1],
                                                            ffn_expansion_factor=ffn_expansion_factor,
                                                            bias=bias,
                                                            LayerNorm_type=LayerNorm_type,
                                                            reso=256,
                                                            mlp_ratio=mlp_ratio,
                                                            qkv_bias=qkv_bias,
                                                            qk_scale=qk_scale,
                                                            drop=drop_rate,
                                                            attn_drop=attn_drop_rate,
                                                            drop_paths=dpr[sum(num_blocks[:1]):sum(num_blocks[:1 + 1])],
                                                            act_layer=act_layer,
                                                            norm_layer=norm_layer,
                                                            depth=num_blocks[1],
                                                            use_chk=use_chk,
                                                            rs_id=1,
                                                            split_size=split_size,
                                                            c_ratio=c_ratio
                                                            )])

        self.up2_1 = Upsample(int(dim*2**1))  ## From Level 2 to Level 1  (NO 1x1 conv to reduce channels)

        self.decoder_level1 = nn.Sequential(*[GDAformerLayer(dim=int(dim*2**1),
                                                            num_heads=heads[0],
                                                            ffn_expansion_factor=ffn_expansion_factor,
                                                            bias=bias,
                                                            LayerNorm_type=LayerNorm_type,
                                                            reso=256,
                                                            mlp_ratio=mlp_ratio,
                                                            qkv_bias=qkv_bias,
                                                            qk_scale=qk_scale,
                                                            drop=drop_rate,
                                                            attn_drop=attn_drop_rate,
                                                            drop_paths=dpr[sum(num_blocks[:0]):sum(num_blocks[:0 + 1])],
                                                            act_layer=act_layer,
                                                            norm_layer=norm_layer,
                                                            depth=num_blocks[0],
                                                            use_chk=use_chk,
                                                            rs_id=0,
                                                            split_size=split_size,
                                                            c_ratio=c_ratio
                                                            )])

        #self.refinement = nn.Sequential(*[PGTB(dim=int(dim*2**1), num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_refinement_blocks)])

        self.dual_pixel_task = dual_pixel_task
        if self.dual_pixel_task:
            self.skip_conv = nn.Conv2d(dim, int(dim*2**1), kernel_size=1, bias=bias)

        self.output = nn.Conv2d(int(dim*2**1), out_channels, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, inp_img,Z):
        _, _, H, W = inp_img.shape
        x_size = [H, W]

        inp_enc_level1 = self.patch_embed(inp_img)
        out_enc_level1 = self.encoder_level1([inp_enc_level1, Z, x_size])

        inp_enc_level2 = self.down1_2(out_enc_level1)
        x_size = inp_enc_level2.shape[-2:]
        out_enc_level2 = self.encoder_level2([inp_enc_level2, Z, x_size])

        inp_enc_level3 = self.down2_3(out_enc_level2)
        x_size = inp_enc_level3.shape[-2:]
        out_enc_level3 = self.encoder_level3([inp_enc_level3, Z, x_size])

        inp_enc_level4 = self.down3_4(out_enc_level3)
        x_size = inp_enc_level4.shape[-2:]
        latent = self.latent([inp_enc_level4, Z, x_size])

        inp_dec_level3 = self.up4_3(latent)
        inp_dec_level3 = torch.cat([inp_dec_level3, out_enc_level3], 1)
        inp_dec_level3 = self.reduce_chan_level3(inp_dec_level3)
        x_size = inp_dec_level3.shape[-2:]
        out_dec_level3 = self.decoder_level3([inp_dec_level3, Z, x_size])

        inp_dec_level2 = self.up3_2(out_dec_level3)
        inp_dec_level2 = torch.cat([inp_dec_level2, out_enc_level2], 1)
        inp_dec_level2 = self.reduce_chan_level2(inp_dec_level2)
        x_size = inp_dec_level2.shape[-2:]
        out_dec_level2 = self.decoder_level2([inp_dec_level2, Z, x_size])

        inp_dec_level1 = self.up2_1(out_dec_level2)
        inp_dec_level1 = torch.cat([inp_dec_level1, out_enc_level1], 1)
        x_size = inp_dec_level1.shape[-2:]
        out_dec_level1 = self.decoder_level1([inp_dec_level1, Z, x_size])

        #out_dec_level1,_ = self.refinement([out_dec_level1,Z])

        if self.dual_pixel_task:
            out_dec_level1 = out_dec_level1 + self.skip_conv(inp_enc_level1)
            out_dec_level1 = self.output(out_dec_level1)
        else:
            out_dec_level1 = self.output(out_dec_level1) #+ inp_img


        return out_dec_level1

class PEN(nn.Module):
    """Prior Extraction Network (PEN)."""
    def __init__(self,n_feats = 64, n_encoder_res = 6):
        super(PEN, self).__init__()
        E1=[nn.Conv2d(64, n_feats, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, True)]
        E2=[
            common.ResBlock(
                common.default_conv, n_feats, kernel_size=3
            ) for _ in range(n_encoder_res)
        ]
        E3=[
            nn.Conv2d(n_feats, n_feats * 2, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, True),
            nn.Conv2d(n_feats * 2, n_feats * 2, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, True),
            nn.Conv2d(n_feats * 2, n_feats * 4, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, True),
            nn.AdaptiveAvgPool2d(1),
        ]
        E=E1+E2+E3
        self.encoder = nn.Sequential(
            *E
        )
        self.mlp = nn.Sequential(
            nn.Linear(n_feats * 4, n_feats * 4),
            nn.LeakyReLU(0.1, True),
            nn.Linear(n_feats * 4, n_feats * 4),
            nn.LeakyReLU(0.1, True)
        )
        self.pixel_unshuffle = nn.PixelUnshuffle(4)
    def forward(self, masked_img):
        # D = PEN_S2(PixelUnshuffle(I_Mask)) : conditional vector for the DM
        x = self.pixel_unshuffle(masked_img)
        fea = self.encoder(x).squeeze(-1).squeeze(-1)
        D = self.mlp(fea)

        return D

class ResMLP(nn.Module):
    def __init__(self,n_feats = 512):
        super(ResMLP, self).__init__()
        self.resmlp = nn.Sequential(
            nn.Linear(n_feats , n_feats ),
            nn.LeakyReLU(0.1, True),
        )
    def forward(self, x):
        res=self.resmlp(x)
        # res=res+x
        return res

class denoise(nn.Module):
    def __init__(self,n_feats = 64, n_denoise_res = 5,timesteps=5):
        super(denoise, self).__init__()
        self.max_period=timesteps*10
        n_featsx4=4*n_feats
        resmlp = [
            nn.Linear(n_featsx4*2+1, n_featsx4),
            nn.LeakyReLU(0.1, True),
        ]
        for _ in range(n_denoise_res):
            resmlp.append(ResMLP(n_featsx4))
        self.resmlp=nn.Sequential(*resmlp)

    def forward(self, Z_t, t, D):
        t=t.float()
        t =t/self.max_period
        t=t.view(-1,1)
        D = torch.cat([D, t, Z_t], dim=1)

        fea = self.resmlp(D)

        return fea

class GDAformerS2(nn.Module):
    def __init__(self,
                 n_encoder_res=6,
                 inp_channels=3,
                 out_channels=3,
                 dim = 48,
                 num_blocks = [4,6,6,8],
                 num_refinement_blocks = 4,
                 heads = [1,2,4,8],
                 ffn_expansion_factor = 2.66,
                 bias = False,
                 LayerNorm_type = 'WithBias',   ## Other option 'BiasFree'
                 dual_pixel_task = False,        ## True for dual-pixel defocus deblurring only. Also set inp_channels=6,
                 n_denoise_res = 1,
                 linear_start= 0.1,
                 linear_end= 0.99,
                 timesteps = 4 ):
        super(GDAformerS2, self).__init__()

        # Generator
        self.gdaformer = GDAformer(
            inp_channels=inp_channels,
            out_channels=out_channels,
            dim = dim,
            num_blocks = num_blocks,
            num_refinement_blocks = num_refinement_blocks,
            heads = heads,
            ffn_expansion_factor = ffn_expansion_factor,
            bias = bias,
            LayerNorm_type = LayerNorm_type,   ## Other option 'BiasFree'
            dual_pixel_task = dual_pixel_task       ## True for dual-pixel defocus deblurring only. Also set inp_channels=6
        )
        self.pen_s2 = PEN(n_feats=64, n_encoder_res=n_encoder_res)

        self.denoise= denoise(n_feats=64, n_denoise_res=n_denoise_res,timesteps=timesteps)

        self.diffusion = DDPM(denoise=self.denoise, pen_s2=self.pen_s2 ,n_feats=64,linear_start= linear_start,
                              linear_end= linear_end, timesteps = timesteps)

    def forward(self, img, deg_prepT=None):
        if self.training:
            Z_hat, Z_hat_list = self.diffusion(img, deg_prepT)

            sr = self.gdaformer(img, Z_hat)

            return sr, Z_hat_list
        else:
            Z_hat = self.diffusion(img)

            sr = self.gdaformer(img, Z_hat)
            return sr, None
