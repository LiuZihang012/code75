import os
import sys
import math
import json
import random
import argparse
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from torchvision.utils import save_image
from PIL import Image
from tqdm import tqdm

Image.MAX_IMAGE_PIXELS = None

CONTENT_DIR = r"/content/dataset/Dataset/content"               
STYLE_DIR = r"/content/dataset/Dataset/style"                                       
OUTPUT_DIR = r"output"  

MOS_CSV = r""

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


@dataclass
class Config:
    img_size: int = 256                
    batch_size: int = 4              
    epochs: int = 100                  
    lr: float = 1e-4                     
    weight_decay: float = 1e-5         
    num_workers: int = 0                
    max_content: int = 0                
    max_style: int = 0                 
    num_test: int = 1000               
    epoch_eval_images: int = 500         
    epoch_fid: int = 1              
    seed: int = 42
    log_every: int = 500                 
    sample_every: int = 500
    region: int = 4                     
    num_scales: int = 3              
    num_sem_regions: int = 8            
    alpha_max: float = 1.0              
    topk: int = 16                  
    vit_dim: int = 256                  
    vit_heads: int = 8
    vit_depth: int = 2
    patch: int = 2                     
    w_content: float = 1.0
    w_style: float = 1e6              
                                        
    w_struct: float = 5.0
    w_color: float = 10.0
    w_tv: float = 1.0
    w_sep: float = 0.1                
    lam_dec: float = 1.0                 
    lam_sem: float = 1.0             


def list_images(root):
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Folder does not exist: {root}")
    files = []
    for dp, _, fn in tqdm(os.walk(root), desc=f"Scanning {os.path.basename(root) or root}",
                          unit="folder", leave=False):
        for f in fn:
            if f.lower().endswith(IMG_EXT):
                files.append(os.path.join(dp, f))
    files.sort()
    if not files:
        raise FileNotFoundError(
            f"No images found under: {root}\n"
            f"Check that the dataset is unzipped and that the folder contains .jpg/.png files.")
    return files

def split_files(files, num_test, seed):
    files = list(files)
    random.Random(seed).shuffle(files)
    num_test = min(num_test, max(1, len(files) // 10))
    return files[num_test:], files[:num_test]


class PairDataset(Dataset):
    def __init__(self, content_files, style_files, size=256, train=True):
        self.c, self.s, self.train = content_files, style_files, train
        if train:
            self.tf = transforms.Compose([
                transforms.Resize(size + 32), transforms.RandomCrop(size),
                transforms.RandomHorizontalFlip(), transforms.ToTensor()])
        else:
            self.tf = transforms.Compose([
                transforms.Resize(size), transforms.CenterCrop(size), transforms.ToTensor()])

    def __len__(self):
        return len(self.c)

    def __getitem__(self, i):
        j = random.randrange(len(self.s)) if self.train else i % len(self.s)
        c = Image.open(self.c[i]).convert("RGB")
        s = Image.open(self.s[j]).convert("RGB")
        return self.tf(c), self.tf(s)


def spatial_grad(x):
    gx = F.pad(x[..., :, 1:] - x[..., :, :-1], (0, 1, 0, 0))
    gy = F.pad(x[..., 1:, :] - x[..., :-1, :], (0, 0, 0, 1))
    return gx, gy


def conv3(cin, cout):
    return nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(cin, cout, 3))


class SE(nn.Module):

    def __init__(self, c, r=16):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(c, c // r), nn.ReLU(inplace=True),
                                 nn.Linear(c // r, c), nn.Sigmoid())

    def forward(self, x):
        w = self.mlp(x.mean((2, 3)))
        return x * w[:, :, None, None]


class VGGEncoder(nn.Module):

    def __init__(self, pretrained=True):
        super().__init__()
        w = models.VGG19_Weights.IMAGENET1K_V1 if pretrained else None
        feats = models.vgg19(weights=w).features
        self.slices = nn.ModuleList([feats[:2], feats[2:7], feats[7:12], feats[12:21]])
        for p in self.parameters():
            p.requires_grad = False
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode=True):       
        return super().train(False)

    def forward(self, x):            
        x = (x - self.mean) / self.std
        out = []
        for s in self.slices:
            x = s(x)
            out.append(x)
        return out


def regional_descriptor(f, r):
    avg = F.avg_pool2d(f, r)
    mx = F.max_pool2d(f, r)
    var = F.avg_pool2d(f * f, r) - avg * avg
    std = torch.sqrt(var.clamp_min(0) + 1e-6)
    return torch.cat([avg, mx, std], 1)                       


class TopologyRouting(nn.Module):

    def __init__(self, d, hidden=128):
        super().__init__()
        self.hidden = hidden
        self.wi = nn.Conv2d(d, hidden, 1)
        self.wj = nn.Conv2d(d, hidden, 1, bias=False)
        self.wpos = nn.Linear(2, hidden, bias=False)
        self.wout = nn.Parameter(torch.randn(hidden) * 0.05)
        self.proj = nn.Conv2d(d, d, 1)                       
        self.gamma = nn.Parameter(torch.tensor(0.1))     
        offs = torch.tensor([[k // 3 - 1, k % 3 - 1] for k in range(9)], dtype=torch.float32)
        self.register_buffer("offs", offs)

    def forward(self, D):
        B, d, h, w = D.shape
        N = h * w
        a = self.wi(D).flatten(2).unsqueeze(2)                                  
        b = F.unfold(self.wj(D), 3, padding=1).view(B, self.hidden, 9, N)     
        pos = self.wpos(self.offs).t().view(1, self.hidden, 9, 1)
        e = torch.einsum("bhkn,h->bkn", F.relu(a + b + pos), self.wout)         
        valid = F.unfold(torch.ones(1, 1, h, w, device=D.device), 3, padding=1).view(1, 9, N) > 0.5
        valid = valid.clone()
        valid[:, 4] = False                                                    
        alpha = torch.softmax(e.masked_fill(~valid, -1e4), dim=1)               
        dn = F.unfold(D, 3, padding=1).view(B, d, 9, N)
        agg = (dn * alpha.unsqueeze(1)).sum(2).view(B, d, h, w)                  
        return D + self.gamma * self.proj(agg)                                


class RegionReconstruct(nn.Module):
    def __init__(self, d, c):
        super().__init__()
        self.reduce = nn.Conv2d(d, c, 1)
        self.smooth = conv3(c, c)

    def forward(self, D, size):
        x = F.interpolate(self.reduce(D), size=size, mode="nearest")
        return self.smooth(x)


class SCFE(nn.Module):
    def __init__(self, c=512, region=4, num_scales=3):
        super().__init__()
        self.r = region
        self.route_c, self.route_s = TopologyRouting(3 * c), TopologyRouting(3 * c)
        self.rec_c, self.rec_s = RegionReconstruct(3 * c, c), RegionReconstruct(3 * c, c)
        self.attn = nn.Conv2d(3 * c, c, 1)
        self.beta = nn.Parameter(torch.tensor(0.5))
        self.ms = nn.ModuleList([
            nn.Sequential(nn.ReflectionPad2d(2 ** i), nn.Conv2d(c, c, 3, dilation=2 ** i))
            for i in range(num_scales)])
        self.scale_logits = nn.Parameter(torch.zeros(num_scales))
        self.cal_c, self.cal_s = SE(c), SE(c)

    def forward(self, fc, fs):
        H, W = fc.shape[-2:]
        assert H % self.r == 0 and W % self.r == 0, "feature size must be divisible by region size"
        Dc = self.route_c(regional_descriptor(fc, self.r))
        Ds = self.route_s(regional_descriptor(fs, self.r))
        Rc, Rs = self.rec_c(Dc, (H, W)), self.rec_s(Ds, (H, W))
        gx, gy = spatial_grad(fc)
        A = torch.sigmoid(self.attn(torch.cat([fc, gx, gy], 1)))
        fc_ref = fc + self.beta * A * fc                                       
        w = torch.softmax(self.scale_logits, 0)                            
        fs_ms = sum(w[i] * m(fs) for i, m in enumerate(self.ms))                
        return self.cal_c(fc_ref + Rc), self.cal_s(fs_ms + Rs)


def _proj_net(c):
    return nn.Sequential(conv3(c, c), nn.ReLU(inplace=True), nn.Conv2d(c, c, 1))


def _cross_cov_loss(a, b):
    B, C, H, W = a.shape
    za = a.flatten(2) - a.flatten(2).mean(-1, keepdim=True)
    zb = b.flatten(2) - b.flatten(2).mean(-1, keepdim=True)
    cov = torch.bmm(za, zb.transpose(1, 2)) / (H * W)
    return (cov ** 2).sum((1, 2)).mean() / (C * C)


class CSAPE(nn.Module):
    def __init__(self, c=512, K=8, alpha_max=1.0, lam_dec=1.0, lam_sem=1.0):
        super().__init__()
        self.K, self.alpha_max, self.lam_dec, self.lam_sem = K, alpha_max, lam_dec, lam_sem
        self.p_cc, self.p_ca = _proj_net(c), _proj_net(c)        
        self.p_sa, self.p_sc = _proj_net(c), _proj_net(c)        
        self.proto = nn.Parameter(torch.randn(K, c))
        self.log_temp = nn.Parameter(torch.tensor(math.log(10.0)))
        self.strength = nn.Sequential(nn.LayerNorm(c + 1), nn.Linear(c + 1, 128), nn.ReLU(), nn.Linear(128, 1))  
        self.protect = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, 128), nn.ReLU(), nn.Linear(128, 1))         
        self.style_proj = nn.Conv2d(c, c, 1)                                                                  
        self.gate = nn.Conv2d(2 * c + 1, c, 3, padding=1)                                                

    def forward(self, fc, fs):
        B, C, H, W = fc.shape
        fcc, fca = self.p_cc(fc), self.p_ca(fc)
        fsa, fsc = self.p_sa(fs), self.p_sc(fs)
        l_dec = _cross_cov_loss(fcc, fca) + _cross_cov_loss(fsa, fsc)
        l_sem = F.l1_loss(fcc, fc.detach())                       
        l_sep = self.lam_dec * l_dec + self.lam_sem * l_sem
        flat = fc.flatten(2)                                     
        cos = torch.einsum("kc,bcn->bkn", F.normalize(self.proto, dim=1), F.normalize(flat, dim=1))
        M = torch.softmax(cos * self.log_temp.exp(), dim=1)     
        mass = M.sum(-1) + 1e-6                                   
        sem = torch.einsum("bkn,bcn->bkc", M, flat) / mass.unsqueeze(-1)
        gx, gy = spatial_grad(fc)
        tex_map = (gx.abs() + gy.abs()).mean(1).flatten(1)        
        tex = (M * tex_map.unsqueeze(1)).sum(-1) / mass          
        a = torch.sigmoid(self.strength(torch.cat([sem, tex.unsqueeze(-1)], -1))).squeeze(-1)   
        p = torch.sigmoid(self.protect(sem)).squeeze(-1)                                          
        alpha = self.alpha_max * a * (1.0 - p)
        A = torch.einsum("bkn,bk->bn", M, alpha).view(B, 1, H, W)
        s_mod = self.style_proj(fsa) * A
        g = torch.sigmoid(self.gate(torch.cat([fcc, s_mod, A], 1)))
        return fcc + g * s_mod, l_sep


class SCWA(nn.Module):
    def __init__(self, c=512, d=128, scales=(1, 2, 4), topk=16, tau=0.1, sd=32):
        super().__init__()
        self.scales, self.topk, self.tau = scales, topk, tau
        self.wq = nn.ModuleList([nn.Conv2d(c, d, 1) for _ in scales])
        self.wk = nn.ModuleList([nn.Conv2d(c, d, 1) for _ in scales])
        self.wv = nn.Conv2d(c, c, 1)
        self.scale_logits = nn.Parameter(torch.zeros(len(scales)))           
        self.sc = nn.Sequential(nn.Conv2d(2 * c, sd, 1), nn.InstanceNorm2d(sd))
        self.ss = nn.Sequential(nn.Conv2d(2 * c, sd, 1), nn.InstanceNorm2d(sd))
        self.eta = nn.Parameter(torch.tensor(0.5))                                
        self.lam_a, self.lam_b = nn.Parameter(torch.tensor(1.0)), nn.Parameter(torch.tensor(0.0))  
        self.bconv = nn.Conv2d(2 * c, 1, 1)
        self.b_a, self.b_b = nn.Parameter(torch.tensor(1.0)), nn.Parameter(torch.tensor(0.0))
        self.gate = nn.Conv2d(2 * c, c, 1)
        self.out_proj = nn.Conv2d(c, c, 1)

    @staticmethod
    def _grad_cat(x):
        gx, gy = spatial_grad(x)
        return torch.cat([gx, gy], 1)

    def forward(self, ff, fs):
        B, C, H, W = ff.shape
        N = H * W
        w = torch.softmax(self.scale_logits, 0)
        app = 0
        for i, s in enumerate(self.scales):
            pf = F.avg_pool2d(ff, s) if s > 1 else ff
            ps = F.avg_pool2d(fs, s) if s > 1 else fs
            q = F.interpolate(self.wq[i](pf), size=(H, W), mode="bilinear", align_corners=False)
            k = F.interpolate(self.wk[i](ps), size=(H, W), mode="bilinear", align_corners=False)
            q, k = F.normalize(q.flatten(2), dim=1, eps=1e-6), F.normalize(k.flatten(2), dim=1, eps=1e-6)
            app = app + w[i] * torch.bmm(q.transpose(1, 2), k)                   
        v = self.wv(fs).flatten(2)                                              
        gc = self.sc(self._grad_cat(ff)).flatten(2).transpose(1, 2)             
        gs = self.ss(self._grad_cat(fs)).flatten(2).transpose(1, 2)
        disc = torch.cdist(gc, gs, p=1) / gc.shape[-1]                              
        struct = torch.exp(-F.softplus(self.eta) * disc)                          
        gx, gy = spatial_grad(ff)
        tex = (gx.abs() + gy.abs()).mean(1).flatten(1)
        tex = (tex / (tex.mean(1, keepdim=True) + 1e-6)).unsqueeze(-1)           
        lam = torch.sigmoid(self.lam_a * tex + self.lam_b)                     
        score = lam * app + (1.0 - lam) * struct                                
        K = min(self.topk, N)
        idx = score.topk(K, dim=-1).indices
        mask = torch.zeros_like(score, dtype=torch.bool).scatter_(-1, idx, True)
        logits = (score / self.tau).masked_fill(~mask, -1e4)    
        P = torch.softmax(logits, dim=-1)                                         
        Q = torch.softmax(logits, dim=1)                                        
        m = torch.sqrt(P * Q + 1e-12) * mask                                     
        wgt = m / (m.sum(-1, keepdim=True) + 1e-6)                                
        ent = -(wgt * torch.log(wgt + 1e-8)).sum(-1) / math.log(K)               
        conf = (1.0 - ent).clamp(0, 1).view(B, 1, H, W)                            
        aligned = torch.bmm(v, wgt.transpose(1, 2)).view(B, C, H, W)                
        bnd = torch.sigmoid(self.b_a * self.bconv(self._grad_cat(ff).abs()) + self.b_b)  
        coef = conf * (1.0 - bnd)                                                 
        g = torch.sigmoid(self.gate(torch.cat([ff, aligned], 1)))                  
        return ff + coef * g * self.out_proj(aligned)                          


class SPAA(nn.Module):

    def __init__(self, dim, heads, grid, t_min=0.5, t_max=2.0):
        super().__init__()
        self.h, self.dh, self.grid = heads, dim // heads, grid
        self.t_min, self.t_max = t_min, t_max
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.tex = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)                    
        self.div = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, dim))  
        self.t_lin = nn.Linear(dim, 1)                                                
        self.app = nn.Linear(dim, dim // 4, bias=False)                           
        self.kappa = nn.Parameter(torch.tensor(1.0))
        self.gate = nn.Linear(3 * dim, dim)                                       

    def forward(self, z):
        B, N, D = z.shape
        gh, gw = self.grid
        zi = z.transpose(1, 2).reshape(B, D, gh, gw)
        t = self.tex(zi)
        mu = F.avg_pool2d(t, 3, 1, 1, count_include_pad=False)
        var = F.avg_pool2d(t * t, 3, 1, 1, count_include_pad=False) - mu * mu
        stat = torch.cat([mu, torch.sqrt(var.clamp_min(0) + 1e-6)], 1).flatten(2).transpose(1, 2)
        div = self.div(stat)                                                           
        T = self.t_min + (self.t_max - self.t_min) * torch.sigmoid(self.t_lin(div))   
        pz = self.app(z)
        dist = torch.sqrt(((pz.unsqueeze(2) - pz.unsqueeze(1)) ** 2).sum(-1) + 1e-6)   
        cons = 1.0 / (1.0 + dist)                                                   
        q, k, v = self.qkv(z).view(B, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        logit = (q @ k.transpose(-1, -2)) / (math.sqrt(self.dh) * T.unsqueeze(1))      
        attn = torch.softmax(logit + self.kappa * cons.unsqueeze(1), dim=-1)        
        o = (attn @ v).transpose(1, 2).reshape(B, N, D)
        o = self.out(o)
        g = torch.sigmoid(self.gate(torch.cat([z, o, div], -1)))                 


class GASF(nn.Module):
    def __init__(self, c=512, dim=256, heads=8, depth=2, patch=2, grid=(32, 32)):
        super().__init__()
        gp = (grid[0] // patch, grid[1] // patch)
        self.embed = nn.Conv2d(c, dim, patch, stride=patch)                       
        self.pos = nn.Parameter(torch.zeros(1, gp[0] * gp[1], dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.norm1 = nn.ModuleList([nn.LayerNorm(dim) for _ in range(depth)])
        self.attn = nn.ModuleList([SPAA(dim, heads, gp) for _ in range(depth)])
        self.norm2 = nn.ModuleList([nn.LayerNorm(dim) for _ in range(depth)])
        self.mlp = nn.ModuleList([nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
                                  for _ in range(depth)])
        self.unpatch = nn.ConvTranspose2d(dim, c, patch, stride=patch)               
        self.gp = gp

    def forward(self, x):
        B = x.shape[0]
        z = self.embed(x).flatten(2).transpose(1, 2) + self.pos
        for n1, at, n2, ml in zip(self.norm1, self.attn, self.norm2, self.mlp):
            z = z + at(n1(z))
            z = z + ml(n2(z))
        z = z.transpose(1, 2).reshape(B, -1, *self.gp)
        return x + self.unpatch(z)                                             

class GSE(nn.Module):
    def __init__(self, c=512, cp=256, hid=64):
        super().__init__()
        self.reduce = nn.Conv2d(c, cp, 1)                                        
        self.sup = nn.Sequential(nn.Linear(cp, cp // 4), nn.ReLU(), nn.Linear(cp // 4, cp), nn.Sigmoid())   
        self.red_fuse = nn.Conv2d(2 * cp, cp, 1)                                    
        self.u = nn.Conv2d(cp, cp, 1)                                                 
        self.ra = nn.Conv2d(cp, hid, 1)
        self.rb = nn.Conv2d(cp, hid, 1, bias=False)
        self.rw = nn.Parameter(torch.randn(hid) * 0.1)                                 
        self.agg = nn.Conv2d(cp, cp, 1)                                                
        self.sgate = nn.Conv2d(2 * cp, cp, 1)                                          
        self.act = nn.Sequential(nn.Linear(2 * cp, cp // 4), nn.ReLU(), nn.Linear(cp // 4, cp), nn.Sigmoid())  
        self.joint = nn.Conv2d(cp + c, c, 1)                                          
        self.back = nn.Conv2d(cp, c, 1)
        self.cgate = nn.Conv2d(c, c, 3, padding=1)                                     

    def forward(self, x):
        B, _, H, W = x.shape
        N = H * W
        p = self.reduce(x)                                                             
        z = p.flatten(2)
        zn = (z - z.mean(-1, keepdim=True)) / torch.sqrt(z.var(-1, unbiased=False, keepdim=True) + 1e-5)
        R = torch.bmm(zn, zn.transpose(1, 2)) / N                                    
        Ra = R.abs()
        cp = Ra.shape[-1]
        r = (Ra.sum(-1) - torch.diagonal(Ra, dim1=1, dim2=2)) / (cp - 1)             
        s = self.sup(r)                                                                
        p_sup = p * s[:, :, None, None]                                                 
        f_red = p + self.red_fuse(torch.cat([p, p_sup], 1))                            
        u = self.u(f_red)
        a = self.ra(u).flatten(2).unsqueeze(2)                                      
        b = F.unfold(self.rb(u), 3, padding=1).view(B, -1, 9, N)
        e = torch.einsum("bhkn,h->bkn", torch.tanh(a + b), self.rw)                    
        valid = F.unfold(torch.ones(1, 1, H, W, device=x.device), 3, padding=1).view(1, 9, N) > 0.5
        wgt = torch.softmax(e.masked_fill(~valid, -1e4), dim=1)                        
        un = F.unfold(u, 3, padding=1).view(B, u.shape[1], 9, N)
        m = self.agg((un * wgt.unsqueeze(1)).sum(2).view(B, -1, H, W))                 
        gs = torch.sigmoid(self.sgate(torch.cat([u, m], 1)))                          
        f_sp = f_red + gs * m                                                        
        act = f_sp.abs().mean((2, 3))                                                
        dev = (act - act.mean(1, keepdim=True)) / (act.mean(1, keepdim=True) + 1e-6)    
        rho = self.act(torch.cat([act, dev], 1))                                        
        f_eq = f_sp * rho[:, :, None, None]                                       
        j = self.joint(torch.cat([f_eq, x], 1))                                       
        G = torch.sigmoid(self.cgate(j))                                               
        return (1.0 - G) * x + G * self.back(f_eq)                                   


class Decoder(nn.Module):
    def __init__(self, c=512):
        super().__init__()

        def blk(i, o):
            return nn.Sequential(conv3(i, o), nn.ReLU(inplace=True))

        def up():
            return nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

        self.net = nn.Sequential(
            blk(c, 256),                        
            up(), blk(256, 128),                 
            up(), blk(128, 64),
            up(), blk(64, 64),
            conv3(64, 3), nn.Tanh())           

    def forward(self, x):
        return (self.net(x) + 1.0) / 2.0         


class StyleTransferNet(nn.Module):
    def __init__(self, cfg: Config, pretrained_vgg=True):
        super().__init__()
        g = cfg.img_size // 8
        self.vgg = VGGEncoder(pretrained_vgg)
        self.scfe = SCFE(512, cfg.region, cfg.num_scales)
        self.csape = CSAPE(512, cfg.num_sem_regions, cfg.alpha_max, cfg.lam_dec, cfg.lam_sem)
        self.scwa = SCWA(512, topk=cfg.topk)
        self.gasf = GASF(512, cfg.vit_dim, cfg.vit_heads, cfg.vit_depth, cfg.patch, (g, g))
        self.gse = GSE(512)
        self.decoder = Decoder(512)

    def forward(self, content, style):
        with torch.no_grad():
            feats_c, feats_s = self.vgg(content), self.vgg(style)
        fc, fs = self.scfe(feats_c[-1], feats_s[-1])
        fm, l_sep = self.csape(fc, fs)
        fa = self.scwa(fm, fs)
        fg = self.gasf(fa)
        fo = self.gse(fg)
        return self.decoder(fo), l_sep, feats_c, feats_s


def gram(f):
    B, C, H, W = f.shape
    x = f.flatten(2)
    return torch.bmm(x, x.transpose(1, 2)) / (C * H * W)


class StyleLoss(nn.Module):
    CONTENT_LAYERS = (2, 3)          
    STYLE_LAYERS = (0, 1, 2, 3)

    def __init__(self, vgg, cfg: Config):
        super().__init__()
        self.vgg, self.cfg = vgg, cfg

    def forward(self, out, content, style_img, feats_c, feats_s, l_sep):
        cfg = self.cfg
        fo = self.vgg(out)
        l_c = sum(F.mse_loss(fo[i], feats_c[i]) for i in self.CONTENT_LAYERS) / len(self.CONTENT_LAYERS)
        l_s = 0
        for i in self.STYLE_LAYERS:
            C = fo[i].shape[1]
            l_s = l_s + ((gram(fo[i]) - gram(feats_s[i])) ** 2).sum((1, 2)).mean() / (C * C)
        l_s = l_s / len(self.STYLE_LAYERS)
        gxo, gyo = spatial_grad(out)
        gxc, gyc = spatial_grad(content)
        l_st = (gxo - gxc).abs().mean() + (gyo - gyc).abs().mean()
        mo, so = out.mean((2, 3)), out.std((2, 3)) + 1e-6
        ms, ss = style_img.mean((2, 3)), style_img.std((2, 3)) + 1e-6
        l_col = ((mo - ms) ** 2 + (so - ss) ** 2).mean()
        l_tv = (out[..., :, 1:] - out[..., :, :-1]).abs().mean() + (out[..., 1:, :] - out[..., :-1, :]).abs().mean()
        total = (cfg.w_content * l_c + cfg.w_style * l_s + cfg.w_struct * l_st
                 + cfg.w_color * l_col + cfg.w_tv * l_tv + cfg.w_sep * l_sep)
        d = lambda t: float(t.detach())
        return total, {"content": d(l_c), "style": d(l_s), "struct": d(l_st),
                       "color": d(l_col), "tv": d(l_tv), "sep": d(l_sep), "total": d(total)}


def uqi(x, y, win=8):

    mx, my = F.avg_pool2d(x, win, 1), F.avg_pool2d(y, win, 1)
    sxx = F.avg_pool2d(x * x, win, 1) - mx ** 2
    syy = F.avg_pool2d(y * y, win, 1) - my ** 2
    sxy = F.avg_pool2d(x * y, win, 1) - mx * my
    num, den = 4 * sxy * mx * my, (sxx + syy) * (mx ** 2 + my ** 2)
    q = torch.where(den > 1e-12, num / den.clamp_min(1e-12), torch.ones_like(den))
    return q.mean((1, 2, 3))


METRIC_KEYS = ["PIQE", "NIQE", "UQI", "FSIM", "PSNR", "SSIM", "MSE", "RMSE"]


class Metrics:

    def __init__(self, device):
        import piq
        import pyiqa
        self.piq, self.dev = piq, device
        self.niqe = pyiqa.create_metric("niqe", device=device)
        self.piqe = pyiqa.create_metric("piqe", device=device)
        self.reset()

    def reset(self):
        self.acc = {k: [] for k in METRIC_KEYS}

    @torch.no_grad()
    def update(self, out, content):
        out, content = out.clamp(0, 1), content.clamp(0, 1)
        mse = ((out - content) ** 2).mean((1, 2, 3))
        self.acc["MSE"] += mse.tolist()
        self.acc["RMSE"] += mse.sqrt().tolist()
        self.acc["PSNR"] += (10 * torch.log10(1.0 / mse.clamp_min(1e-10))).tolist()
        self.acc["SSIM"] += self.piq.ssim(out, content, data_range=1.0, reduction="none").tolist()
        self.acc["FSIM"] += self.piq.fsim(out, content, data_range=1.0, reduction="none").tolist()
        self.acc["UQI"] += uqi(out, content).tolist()
        self.acc["NIQE"] += self.niqe(out).flatten().tolist()
        self.acc["PIQE"] += self.piqe(out).flatten().tolist()

    def result(self):
        return {k: sum(v) / max(1, len(v)) for k, v in self.acc.items()}


def compute_fid(gen_dir, ref_dir, device):
    from pytorch_fid.fid_score import calculate_fid_given_paths
    try:
        return calculate_fid_given_paths([gen_dir, ref_dir], batch_size=50, device=device, dims=2048)
    except Exception as e:     
        print(f"[warning] FID(2048) failed ({type(e).__name__}); retrying with 192-d features "
              f"- value is NOT comparable with 2048-d FID.")
        return calculate_fid_given_paths([gen_dir, ref_dir], batch_size=50, device=device, dims=192)


def compute_mos(csv_path):
    import csv
    vals = []
    with open(csv_path) as f:
        rd = csv.reader(f)
        next(rd)
        for row in rd:
            vals += [float(x) for x in row[1:] if x.strip()]
    return sum(vals) / len(vals)


PAPER = dict(PIQE=27.50, NIQE=3.65, UQI=0.850, FSIM=0.875, PSNR=19.85, SSIM=0.680,
             FID=18.60, MSE=0.0103, RMSE=0.1017, MOS=4.25)      # MS-COCO + WikiArt column


METRIC_ORDER = ["PIQE", "NIQE", "UQI", "FSIM", "PSNR", "SSIM", "FID", "MSE", "RMSE", "MOS"]
METRIC_INFO = {                     
    "PIQE": ("none (stylized image only)", "lower"),
    "NIQE": ("none (stylized image only)", "lower"),
    "UQI":  ("content image", "higher"),
    "FSIM": ("content image", "higher"),
    "PSNR": ("content image", "higher"),
    "SSIM": ("content image", "higher"),
    "FID":  ("style images", "lower"),
    "MSE":  ("content image", "lower"),
    "RMSE": ("content image", "lower"),
    "MOS":  ("human ratings", "higher"),
}


def print_metrics_table(res, title):
    line = "-" * 78
    print(f"\n{title}")
    print(line)
    print(f"{'Metric':<8s}{'Compared against':<30s}{'Better':<9s}{'ours':>14s}{'paper':>14s}")
    print(line)
    for k in METRIC_ORDER:
        v = res.get(k)
        ours = f"{v:.4f}" if v is not None else "N/A"
        print(f"{k:<8s}{METRIC_INFO[k][0]:<30s}{METRIC_INFO[k][1]:<9s}{ours:>14s}{PAPER[k]:>14.4f}")
    print(line)
    if res.get("MOS") is None:
        print("(MOS = human ratings: set MOS_CSV at the top of the file to print it)")
    print()


def structured_metrics(res):
    return {k: {"value": res.get(k),
                "paper": PAPER[k],
                "compared_against": METRIC_INFO[k][0],
                "better": METRIC_INFO[k][1]} for k in METRIC_ORDER}


def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


@torch.no_grad()
def run_metrics(net, c_files, s_files, cfg, dev, met, max_images=0, gen_dir=None, ref_dir=None,
                desc="Evaluating"):
    was_training = net.training
    net.eval()
    files = c_files[:max_images] if max_images else c_files
    dl = DataLoader(PairDataset(files, s_files, cfg.img_size, False), batch_size=cfg.batch_size,
                    shuffle=False, num_workers=cfg.num_workers)
    if gen_dir:
        os.makedirs(gen_dir, exist_ok=True)
        os.makedirs(ref_dir, exist_ok=True)
    met.reset()
    n = 0
    for content, style in tqdm(dl, desc=desc, unit="batch", dynamic_ncols=True, leave=False):
        content, style = content.to(dev), style.to(dev)
        out = net(content, style)[0].clamp(0, 1)
        met.update(out, content)
        if gen_dir:
            for o, s in zip(out, style):
                save_image(o, os.path.join(gen_dir, f"{n:06d}.png"))
                save_image(s, os.path.join(ref_dir, f"{n:06d}.png"))
                n += 1
    net.train(was_training)
    return met.result()


def set_seed(s):
    random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def build_data(cfg, content_dir=None, style_dir=None):
    cdir = content_dir or CONTENT_DIR
    sdir = style_dir or STYLE_DIR
    cf, sf = list_images(cdir), list_images(sdir)
    c_tr, c_te = split_files(cf, cfg.num_test, cfg.seed)
    s_tr, s_te = split_files(sf, cfg.num_test, cfg.seed)
    if cfg.max_content:
        c_tr = c_tr[:cfg.max_content]
    if cfg.max_style:
        s_tr = s_tr[:cfg.max_style]
    print(f"[data] content train/test = {len(c_tr)}/{len(c_te)} | style train/test = {len(s_tr)}/{len(s_te)}")
    return c_tr, c_te, s_tr, s_te


def train(args):
    cfg = Config(**{k: v for k, v in vars(args).items() if k in Config.__dataclass_fields__ and v is not None})
    set_seed(cfg.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        print("[warning] CUDA not available - training on CPU will be extremely slow.")
    os.makedirs(os.path.join(OUTPUT_DIR, "samples"), exist_ok=True)
    c_tr, c_te, s_tr, s_te = build_data(cfg, args.content_dir, args.style_dir)
    dl = DataLoader(PairDataset(c_tr, s_tr, cfg.img_size, True), batch_size=cfg.batch_size, shuffle=True,
                    num_workers=cfg.num_workers, drop_last=True, pin_memory=(dev == "cuda"))
    net = StyleTransferNet(cfg).to(dev)
    crit = StyleLoss(net.vgg, cfg)
    params = [p for p in net.parameters() if p.requires_grad]
    print(f"[model] trainable parameters: {sum(p.numel() for p in params) / 1e6:.2f} M")
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs * len(dl))

    met, met_error = None, None
    try:
        met = Metrics(dev)
    except Exception as e:                              
        met_error = f"{type(e).__name__}: {e}"
        print("\n" + "!" * 78)
        print("[!] METRICS DISABLED - the 10-metric table will NOT be printed.")
        print(f"    reason : {met_error}")
        print("    fix    : pip install piq pyiqa pytorch-fid   (then re-run, or run the `eval` command)")
        print("!" * 78 + "\n")

    history_path = os.path.join(OUTPUT_DIR, "metrics_history.json")
    history = []
    step = 0
    for ep in range(cfg.epochs):
        net.train()
        sums, count = {}, 0
        bar = tqdm(dl, desc=f"Epoch {ep + 1}/{cfg.epochs}", unit="batch", dynamic_ncols=True)
        for content, style in bar:
            content, style = content.to(dev), style.to(dev)
            out, l_sep, fc, fs = net(content, style)
            loss, logs = crit(out, content, style, fc, fs, l_sep)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            sched.step()
            step += 1
            count += 1
            for k, v in logs.items():
                sums[k] = sums.get(k, 0.0) + v
            bar.set_postfix(loss=f"{logs['total']:.3f}", content=f"{logs['content']:.3f}",
                            style=f"{logs['style']:.2e}", lr=f"{sched.get_last_lr()[0]:.1e}")
            if step % cfg.log_every == 0:
                tqdm.write(f"ep {ep + 1}/{cfg.epochs} it {step} " +
                           " ".join(f"{k}={v:.4g}" for k, v in logs.items()))
            if step % cfg.sample_every == 0:
                save_image(torch.cat([content[:4], style[:4], out[:4].clamp(0, 1)]),
                           os.path.join(OUTPUT_DIR, "samples", f"it{step:07d}.png"), nrow=4)

        ckpt_path = os.path.join(OUTPUT_DIR, f"ckpt_ep{ep + 1}.pt")
        torch.save({"model": net.state_dict(), "cfg": cfg.__dict__, "epoch": ep + 1}, ckpt_path)

        mean_losses = {k: v / max(1, count) for k, v in sums.items()}
        print(f"\n[epoch {ep + 1}/{cfg.epochs}] finished {count} batches | mean train losses: " +
              " ".join(f"{k}={v:.4g}" for k, v in mean_losses.items()))
        record = {"epoch": ep + 1, "train_loss": mean_losses}
        if met is not None:
            gen_dir = ref_dir = None
            if cfg.epoch_fid:
                base = os.path.join(OUTPUT_DIR, "epoch_eval", f"ep{ep + 1}")
                gen_dir, ref_dir = os.path.join(base, "stylized"), os.path.join(base, "style_ref")
            res = run_metrics(net, c_te, s_te, cfg, dev, met, cfg.epoch_eval_images, gen_dir, ref_dir,
                              desc=f"Metrics ep {ep + 1}")
            if cfg.epoch_fid:
                try:
                    res["FID"] = compute_fid(gen_dir, ref_dir, dev)
                except Exception as e:
                    print(f"[warning] FID failed: {type(e).__name__}: {e}")
            if MOS_CSV and os.path.isfile(MOS_CSV):
                res["MOS"] = compute_mos(MOS_CSV)
            res.setdefault("FID", None)
            res.setdefault("MOS", None)
            n_img = min(cfg.epoch_eval_images or len(c_te), len(c_te))
            print_metrics_table(res, f"Epoch {ep + 1}/{cfg.epochs} - test metrics ({n_img} images)")
            record["num_eval_images"] = n_img
            record["metrics"] = structured_metrics(res)
        else:
            record["metrics_error"] = met_error
            print("[!] No metrics this epoch (" + str(met_error) + ").\n"
                  "    After  pip install piq pyiqa pytorch-fid  run:\n"
                  f"    python <this_file>.py eval --ckpt {ckpt_path}\n")
        history.append(record)
        save_json(history_path, history)                                            
        save_json(os.path.join(OUTPUT_DIR, f"metrics_epoch{ep + 1:03d}.json"), record)  
        print(f"[saved] epoch {ep + 1} metrics -> {history_path}")

    torch.save({"model": net.state_dict(), "cfg": cfg.__dict__, "epoch": cfg.epochs},
               os.path.join(OUTPUT_DIR, "ckpt_final.pt"))
    print("[done] saved", os.path.join(OUTPUT_DIR, "ckpt_final.pt"))
    print("[done] metrics of every epoch:", history_path)


def load_net(ckpt, dev):
    ck = torch.load(ckpt, map_location=dev)
    cfg = Config(**ck["cfg"])
    net = StyleTransferNet(cfg).to(dev)
    net.load_state_dict(ck["model"])
    return net.eval(), cfg


@torch.no_grad()
def evaluate(args):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net, cfg = load_net(args.ckpt, dev)
    set_seed(cfg.seed)
    _, c_te, _, s_te = build_data(cfg, args.content_dir, args.style_dir)
    gen_dir, ref_dir = os.path.join(OUTPUT_DIR, "stylized"), os.path.join(OUTPUT_DIR, "style_ref")
    res = run_metrics(net, c_te, s_te, cfg, dev, Metrics(dev), 0, gen_dir, ref_dir, desc="Evaluating")
    print("Computing FID ...")
    res["FID"] = compute_fid(gen_dir, ref_dir, dev)
    mos_path = args.mos_csv or MOS_CSV
    res["MOS"] = compute_mos(mos_path) if mos_path and os.path.isfile(mos_path) else None
    print_metrics_table(res, f"Final test metrics ({len(c_te)} images)")
    out_json = os.path.join(OUTPUT_DIR, "metrics.json")
    save_json(out_json, {"num_eval_images": len(c_te), "metrics": structured_metrics(res)})
    print(f"[saved] {out_json}")


@torch.no_grad()
def stylize(args):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net, cfg = load_net(args.ckpt, dev)
    tf = transforms.Compose([transforms.Resize(cfg.img_size), transforms.CenterCrop(cfg.img_size),
                             transforms.ToTensor()])
    c = tf(Image.open(args.content).convert("RGB")).unsqueeze(0).to(dev)
    s = tf(Image.open(args.style).convert("RGB")).unsqueeze(0).to(dev)
    out = net(c, s)[0].clamp(0, 1)
    save_image(out, args.output)
    print("saved", args.output)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("train")
    p.add_argument("--content_dir", default=None, help="override CONTENT_DIR")
    p.add_argument("--style_dir", default=None, help="override STYLE_DIR")
    for k, f in Config.__dataclass_fields__.items():
        p.add_argument(f"--{k}", type=f.type if f.type in (int, float) else float, default=None)

    p = sub.add_parser("eval")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--content_dir", default=None)
    p.add_argument("--style_dir", default=None)
    p.add_argument("--mos_csv", default=None, help="optional CSV of human ratings for MOS")

    p = sub.add_parser("stylize")
    p.add_argument("--content", required=True)
    p.add_argument("--style", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--output", default="stylized.png")

    p = sub.add_parser("mos")
    p.add_argument("--csv", required=True)

    args = ap.parse_args()
    {"train": train, "eval": evaluate, "stylize": stylize,
     "mos": lambda a: print("MOS =", compute_mos(a.csv))}[args.cmd](args)


if __name__ == "__main__":
    if len(sys.argv) == 1:           
        sys.argv.append("train")
    main()