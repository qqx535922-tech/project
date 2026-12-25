"""Trajectory-add/remove DP-SGD, fixed public Poisson schedule and RDP accounting."""
import math
import numpy as np
import torch
from torch.nn import functional as F
from opacus.accountants.analysis import rdp
from config import CLIP

ORDERS=np.concatenate([np.arange(1.1,11,0.1),np.arange(11,64),[64,96,128,256,512]])
def epsilon(q,sigma,steps,delta):
    if steps==0:return 0.
    costs=np.asarray(rdp.compute_rdp(q=q,noise_multiplier=sigma,steps=steps,orders=ORDERS))
    return float(np.min(costs+math.log(1/delta)/(ORDERS-1)))
def calibrate(q,steps,delta,target):
    lo,hi=.01,1.
    while epsilon(q,hi,steps,delta)>target: hi*=2
    for _ in range(50):
        mid=(lo+hi)/2
        if epsilon(q,mid,steps,delta)>target:lo=mid
        else:hi=mid
    return hi

def private_real_gradient(discriminator, real, expected_batch, sigma, clip=CLIP, noise_generator=None):
    """One gradient per full trajectory, joint clipping across all parameter tensors.
    Add Gaussian noise even for an empty Poisson batch; divide by FIXED B.
    """
    params=list(discriminator.parameters())
    sums=[torch.zeros_like(p) for p in params]
    for seq in real:
        loss=F.softplus(-discriminator([seq])).sum()
        gs=torch.autograd.grad(loss,params)
        norm=torch.stack([g.detach().square().sum() for g in gs]).sum().sqrt()
        scale=(clip/norm.clamp_min(1e-12)).clamp(max=1.)
        for s,g in zip(sums,gs): s.add_(g.detach()*scale)
    for p,s in zip(params,sums):
        noise=torch.randn(s.shape,device=s.device,dtype=s.dtype,generator=noise_generator)
        p.grad=(s+noise*(sigma*clip))/expected_batch
