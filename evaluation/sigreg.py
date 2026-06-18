"""
Single-GPU Sketched Isotropic Gaussian Regularization (SIGReg).
Adapted from plans/SIGReg.py — removed all distributed (DDP/FSDP) synchronization.
"""

import torch
import torch.nn as nn


class SIGReg(nn.Module):
    """
    Sketched Isotropic Gaussian Regularization (SIGReg).
    Single-GPU version — no distributed synchronization.
    
    Args:
        knots: Number of integration points on [-3, 3].
        num_slices: Number of random projection slices for sketching.
    """
    def __init__(self, knots=17, num_slices=256):
        super().__init__()
        self.num_slices = num_slices
        
        # Integration points on [-3, 3] as per Algorithm 1
        t = torch.linspace(-3, 3, knots, dtype=torch.float32)
        
        # Theoretical characteristic function for N(0, 1)
        exp_f = torch.exp(-0.5 * t ** 2)
        
        self.register_buffer("t", t)
        self.register_buffer("exp_f", exp_f)

    def forward(self, x, global_step=0):
        """
        Args:
            x: Input tensor of shape (B, d) where d is the latent dimension.
            global_step: Current iteration for seed synchronization (deterministic slice sampling).
        
        Returns:
            Scalar regularization loss.
        """
        device = x.device
        
        # Dynamic dimension handling — takes actual size from input
        current_feature_dim = x.size(-1)
        
        # Slice sampling — deterministic via global_step seed
        generator = torch.Generator(device=device)
        generator.manual_seed(global_step)
        
        proj_shape = (current_feature_dim, self.num_slices)
        A = torch.randn(proj_shape, generator=generator, device=device)
        A /= A.norm(p=2, dim=0)
        
        x_t = (x @ A).unsqueeze(-1) * self.t
        
        # Empirical characteristic function — average across batch dimension
        ecf = (1j * x_t).exp().mean(-3)
        
        # Single-GPU: no distributed synchronization
        global_batch_size = x.size(-2)
        
        # Weighted L2 distance between empirical and theoretical CF
        err = (ecf - self.exp_f).abs().square().mul(self.exp_f)
        
        # Integration using trapezoidal rule, scaled by batch size
        T = torch.trapz(err, self.t, dim=-1) * global_batch_size
        
        return T.mean()
