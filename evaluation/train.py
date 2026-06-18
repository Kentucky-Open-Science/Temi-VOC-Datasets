import argparse
import json
import math
import os
import sys
import time
import yaml

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from torch.utils.data import DataLoader

import wandb

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sigreg import SIGReg
from encoder import SmellEncoder
from dataset import SmellCropDataset, collate_crops
from evaluate import evaluate_downstream


def load_config(config_path):
    """Load YAML configuration file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def set_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    import numpy as np
    np.random.seed(seed)


def encode_views(encoder, views_list, device):
    encoded = []
    for values_list, indices_list in views_list:
        batch_embeddings = []
        for vals, idxs in zip(values_list, indices_list):
            vals = vals.unsqueeze(0).to(device)
            idxs = idxs.unsqueeze(0).to(device)
            emb = encoder(vals, idxs)
            batch_embeddings.append(emb)
        encoded.append(torch.cat(batch_embeddings, dim=0))
    return encoded


def compute_loss(global_embeddings, local_embeddings, sigreg, lambda_sig, global_step):
    L_inv = 0.0
    for g_emb in global_embeddings:
        for l_emb in local_embeddings:
            L_inv += F.mse_loss(g_emb, l_emb)
    
    Z_global_stacked = torch.cat(global_embeddings, dim=0)
    L_reg = sigreg(Z_global_stacked, global_step=global_step)
    L_total = L_inv + lambda_sig * L_reg
    return L_total, L_inv, L_reg


def train_one_epoch(encoder, sigreg, dataloader, optimizer, scheduler, lambda_sig, device, epoch_idx):
    encoder.train()
    
    total_L_total = 0.0
    total_L_inv = 0.0
    total_L_reg = 0.0
    num_batches = 0
    
    for batch_idx, batch in enumerate(dataloader):
        global_views = batch['global_views']
        local_views = batch['local_views']
        
        global_embeddings = encode_views(encoder, global_views, device)
        local_embeddings = encode_views(encoder, local_views, device)
        
        L_total, L_inv, L_reg = compute_loss(
            global_embeddings, local_embeddings,
            sigreg, lambda_sig, global_step=batch_idx
        )
        
        optimizer.zero_grad()
        L_total.backward()
        optimizer.step()
        scheduler.step()
        
        total_L_total += L_total.item()
        total_L_inv += L_inv.item()
        total_L_reg += L_reg.item()
        num_batches += 1
        
        current_lr = scheduler.get_last_lr()[0]
        
        # Log batch-level metrics to wandb
        wandb.log({
            "batch/L_total": L_total.item(),
            "batch/L_inv": L_inv.item(),
            "batch/L_reg": L_reg.item(),
            "batch/learning_rate": current_lr
        })
    
    return {
        'L_total': total_L_total / num_batches,
        'L_inv': total_L_inv / num_batches,
        'L_reg': total_L_reg / num_batches,
    }


def run_training(config):
    """Run a single training run with the given configuration."""
    cfg_data = config['data']
    cfg_model = config['model']
    cfg_training = config['training']
    cfg_sigreg = config['sigreg']
    
    seed = config.get('seed', 42)
    device_str = config.get('device', 'cuda')
    device = torch.device(device_str if torch.cuda.is_available() and device_str == 'cuda' else 'cpu')
    
    set_seed(seed)
    os.makedirs(cfg_data['output_dir'], exist_ok=True)
    
    # Initialize WandB
    wandb.init(
        project=config.get('wandb_project', 'Smell-JEPA'),
        name=config.get('wandb_run_name', 'jepa_run'),
        config={
            "learning_rate": cfg_training['learning_rate'],
            "lambda_sig": cfg_sigreg['lambda_sig'],
            "latent_dim": cfg_model['d'],
            "n_heads": cfg_model['n_heads'],
            "batch_size": cfg_training['batch_size'],
            "noise_std": cfg_training['noise_std'],
            "epochs": cfg_training.get('epochs', 1),
        },
        reinit=True
    )
    
    # Dataset
    dataset = SmellCropDataset(
        cfg_data['csv_path'],
        noise_std=cfg_training['noise_std'],
        norm_stats_path=cfg_data['norm_stats_path'],
        is_train=True
    )
    
    total_steps = math.ceil(len(dataset) / cfg_training['batch_size']) * cfg_training.get('epochs', 1)
    warmup_steps = int(cfg_training['warmup_ratio'] * total_steps)
    
    # Model
    encoder = SmellEncoder(
        d=cfg_model['d'],
        n_layers=cfg_model['n_layers'],
        n_heads=cfg_model['n_heads'],
        dropout=cfg_model['dropout']
    ).to(device)
    
    sigreg = SIGReg(
        knots=cfg_sigreg['knots'],
        num_slices=cfg_sigreg['num_slices']
    ).to(device)
    
    # Optimizer & Scheduler
    lr = cfg_training['learning_rate']
    optimizer = torch.optim.AdamW(
        encoder.parameters(),
        lr=lr,
        weight_decay=cfg_training['weight_decay'],
        eps=cfg_training['adamw_eps']
    )
    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=cfg_training['min_lr'] / lr,
        total_iters=warmup_steps
    )
    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=total_steps - warmup_steps,
        eta_min=cfg_training['min_lr']
    )
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_steps]
    )
    
    # DataLoader
    dataloader = DataLoader(
        dataset,
        batch_size=cfg_training['batch_size'],
        shuffle=True,
        collate_fn=collate_crops,
        num_workers=0,
        pin_memory=True if device.type == 'cuda' else False
    )
    
    # Training loop (supports multiple epochs)
    num_epochs = cfg_training.get('epochs', 1)
    all_losses = []
    
    for epoch_idx in range(num_epochs):
        start_time = time.time()
        losses = train_one_epoch(
            encoder, sigreg, dataloader, optimizer, scheduler,
            cfg_sigreg['lambda_sig'], device, epoch_idx
        )
        elapsed = time.time() - start_time
        
        print(f"Epoch {epoch_idx+1}/{num_epochs} | "
              f"L_total: {losses['L_total']:.6f} | "
              f"L_inv: {losses['L_inv']:.6f} | "
              f"L_reg: {losses['L_reg']:.6f} | "
              f"Time: {elapsed:.1f}s")
        
        all_losses.append(losses)
    
    # Use the last epoch's losses for reporting
    final_losses = all_losses[-1]
    
    # Downstream Evaluation
    print("Running downstream evaluation...")
    try:
        eval_metrics = evaluate_downstream(
            encoder,
            cfg_data['eval_train_csv'],
            cfg_data['eval_test_csv'],
            cfg_data['norm_stats_path'],
            device
        )
    except Exception as e:
        print(f"ERROR: Evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        eval_metrics = {
            'linear_probe_accuracy': -1.0,
            'knn_accuracy': -1.0,
            'silhouette_score': -1.0,
        }
    
    # Log epoch/eval metrics to wandb
    wandb_log_dict = {
        "epoch/L_total": final_losses['L_total'],
        "epoch/L_inv": final_losses['L_inv'],
        "epoch/L_reg": final_losses['L_reg'],
    }
    # Flatten eval metrics for wandb (wandb doesn't handle nested dicts well)
    for k, v in eval_metrics.items():
        if isinstance(v, (int, float)):
            wandb_log_dict[f"eval/{k}"] = v
    wandb.log(wandb_log_dict)
    
    # Build result
    result = {
        'config': {
            'd': cfg_model['d'],
            'lr': cfg_training['learning_rate'],
            'lambda_sig': cfg_sigreg['lambda_sig'],
            'n_heads': cfg_model['n_heads'],
            'batch_size': cfg_training['batch_size'],
            'noise_std': cfg_training['noise_std'],
            'epochs': num_epochs,
        },
        'training': {
            'L_total': final_losses['L_total'],
            'L_inv': final_losses['L_inv'],
            'L_reg': final_losses['L_reg'],
            'all_epoch_losses': all_losses,
        },
        'evaluation': eval_metrics,
    }
    
    # Save results incrementally
    results_file = cfg_data['results_file']
    with open(results_file, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"Results saved to {results_file}")
    
    # Save model
    best_model_file = cfg_data['best_model_file']
    model_state = {
        'encoder': encoder.state_dict(),
        'config': result['config'],
        'eval_metrics': {k: v for k, v in eval_metrics.items() if isinstance(v, (int, float))},
    }
    torch.save(model_state, best_model_file)
    print(f"Model saved to {best_model_file}")
    
    # Print key evaluation metrics
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    for k, v in eval_metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        elif isinstance(v, list) and len(v) == 2 and all(isinstance(row, list) for row in v):
            # Confusion matrix
            print(f"  {k}: {v}")
    print("="*60)
    
    wandb.finish()
    
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Smell-JEPA Training")
    parser.add_argument(
        "--config", type=str, default="evaluation/configs/jepa_single.yaml",
        help="Path to YAML configuration file"
    )
    args = parser.parse_args()
    
    config = load_config(args.config)
    print(f"Loaded config from {args.config}")
    print(f"  Model: d={config['model']['d']}, heads={config['model']['n_heads']}")
    print(f"  Training: lr={config['training']['learning_rate']}, "
          f"batch_size={config['training']['batch_size']}, "
          f"epochs={config['training'].get('epochs', 1)}")
    print(f"  SIGReg: lambda={config['sigreg']['lambda_sig']}")
    print(f"  Device: {config.get('device', 'cuda')}")
    
    result = run_training(config)
    
    print("\nTraining complete!")
