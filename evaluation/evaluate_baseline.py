import argparse
import json
import os
import sys
import yaml

import wandb

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from evaluate import evaluate_raw_features


def load_config(config_path):
    """Load YAML configuration file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def run_baseline(config):
    """Run baseline evaluation on raw normalized features (no JEPA encoder)."""
    cfg_data = config['data']
    
    seed = config.get('seed', 42)
    
    # Set seeds
    import numpy as np
    np.random.seed(seed)
    
    os.makedirs(cfg_data['output_dir'], exist_ok=True)
    
    # Initialize WandB
    wandb.init(
        project=config.get('wandb_project', 'Smell-JEPA'),
        name=config.get('wandb_run_name', 'baseline_raw_features'),
        config={
            "type": "baseline_raw_features",
            "seed": seed,
        },
        reinit=True
    )
    
    print("Running baseline evaluation on raw normalized features...")
    print(f"  Train CSV: {cfg_data['eval_train_csv']}")
    print(f"  Test CSV:  {cfg_data['eval_test_csv']}")
    print(f"  Norm stats: {cfg_data['norm_stats_path']}")
    
    # Evaluate raw features
    eval_metrics = evaluate_raw_features(
        cfg_data['eval_train_csv'],
        cfg_data['eval_test_csv'],
        cfg_data['norm_stats_path']
    )
    
    # Log to wandb
    wandb_log_dict = {}
    for k, v in eval_metrics.items():
        if isinstance(v, (int, float)):
            wandb_log_dict[f"eval/{k}"] = v
    wandb.log(wandb_log_dict)
    
    # Build result
    result = {
        'type': 'baseline_raw_features',
        'config': {
            'seed': seed,
        },
        'evaluation': eval_metrics,
    }
    
    # Save results
    results_file = cfg_data['results_file']
    with open(results_file, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"Results saved to {results_file}")
    
    # Print key evaluation metrics
    print("\n" + "="*60)
    print("BASELINE EVALUATION RESULTS (Raw Normalized Features)")
    print("="*60)
    for k, v in eval_metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        elif isinstance(v, list) and len(v) == 2 and all(isinstance(row, list) for row in v):
            print(f"  {k}: {v}")
    print("="*60)
    
    wandb.finish()
    
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Baseline Evaluation (Raw Features)")
    parser.add_argument(
        "--config", type=str, default="evaluation/configs/baseline.yaml",
        help="Path to YAML configuration file"
    )
    args = parser.parse_args()
    
    config = load_config(args.config)
    print(f"Loaded config from {args.config}")
    
    result = run_baseline(config)
    
    print("\nBaseline evaluation complete!")
