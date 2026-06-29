"""
Main experiment runner for MixiT paper reproduction.

This script runs all 4 model variants on multiple tasks and reports results
in a table comparable to Tables 1, 2, and 3 in the paper.
"""

import time
import json
import argparse
import mlx.core as mx

from models import create_model
from tasks import TaskData, accuracy_from_logits, collate_batch
from train import train_model, compute_accuracy, loss_fn


TASKS = [
    'retrieval',
    'addition', 
    'modular_add',
    'dyck',
]

VARIANTS = [
    'standard',
    'frozen_qk',
    'frozen_mlp',
    'mixit',
]

# Hyperparameters (from paper appendix)
TASK_CONFIGS = {
    'retrieval': {'num_steps': 3000, 'batch_size': 64, 'lr': 3e-4, 'hidden_dim': 256, 'n_layers': 6, 'n_heads': 4},
    'addition': {'num_steps': 3000, 'batch_size': 64, 'lr': 3e-4, 'hidden_dim': 256, 'n_layers': 6, 'n_heads': 4},
    'modular_add': {'num_steps': 2000, 'batch_size': 64, 'lr': 3e-4, 'hidden_dim': 256, 'n_layers': 6, 'n_heads': 4},
    'dyck': {'num_steps': 2000, 'batch_size': 64, 'lr': 3e-4, 'hidden_dim': 256, 'n_layers': 6, 'n_heads': 4},
}


def eval_model(model, task_name, num_batches=20, batch_size=64):
    """Evaluate a model on a task."""
    data_iter = TaskData(task_name, batch_size=batch_size, max_seq_len=128)
    acc = compute_accuracy(model, data_iter, num_batches=num_batches)
    return acc


def run_single(args):
    """Run a single experiment."""
    variant = args.variant
    task = args.task
    
    config = TASK_CONFIGS[task]
    config['num_steps'] = args.steps or config['num_steps']
    config['lr'] = args.lr or config['lr']
    
    print(f"\n{'='*60}")
    print(f"Running: variant={variant}, task={task}")
    print(f"Config: {config}")
    print(f"{'='*60}")
    
    model = create_model(
        variant=variant,
        vocab_size=256,
        hidden_dim=config['hidden_dim'],
        n_layers=config['n_layers'],
        n_heads=config['n_heads'],
        head_dim=config['hidden_dim'] // config['n_heads'],
        max_seq_len=128,
    )
    
    total_params, trainable_params = model.count_params()
    print(f"  Total params: {total_params:,} | Trainable: {trainable_params:,}")
    
    data_iter = TaskData(task, batch_size=config['batch_size'], max_seq_len=128)
    
    model, metrics = train_model(
        model, data_iter,
        num_steps=config['num_steps'],
        lr=config['lr'],
        log_every=100,
        eval_every=500,
    )
    
    # Final evaluation
    final_acc = eval_model(model, task, num_batches=20, batch_size=config['batch_size'])
    print(f"\n  >>> Final accuracy: {final_acc:.4f}")
    
    result = {
        'variant': variant,
        'task': task,
        'accuracy': float(final_acc),
        'final_loss': float(metrics['final_loss']),
        'trainable_params': trainable_params,
        'total_params': total_params,
        'total_time': float(metrics['total_time']),
    }
    
    print(f"\nResult: {json.dumps(result, indent=2)}")
    return result


def run_all(args):
    """Run all variants on all tasks."""
    results = []
    
    for variant in VARIANTS:
        for task in TASKS:
            config = TASK_CONFIGS[task]
            ns = args.steps or config['num_steps']
            
            print(f"\n{'='*60}")
            print(f"Running: variant={variant}, task={task} ({ns} steps)")
            print(f"{'='*60}")
            
            model = create_model(
                variant=variant,
                vocab_size=256,
                hidden_dim=config['hidden_dim'],
                n_layers=config['n_layers'],
                n_heads=config['n_heads'],
                head_dim=config['hidden_dim'] // config['n_heads'],
                max_seq_len=128,
            )
            
            total_params, trainable_params = model.count_params()
            print(f"  Total params: {total_params:,} | Trainable: {trainable_params:,}")
            
            data_iter = TaskData(task, batch_size=config['batch_size'], max_seq_len=128)
            
            model, metrics = train_model(
                model, data_iter,
                num_steps=ns,
                lr=config['lr'],
                log_every=100,
                eval_every=500,
            )
            
            final_acc = eval_model(model, task, num_batches=20, 
                                   batch_size=config['batch_size'])
            
            result = {
                'variant': variant,
                'task': task,
                'accuracy': float(final_acc),
                'final_loss': float(metrics['final_loss']),
                'trainable_params': trainable_params,
                'total_params': total_params,
                'total_time': float(metrics['total_time']),
            }
            results.append(result)
            
            print(f"  >>> Accuracy: {final_acc:.4f} | Loss: {metrics['final_loss']:.4f}")
    
    # Print results table
    print("\n\n")
    print("=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)
    
    # Header
    header = f"{'Variant':<15}" + "".join(f"{t:<18}" for t in TASKS)
    print(header)
    print("-" * 80)
    
    for variant in VARIANTS:
        row = f"{variant:<15}"
        for task in TASKS:
            for r in results:
                if r['variant'] == variant and r['task'] == task:
                    row += f"{r['accuracy']*100:>6.2f}%    "
        print(row)
    
    print("=" * 80)
    
    # Save results
    with open('experiment_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to experiment_results.json")
    
    return results


def compute_param_counts(args):
    """Show parameter counts for all variants."""
    print(f"\n{'='*60}")
    print("Parameter counts by variant")
    print(f"{'='*60}")
    
    for variant in VARIANTS:
        model = create_model(variant=variant)
        total, trainable = model.count_params()
        frozen = total - trainable
        print(f"  {variant:<15}: {total:>8,} total | {trainable:>8,} trainable | {frozen:>8,} frozen")
    
    print()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='MixiT Experiment Runner')
    parser.add_argument('--mode', type=str, default='single',
                        choices=['single', 'all', 'param_counts'],
                        help='Run mode')
    parser.add_argument('--variant', type=str, default='standard',
                        choices=VARIANTS,
                        help='Model variant')
    parser.add_argument('--task', type=str, default='retrieval',
                        choices=TASKS,
                        help='Task name')
    parser.add_argument('--steps', type=int, default=None,
                        help='Number of training steps (overrides default)')
    parser.add_argument('--lr', type=float, default=None,
                        help='Learning rate (overrides default)')
    
    args = parser.parse_args()
    
    if args.mode == 'single':
        run_single(args)
    elif args.mode == 'all':
        run_all(args)
    elif args.mode == 'param_counts':
        compute_param_counts(args)
