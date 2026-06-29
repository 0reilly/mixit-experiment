"""
Training loop for MixiT experiments.

Supports all 4 model variants and multiple tasks.
"""

import time
import math
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as opt

from models import create_model
from tasks import TaskData, accuracy_from_logits


def loss_fn(model, x, y):
    """Compute cross-entropy loss, ignoring -100 targets."""
    logits = model(x)
    
    B, S, V = logits.shape
    
    # Flatten
    logits_flat = logits.reshape(-1, V)
    targets_flat = y.reshape(-1)
    
    # Compute cross-entropy, ignore -100
    loss = mx.mean(nn.losses.cross_entropy(logits_flat, targets_flat, reduction='none'))
    
    # Mask out -100 positions
    mask = targets_flat != -100
    # Weighted sum
    total = mx.sum(mask.astype(mx.float32))
    masked_loss = mx.sum(loss * mask.astype(mx.float32)) / mx.maximum(total, 1.0)
    
    return masked_loss


def compute_accuracy(model, data_iter, num_batches=10):
    """Compute accuracy over several batches."""
    total_acc = 0.0
    total_count = 0
    
    for _ in range(num_batches):
        x, y = data_iter.get_batch()
        logits = model(x)
        preds = mx.argmax(logits, axis=-1)
        
        mask = y != -100
        correct = mx.sum((preds == y) * mask)
        total = mx.sum(mask)
        
        total_acc += correct.item()
        total_count += total.item()
    
    return total_acc / max(total_count, 1)


class MetricsTracker:
    """Track training metrics."""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.losses = []
        self.accuracies = []
        self.tokens_per_sec = []
        self.times = []
    
    def log(self, step, loss, acc, tok_s, elapsed):
        self.losses.append((step, loss))
        self.accuracies.append((step, acc))
        self.tokens_per_sec.append((step, tok_s))
        self.times.append((step, elapsed))
    
    def summary(self):
        if not self.losses:
            return {}
        return {
            'final_loss': self.losses[-1][1],
            'final_acc': self.accuracies[-1][1] if self.accuracies else 0,
            'best_acc': max(a[1] for a in self.accuracies) if self.accuracies else 0,
            'avg_tok_s': sum(t[1] for t in self.tokens_per_sec[-10:]) / max(len(self.tokens_per_sec[-10:]), 1),
            'total_time': self.times[-1][1] if self.times else 0,
        }


def train_model(model, data_iter, num_steps=1000, lr=3e-4, 
                weight_decay=0.1, warmup_steps=100, log_every=100,
                eval_every=200):
    """Train a model on a task."""
    
    # Get trainable parameter names (flat keys without the weight suffix)
    trainable_flat = model.get_trainable_params()
    trainable_names = set(trainable_flat.keys())
    
    # Helper to filter gradients to only trainable params
    def filter_grads(grads, prefix=''):
        """Filter gradients to only include trainable params."""
        if isinstance(grads, dict):
            filtered = {}
            for k, v in grads.items():
                full_key = f'{prefix}{k}.weight' if prefix else k
                if isinstance(v, dict):
                    sub = filter_grads(v, f'{prefix}{k}.' if prefix else f'{k}.')
                    if sub:
                        filtered[k] = sub
                elif isinstance(v, mx.array):
                    if full_key in trainable_names:
                        filtered[k] = v
                    else:
                        filtered[k] = mx.stop_gradient(v)  # freeze
                else:
                    filtered[k] = v
            return filtered
        elif isinstance(grads, list):
            return [filter_grads(g, f'{prefix}{i}.') for i, g in enumerate(grads)]
        return grads
    
    # Optimizer: AdamW with warmup cosine schedule
    def schedule(step):
        step_arr = mx.array(step, dtype=mx.float32)
        if step < warmup_steps:
            return lr * step_arr / warmup_steps
        # Cosine decay
        progress = (step_arr - warmup_steps) / max(num_steps - warmup_steps, 1)
        return lr * 0.5 * (1.0 + mx.cos(math.pi * mx.clip(progress, 0.0, 1.0)))
    
    optimizer = opt.AdamW(learning_rate=schedule, weight_decay=weight_decay)
    
    # Loss and gradient function
    loss_and_grad_fn = nn.value_and_grad(model, loss_fn)
    
    metrics = MetricsTracker()
    start_time = time.time()
    total_tokens = 0
    
    for step in range(1, num_steps + 1):
        x, y = data_iter.get_batch()
        
        # Forward + backward
        loss, grads = loss_and_grad_fn(model, x, y)
        
        # Filter gradients for frozen params
        grads = filter_grads(grads)
        
        # Update
        optimizer.update(model, grads)
        
        # Track tokens
        mask = y != -100
        n_tokens = mx.sum(mask.astype(mx.int32)).item()
        total_tokens += n_tokens
        
        # Logging
        if step % log_every == 0 or step == 1:
            elapsed = time.time() - start_time
            tok_s = total_tokens / max(elapsed, 0.001)
            acc = accuracy_from_logits(model(x), y).item()
            
            metrics.log(step, loss.item(), acc, tok_s, elapsed)
            
            print(f"  Step {step:5d}/{num_steps} | Loss: {loss.item():.4f} | "
                  f"Acc: {acc:.4f} | Tok/s: {tok_s:.0f}")
        
        # Evaluation
        if step % eval_every == 0:
            eval_acc = compute_accuracy(model, data_iter, num_batches=5)
            print(f"  >>> Eval Accuracy: {eval_acc:.4f}")
    
    total_time = time.time() - start_time
    final_metrics = metrics.summary()
    final_metrics['total_time'] = total_time
    
    return model, final_metrics


def run_experiment(variant, task_name, num_steps=2000, batch_size=32,
                   hidden_dim=256, n_layers=6, n_heads=4, lr=3e-4,
                   verbose=True):
    """
    Run a single experiment: train a model variant on a task.
    
    Returns: (model, metrics_dict)
    """
    if verbose:
        print(f"\n{'='*60}")
        print(f"Experiment: variant={variant}, task={task_name}")
        print(f"{'='*60}")
    
    # Create model
    model = create_model(
        variant=variant,
        vocab_size=256,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        n_heads=n_heads,
        head_dim=hidden_dim // n_heads,
        max_seq_len=128,
    )
    
    total_params, trainable_params = model.count_params()
    if verbose:
        print(f"  Total params: {total_params:,}")
        print(f"  Trainable params: {trainable_params:,}")
    
    # Data
    data_iter = TaskData(task_name, batch_size=batch_size, max_seq_len=128)
    
    # Train
    model, metrics = train_model(
        model, data_iter,
        num_steps=num_steps,
        lr=lr,
        log_every=100,
        eval_every=500,
    )
    
    if verbose:
        print(f"  Final loss: {metrics['final_loss']:.4f}")
        print(f"  Final accuracy: {metrics['final_acc']:.4f}")
        print(f"  Total time: {metrics['total_time']:.1f}s")
    
    return model, metrics
