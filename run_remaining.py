#!/usr/bin/env python3
"""
Run remaining experiments: frozen_qk dyck, full frozen_mlp, full mixit.
"""
import sys, os, time, json
sys.path.insert(0, '/Users/adamoreilly/arxiv-mlx/mixit_experiment')

import mlx.core as mx
from models import create_model
from tasks import TaskData
from train import train_model, compute_accuracy

OUTPUT_FILE = "/Users/adamoreilly/arxiv-mlx/mixit_experiment/remaining_results.json"
SEP = "=" * 70
DASH = "-" * 70

MODEL_CONFIG = {
    'vocab_size': 256,
    'hidden_dim': 256,
    'n_layers': 4,
    'n_heads': 4,
    'head_dim': 64,
    'max_seq_len': 128,
}

# Only the experiments we still need
REMAINING = [
    ('frozen_qk', [('dyck', 1500)]),
    ('frozen_mlp', [('retrieval', 2000), ('addition', 2000), ('dyck', 1500)]),
    ('mixit', [('retrieval', 2000), ('addition', 2000), ('dyck', 1500)]),
]

all_results = {}

def tee(text, f):
    print(text)
    f.write(text + "\n")
    f.flush()

with open(OUTPUT_FILE, 'w') as f:
    tee("=" * 70, f)
    tee("REMAINING EXPERIMENTS", f)
    tee(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S')}", f)
    tee("=" * 70, f)

    for variant, tasks in REMAINING:
        variant_results = []
        tee(f"\n{'='*70}", f)
        tee(f"VARIANT: {variant}", f)
        tee(f"{'='*70}", f)

        for task_name, num_steps in tasks:
            tee(f"\n{DASH}", f)
            tee(f"Experiment: variant={variant}, task={task_name}, steps={num_steps}", f)
            tee(DASH, f)

            model = create_model(variant=variant, **MODEL_CONFIG)
            total_params, trainable_params = model.count_params()
            tee(f"  Total params: {total_params:,} | Trainable: {trainable_params:,}", f)

            data = TaskData(task_name, batch_size=32, max_seq_len=128)

            tee(f"  Starting training...", f)
            model, metrics = train_model(
                model, data,
                num_steps=num_steps,
                lr=3e-4,
                log_every=200,
                eval_every=500,
            )

            eval_acc = compute_accuracy(model, data, num_batches=20)
            tee(f"  >>> RESULT: variant={variant}, task={task_name}, accuracy={eval_acc:.4f}", f)

            result = {
                'variant': variant,
                'task': task_name,
                'steps': num_steps,
                'accuracy': float(eval_acc),
                'final_loss': float(metrics.get('final_loss', 0)),
                'train_time': float(metrics.get('total_time', 0)),
            }
            variant_results.append(result)

        tee(f"\n  --- Summary for {variant} ---", f)
        tee(f"  {'Task':<15} {'Steps':<8} {'Accuracy':<12} {'Loss':<12} {'Time':<10}", f)
        tee(f"  {DASH}", f)
        for r in variant_results:
            tee(f"  {r['task']:<15} {r['steps']:<8} {r['accuracy']*100:>6.2f}%    {r['final_loss']:<12.4f} {r['train_time']:<10.1f}s", f)

        all_results[variant] = variant_results

    tee(f"\n\n{'='*70}", f)
    tee("DONE", f)
    tee(f"End time: {time.strftime('%Y-%m-%d %H:%M:%S')}", f)
    tee("=" * 70, f)

    json_path = OUTPUT_FILE.replace('.json', '_data.json')
    with open(json_path, 'w') as jf:
        json.dump(all_results, jf, indent=2)

print(f"\nResults written to {OUTPUT_FILE} and {json_path}")
