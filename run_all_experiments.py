#!/usr/bin/env python3
"""
Master experiment runner: runs all 4 variants (standard, frozen_qk, frozen_mlp, mixit)
on 3 tasks each (retrieval 2000, addition 2000, dyck 1500) and dumps results to a file.
"""
import sys, os, time, json
sys.path.insert(0, '/Users/adamoreilly/arxiv-mlx/mixit_experiment')

import mlx.core as mx
from models import create_model
from tasks import TaskData
from train import train_model, compute_accuracy

OUTPUT_FILE = "/Users/adamoreilly/arxiv-mlx/mixit_experiment/final_results.json"
SEP = "=" * 70
DASH = "-" * 70

VARIANTS = ['standard', 'frozen_qk', 'frozen_mlp', 'mixit']
TASKS = [('retrieval', 2000), ('addition', 2000), ('dyck', 1500)]

MODEL_CONFIG = {
    'vocab_size': 256,
    'hidden_dim': 256,
    'n_layers': 4,
    'n_heads': 4,
    'head_dim': 64,
    'max_seq_len': 128,
}

all_results = {}

def tee(text, f):
    print(text)
    f.write(text + "\n")
    f.flush()

with open(OUTPUT_FILE, 'w') as f:
    tee("=" * 70, f)
    tee("MIXIT EXPERIMENT: All Variants Benchmark", f)
    tee(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S')}", f)
    tee("=" * 70, f)

    for variant in VARIANTS:
        variant_results = []
        tee(f"\n{'='*70}", f)
        tee(f"VARIANT: {variant}", f)
        tee(f"{'='*70}", f)

        for task_name, num_steps in TASKS:
            tee(f"\n{DASH}", f)
            tee(f"Experiment: variant={variant}, task={task_name}, steps={num_steps}", f)
            tee(DASH, f)

            model = create_model(variant=variant, **MODEL_CONFIG)
            total_params, trainable_params = model.count_params()
            tee(f"  Total params: {total_params:,} | Trainable: {trainable_params:,}", f)

            data = TaskData(task_name, batch_size=32, max_seq_len=128)

            tee(f"  Starting training...", f)
            start_t = time.time()
            model, metrics = train_model(
                model, data,
                num_steps=num_steps,
                lr=3e-4,
                log_every=200,
                eval_every=500,
            )
            wall_time = time.time() - start_t

            tee(f"  Training done in {wall_time:.1f}s (wall clock)", f)

            eval_acc = compute_accuracy(model, data, num_batches=20)
            tee(f"  >>> RESULT: variant={variant}, task={task_name}, accuracy={eval_acc:.4f}", f)

            result = {
                'variant': variant,
                'task': task_name,
                'steps': num_steps,
                'accuracy': float(eval_acc),
                'final_loss': float(metrics.get('final_loss', 0)),
                'train_time': float(metrics.get('total_time', 0)),
                'wall_time': wall_time,
            }
            variant_results.append(result)

        tee(f"\n  --- Summary for {variant} ---", f)
        tee(f"  {'Task':<15} {'Steps':<8} {'Accuracy':<12} {'Loss':<12} {'Time':<10}", f)
        tee(f"  {DASH}", f)
        for r in variant_results:
            tee(f"  {r['task']:<15} {r['steps']:<8} {r['accuracy']*100:>6.2f}%    {r['final_loss']:<12.4f} {r['train_time']:<10.1f}s", f)

        all_results[variant] = variant_results

    # Final grand summary
    tee(f"\n\n{'='*70}", f)
    tee("FINAL GRAND SUMMARY (all variants)", f)
    tee(f"{'='*70}", f)
    header = f"  {'Variant':<15} {'Task':<15} {'Steps':<8} {'Accuracy':<12} {'Loss':<12} {'Time':<10}"
    tee(header, f)
    tee(f"  {DASH}", f)
    for variant in VARIANTS:
        for r in all_results[variant]:
            tee(f"  {r['variant']:<15} {r['task']:<15} {r['steps']:<8} {r['accuracy']*100:>6.2f}%    {r['final_loss']:<12.4f} {r['train_time']:<10.1f}s", f)

    tee(f"\n\n{'='*70}", f)
    tee(f"End time: {time.strftime('%Y-%m-%d %H:%M:%S')}", f)
    tee("=" * 70, f)

    # Also dump JSON for easy processing
    json_path = OUTPUT_FILE.replace('.json', '_data.json')
    with open(json_path, 'w') as jf:
        json.dump(all_results, jf, indent=2)

print(f"\nResults written to {OUTPUT_FILE} and {json_path}")
