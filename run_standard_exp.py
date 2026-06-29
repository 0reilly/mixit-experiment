"""
Run standard variant experiments on retrieval (2000), addition (2000), dyck (1500).
"""
import sys
sys.path.insert(0, '/Users/adamoreilly/arxiv-mlx/mixit_experiment')

import mlx.core as mx
from models import create_model
from tasks import TaskData
from train import train_model, compute_accuracy

SEP = "=" * 60
DASH = "-" * 60

TASKS = {
    'retrieval': 2000,
    'addition': 2000,
    'dyck': 1500,
}

results = []

for task_name, num_steps in TASKS.items():
    print()
    print(SEP)
    print(f"Experiment: variant=standard, task={task_name}, steps={num_steps}")
    print(SEP)

    model = create_model(
        variant='standard',
        vocab_size=256,
        hidden_dim=256,
        n_layers=4,
        n_heads=4,
        head_dim=64,
        max_seq_len=128,
    )

    total_params, trainable_params = model.count_params()
    print(f"  Total params: {total_params:,} | Trainable: {trainable_params:,}")

    data = TaskData(task_name, batch_size=32, max_seq_len=128)

    model, metrics = train_model(
        model, data,
        num_steps=num_steps,
        lr=3e-4,
        log_every=200,
        eval_every=500,
    )

    # Final eval
    eval_acc = compute_accuracy(model, data, num_batches=20)
    print()
    print(f"  >>> RESULT: variant=standard, task={task_name}, accuracy={eval_acc:.4f}")

    results.append({
        'task': task_name,
        'steps': num_steps,
        'accuracy': float(eval_acc),
        'final_loss': float(metrics['final_loss']),
        'total_time': float(metrics['total_time']),
    })

# Print summary table
print()
print()
print(SEP)
print("FINAL RESULTS SUMMARY")
print(SEP)
header = f"{'Task':<15} {'Steps':<8} {'Accuracy':<12} {'Loss':<12} {'Time':<10}"
print(header)
print(DASH)
for r in results:
    print(f"{r['task']:<15} {r['steps']:<8} {r['accuracy']*100:>6.2f}%    {r['final_loss']:<12.4f} {r['total_time']:<10.1f}s")
print(SEP)
