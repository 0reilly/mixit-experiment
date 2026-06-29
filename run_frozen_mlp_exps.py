"""
Run frozen_mlp experiments on retrieval (2000 steps), addition (2000 steps), dyck (1500 steps).
"""
import sys
sys.path.insert(0, '/Users/adamoreilly/arxiv-mlx/mixit_experiment')

import mlx.core as mx
from models import create_model
from tasks import TaskData
from train import train_model, compute_accuracy

# Common config
VARIANT = 'frozen_mlp'
HIDDEN_DIM = 256
N_LAYERS = 4
N_HEADS = 4
HEAD_DIM = 64
MAX_SEQ_LEN = 128
BATCH_SIZE = 32
LR = 3e-4

experiments = [
    ('retrieval', 2000),
    ('addition', 2000),
    ('dyck', 1500),
]

results = []

for task_name, num_steps in experiments:
    sep = "=" * 70
    print(sep)
    print("Experiment: variant=%s, task=%s, steps=%d" % (VARIANT, task_name, num_steps))
    print(sep)

    # Create model
    model = create_model(
        variant=VARIANT,
        vocab_size=256,
        hidden_dim=HIDDEN_DIM,
        n_layers=N_LAYERS,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
        max_seq_len=MAX_SEQ_LEN,
    )

    total_params, trainable_params = model.count_params()
    print("  Total params: %d" % total_params)
    print("  Trainable params: %d" % trainable_params)

    # Data
    data = TaskData(task_name, batch_size=BATCH_SIZE, max_seq_len=MAX_SEQ_LEN)

    # Train
    model, metrics = train_model(
        model, data,
        num_steps=num_steps,
        lr=LR,
        log_every=200,
        eval_every=500,
    )

    # Final eval
    eval_acc = compute_accuracy(model, data, num_batches=20)
    print("  Final accuracy (20 batches): %.4f" % eval_acc)

    results.append({
        'variant': VARIANT,
        'task': task_name,
        'steps': num_steps,
        'final_acc': eval_acc,
        'final_loss': metrics.get('final_loss', 'N/A'),
        'total_time': metrics.get('total_time', 'N/A'),
    })

print()
print("=" * 70)
print("RESULTS SUMMARY")
print("=" * 70)
for r in results:
    print("  variant=%s, task=%-12s, steps=%5d | accuracy=%.4f | loss=%s | time=%.1fs" % (
        r['variant'], r['task'], r['steps'], r['final_acc'], str(r['final_loss']), float(r['total_time'])))
