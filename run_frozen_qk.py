"""
Run frozen_qk variant on retrieval (2000 steps), addition (2000 steps), dyck (1500 steps).
"""
import mlx.core as mx
from models import create_model
from tasks import TaskData
from train import train_model, compute_accuracy

HIDDEN_DIM = 256
N_LAYERS = 4
N_HEADS = 4
HEAD_DIM = HIDDEN_DIM // N_HEADS  # = 64
VARIANT = 'frozen_qk'
BATCH_SIZE = 32
LR = 3e-4
MAX_SEQ_LEN = 128

results = {}

for task_name, num_steps in [('retrieval', 2000), ('addition', 2000), ('dyck', 1500)]:
    sep = "=" * 60
    print(f"\n{sep}")
    print(f"Experiment: variant={VARIANT}, task={task_name}, steps={num_steps}")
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
    print(f"  Total params: {total_params:,}")
    print(f"  Trainable params: {trainable_params:,}")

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

    # Final eval (more batches for accuracy)
    eval_acc = compute_accuracy(model, data, num_batches=20)
    print(f"\n  FINAL RESULT: variant={VARIANT}, task={task_name}, accuracy={eval_acc:.4f}")

    results[task_name] = {
        'final_loss': metrics.get('final_loss', 0),
        'final_acc': metrics.get('final_acc', 0),
        'eval_accuracy': eval_acc,
        'total_time': metrics.get('total_time', 0),
        'avg_tok_s': metrics.get('avg_tok_s', 0),
    }

# Summary
sep = "=" * 60
print(f"\n\n{sep}")
print("SUMMARY: frozen_qk variant")
print(sep)
print(f"{'Task':<15} {'Steps':<8} {'Final Acc':<12} {'Eval Acc (20b)':<16} {'Time':<8}")
print("-" * 60)
for task_name, r in results.items():
    steps = 2000 if task_name != 'dyck' else 1500
    print(f"{task_name:<15} {steps:<8} {r['final_acc']:<12.4f} {r['eval_accuracy']:<16.4f} {r['total_time']:<8.1f}s")
print(sep)
