"""
Run MixiT variant experiments on retrieval, addition, and dyck tasks.
"""
import mlx.core as mx
from models import create_model
from tasks import TaskData
from train import train_model, compute_accuracy

configs = [
    ('retrieval', 2000),
    ('addition', 2000),
    ('dyck', 1500),
]

results = []

for task_name, num_steps in configs:
    bar = "=" * 60
    print()
    print(bar)
    print("Starting experiment: variant=mixit, task={}, steps={}".format(task_name, num_steps))
    print(bar)
    
    # Create model
    model = create_model(
        variant='mixit',
        vocab_size=256,
        hidden_dim=256,
        n_layers=4,
        n_heads=4,
        head_dim=64,
        max_seq_len=128,
    )
    
    total_params, trainable_params = model.count_params()
    print("  Total params: {:,}".format(total_params))
    print("  Trainable params: {:,}".format(trainable_params))
    
    # Data
    data = TaskData(task_name, batch_size=32, max_seq_len=128)
    
    # Train
    model, metrics = train_model(
        model, data,
        num_steps=num_steps,
        lr=3e-4,
        log_every=200,
        eval_every=500,
    )
    
    # Final eval
    eval_acc = compute_accuracy(model, data, num_batches=20)
    print("  Final computed accuracy: {:.4f}".format(eval_acc))
    
    results.append((task_name, num_steps, eval_acc, metrics))

bar = "=" * 60
dash = "-" * 60
print()
print()
print(bar)
print("SUMMARY OF RESULTS")
print(bar)
print("{:<15} {:<8} {:<12} {:<12} {:<10}".format('Task', 'Steps', 'Accuracy', 'Final Loss', 'Time (s)'))
print(dash)
for task_name, num_steps, eval_acc, metrics in results:
    print("{:<15} {:<8} {:<12.4f} {:<12.4f} {:<10.1f}".format(
        task_name, num_steps, eval_acc,
        metrics.get('final_loss', 0),
        metrics.get('total_time', 0)))
print(bar)
