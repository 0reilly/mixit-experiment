"""
Task generators for the MixiT experiments.

Implements tasks from the paper:
1. Needle-in-a-Haystack (Retrieval)
2. Decimal Addition
3. Modular Addition
4. Dyck-1 (Parentheses Balancing)
"""

import random
import math
import numpy as np


# ==================== Vocabulary ====================
# We use a simple 256-token vocabulary:
# 0-9: digits
# 10: + (plus)
# 11: = (equals)
# 12: space separator
# 13: ( (open paren)
# 14: ) (close paren)
# 15-19: reserved for task-specific tokens
# 20+: random tokens for retrieval tasks

VOCAB_SIZE = 256

# Special tokens
DIGIT_START = 0
PLUS = 10
EQUALS = 11
SPACE = 12
OPEN_PAREN = 13
CLOSE_PAREN = 14
# Retrieval uses tokens 20-255 for keys and 1-19 for values

# For retrieval: keys in [VOCAB_SIZE//2, VOCAB_SIZE) = [128, 256)
# Values in [1, VOCAB_SIZE//2 - 1] = [1, 127]
RET_KEY_START = VOCAB_SIZE // 2
RET_VAL_END = VOCAB_SIZE // 2 - 1


def _rng(seed=None):
    """Get a seeded RNG."""
    return random.Random(seed)


# ==================== Retrieval (Needle in a Haystack) ====================

def generate_retrieval_batch(batch_size, max_pairs=10, rng=None):
    """
    Generate a batch of retrieval tasks.
    
    Each example:
    [(k1, v1), (k2, v2), ..., (km, vm), kq] -> predict vq
    
    Format: k v k v ... k v k_q [target: v_q]
    All tokens are vocabulary indices.
    """
    if rng is None:
        rng = _rng()
    
    batch_inputs = []
    batch_targets = []
    
    for _ in range(batch_size):
        m = rng.randint(1, max_pairs)
        
        # Sample keys from [VOCAB_SIZE//2, VOCAB_SIZE)
        keys = [rng.randint(RET_KEY_START, VOCAB_SIZE - 1) for _ in range(m)]
        # Sample values from [1, VOCAB_SIZE//2 - 1]
        values = [rng.randint(1, RET_VAL_END) for _ in range(m)]
        
        # Interleave: k1, v1, k2, v2, ..., km, vm
        seq = []
        for k, v in zip(keys, values):
            seq.append(k)
            seq.append(v)
        
        # Pick a random query key
        q_idx = rng.randint(0, m - 1)
        query_key = keys[q_idx]
        target_val = values[q_idx]
        
        # Build sequence: [k1, v1, k2, v2, ..., km, vm, k_q, v_q]
        # For next-token prediction, the model sees k_q and predicts v_q
        seq.append(query_key)
        seq.append(target_val)
        
        batch_inputs.append(seq)
        batch_targets.append(seq)
    
    return batch_inputs, batch_targets


# ==================== Decimal Addition ====================

def generate_addition_batch(batch_size, num_digits=10, rng=None):
    """
    Generate decimal addition tasks.
    
    Format: "a+b=" followed by sum digits
    Using digit tokens 0-9.
    
    Example with 3 digits: 123+456=579
    Tokens: [1,2,3,10,4,5,6,11,5,7,9]
    """
    if rng is None:
        rng = _rng()
    
    batch_inputs = []
    batch_targets = []
    
    for _ in range(batch_size):
        a = rng.randint(10**(num_digits-1), 10**num_digits - 1)
        b = rng.randint(10**(num_digits-1), 10**num_digits - 1)
        c = a + b
        c_str = str(c)
        
        # Input: digits of a, plus, digits of b, equals
        a_digits = [int(d) for d in str(a)]
        b_digits = [int(d) for d in str(b)]
        c_digits = [int(d) for d in c_str]
        
        seq = a_digits + [PLUS] + b_digits + [EQUALS] + c_digits
        
        # Targets: predict each position
        targets = [-100] * len(seq)
        # Copy tokens for non-prediction positions
        # Actually for language modeling we predict next token:
        # The target at position i is the token at position i+1
        
        batch_inputs.append(seq)
        batch_targets.append(seq)  # For next-token prediction, targets = inputs shifted left
    
    # For next-token prediction, targets = input shifted left by 1
    # We do this in the training loop
    return batch_inputs, batch_targets


# ==================== Modular Addition ====================

def generate_modular_addition_batch(batch_size, p=599, rng=None):
    """
    Generate modular addition tasks.
    
    Format: "a+b=" followed by result mod p
    We encode numbers as digit sequences with a sentinel.
    """
    if rng is None:
        rng = _rng()
    
    batch_inputs = []
    batch_targets = []
    
    for _ in range(batch_size):
        a = rng.randint(1, p)
        b = rng.randint(1, p)
        c = (a + b) % p
        
        # Encode as: a_digits, PLUS, b_digits, EQUALS, c_digits
        a_digits = [int(d) for d in str(a)]
        b_digits = [int(d) for d in str(b)]
        c_digits = [int(d) for d in str(c)]
        
        seq = a_digits + [PLUS] + b_digits + [EQUALS] + [SPACE] + c_digits
        
        batch_inputs.append(seq)
        batch_targets.append(seq)
    
    return batch_inputs, batch_targets


# ==================== Dyck-1 (Parentheses Balancing) ====================

def generate_dyck_batch(batch_size, seq_len=40, rng=None):
    """
    Generate Dyck-1 (parentheses balancing) sequences.
    
    Binary classification: is the sequence balanced?
    Sequence uses OPEN_PAREN(13) and CLOSE_PAREN(14).
    
    We frame this as next-token prediction where the final token
    indicates balance (1) or imbalance (0).
    """
    if rng is None:
        rng = _rng()
    
    batch_inputs = []
    batch_targets = []
    
    for _ in range(batch_size):
        is_balanced = rng.choice([True, False])
        
        if is_balanced:
            # Generate a balanced sequence
            n_pairs = seq_len // 2
            seq = []
            depth = 0
            remaining_open = n_pairs
            remaining_close = n_pairs
            
            # Generate Dyck word uniformly using the ballot/Catalan method
            for _ in range(seq_len):
                if remaining_open > 0 and (remaining_close == remaining_open or 
                    rng.random() < remaining_open / (remaining_open + remaining_close)):
                    seq.append(OPEN_PAREN)
                    remaining_open -= 1
                    depth += 1
                else:
                    seq.append(CLOSE_PAREN)
                    remaining_close -= 1
                    depth -= 1
        else:
            # Generate an unbalanced sequence
            # Random parentheses with equal chance but ensure imbalance
            seq = []
            balance = 0
            for i in range(seq_len):
                if rng.random() < 0.5:
                    seq.append(OPEN_PAREN)
                    balance += 1
                else:
                    seq.append(CLOSE_PAREN)
                    balance -= 1
            
            # Ensure it's unbalanced (if balanced, flip one)
            if balance == 0:
                # Actually check if every prefix has >= opening parens
                bal = 0
                valid = True
                for p in seq:
                    if p == OPEN_PAREN:
                        bal += 1
                    else:
                        bal -= 1
                    if bal < 0:
                        valid = False
                        break
                if valid:
                    # It's actually balanced, flip a random position
                    idx = rng.randint(0, seq_len - 1)
                    seq[idx] = CLOSE_PAREN if seq[idx] == OPEN_PAREN else OPEN_PAREN
        
        # The model predicts next token. 
        # We add a classification token at the end.
        # Input: sequence of parens + [EQUALS]
        # Output should be 1 (for balanced) or 0 (for unbalanced) after EQUALS
        
        label_token = 1 if is_balanced else 0
        seq = seq + [EQUALS, label_token]
        
        batch_inputs.append(seq)
        batch_targets.append(seq)
    
    return batch_inputs, batch_targets


# ==================== Collation ====================

def collate_batch(inputs, targets, pad_token=0, max_seq_len=128):
    """Collate a batch of variable-length sequences."""
    import mlx.core as mx
    
    # Truncate/pad to max_seq_len
    batch_size = len(inputs)
    
    x = mx.full((batch_size, max_seq_len), pad_token, dtype=mx.int32)
    y = mx.full((batch_size, max_seq_len), -100, dtype=mx.int32)
    
    for i, (seq_in, seq_tgt) in enumerate(zip(inputs, targets)):
        length = min(len(seq_in), max_seq_len)
        x[i, :length] = mx.array(seq_in[:length], dtype=mx.int32)
        y[i, :length] = mx.array(seq_tgt[:length], dtype=mx.int32)
    
    return x, y


# ==================== Evaluation metrics ====================

def accuracy_from_logits(logits, targets):
    """Compute accuracy, ignoring -100 targets."""
    import mlx.core as mx
    
    preds = mx.argmax(logits, axis=-1)  # [B, S]
    mask = targets != -100
    
    correct = mx.sum((preds == targets) * mask)
    total = mx.sum(mask)
    
    return correct / total


# ==================== Data iterator ====================

class TaskData:
    """Data iterator for a given task."""
    
    def __init__(self, task_name, batch_size=32, max_seq_len=128, seed=0):
        self.task_name = task_name
        self.batch_size = batch_size
        self.max_seq_len = max_seq_len
        self.rng = _rng(seed)
        
        self.generators = {
            'retrieval': (generate_retrieval_batch, {'max_pairs': 10}),
            'addition': (generate_addition_batch, {'num_digits': 10}),
            'modular_add': (generate_modular_addition_batch, {'p': 599}),
            'dyck': (generate_dyck_batch, {'seq_len': 40}),
        }
        
        if task_name not in self.generators:
            raise ValueError(f"Unknown task: {task_name}. Options: {list(self.generators.keys())}")
        
        self.gen_func, self.gen_kwargs = self.generators[task_name]
    
    def get_batch(self):
        """Get a batch of data."""
        inputs, targets = self.gen_func(
            self.batch_size, 
            rng=self.rng,
            **self.gen_kwargs
        )
        
        # For next-token prediction, shift targets: 
        # target at position i = input at position i+1
        shifted_targets = []
        for seq_in, seq_tgt in zip(inputs, targets):
            if seq_tgt == seq_in:  # standard next-token prediction
                shifted = seq_in[1:] + [-100]
            else:
                shifted = seq_tgt
            shifted_targets.append(shifted)
        
        x, y = collate_batch(inputs, shifted_targets, max_seq_len=self.max_seq_len)
        return x, y
