# MINI-GPT FROM SCRATCH WITH ADAM OPTIMIZER

import numpy as np
import sys

# ADAM OPTIMIZER


class Adam:
    
    def __init__(self, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m = {}
        self.v = {}
    
    def step(self, param, grad, key):

        if key not in self.m:
            self.m[key] = np.zeros_like(grad)
            self.v[key] = np.zeros_like(grad)
        
        self.t += 1
        
        # Update biased first moment estimate
        self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * grad
        
        # Update biased second moment estimate
        self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * grad**2
        
        # Bias correction
        m_hat = self.m[key] / (1 - self.beta1**self.t)
        v_hat = self.v[key] / (1 - self.beta2**self.t)
        
        # Update parameter
        param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
        
        return param


# TOKENIZER

class CharTokenizer:
    def __init__(self):
        self.char_to_idx = {}
        self.idx_to_char = {}
        self.vocab_size = 0
    
    def fit(self, text):
        chars = sorted(list(set(text)))
        self.vocab_size = len(chars)
        self.char_to_idx = {ch: i for i, ch in enumerate(chars)}
        self.idx_to_char = {i: ch for i, ch in enumerate(chars)}
        print(f"Vocabulary size: {self.vocab_size} chars")

    def encode(self, text):
        return [self.char_to_idx[ch] for ch in text]
    
    def decode(self, indices):
        return ''.join([self.idx_to_char[i] for i in indices])


# HELPER FUNCTIONS

def init_params(shape, scale=0.02):
    return np.random.randn(*shape).astype(np.float32) * scale

def softmax(x, axis=-1):
    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2/np.pi) * (x + 0.044715 * x**3)))

def clip_grad(grad, max_norm=1.0):
    norm = np.linalg.norm(grad)
    if norm > max_norm:
        grad = grad * (max_norm / (norm + 1e-8))
    return grad

# DATA LOADER

class DataLoader:
    def __init__(self, tokens, block_size, batch_size):
        self.tokens = np.array(tokens)
        self.block_size = block_size
        self.batch_size = batch_size
        print(f"DataLoader: {len(tokens):,} tokens")

    def get_batch(self):
        starts = np.random.randint(0, len(self.tokens) - self.block_size - 1, size=self.batch_size)
        X = np.stack([self.tokens[i: i + self.block_size] for i in starts])
        Y = np.stack([self.tokens[i + 1: i + self.block_size + 1] for i in starts])
        return X, Y

# ATTENTION HEAD 

class AttentionHead:
    def __init__(self, n_embd, head_size, block_size, layer_id, head_id):
        self.W_q = init_params((n_embd, head_size))
        self.W_k = init_params((n_embd, head_size))
        self.W_v = init_params((n_embd, head_size))
        self.head_size = head_size
        self.mask = np.tril(np.ones((block_size, block_size)))
        
        # Unique keys for Adam optimizer
        self.key_q = f"L{layer_id}_H{head_id}_Wq"
        self.key_k = f"L{layer_id}_H{head_id}_Wk"
        self.key_v = f"L{layer_id}_H{head_id}_Wv"

    def forward(self, x):
        B, T, C = x.shape
        Q = x @ self.W_q
        K = x @ self.W_k
        V = x @ self.W_v

        scores = Q @ K.transpose(0, 2, 1) / np.sqrt(self.head_size)
        mask = self.mask[:T, :T]
        scores = np.where(mask == 0, -1e9, scores)
        attention_weights = softmax(scores, axis=-1)
        output = attention_weights @ V
        self.cache = (x, Q, K, V, attention_weights)
        return output
    
    def backward(self, d_out, optimizer):
        x, Q, K, V, attn_weights = self.cache
        B, T, hs = d_out.shape
        
        d_attn = d_out @ V.transpose(0, 2, 1)
        d_V = attn_weights.transpose(0, 2, 1) @ d_out
        
        d_scores = attn_weights * (d_attn - np.sum(d_attn * attn_weights, axis=-1, keepdims=True))
        d_scores = d_scores / np.sqrt(self.head_size)
        
        mask = self.mask[:T, :T]
        d_scores = np.where(mask == 0, 0, d_scores)
        
        d_Q = d_scores @ K
        d_K = d_scores.transpose(0, 2, 1) @ Q
        
        d_W_q = np.mean(x.transpose(0, 2, 1) @ d_Q, axis=0)
        d_W_k = np.mean(x.transpose(0, 2, 1) @ d_K, axis=0)
        d_W_v = np.mean(x.transpose(0, 2, 1) @ d_V, axis=0)
        
        # Compute d_x BEFORE updating weights
        d_x = d_Q @ self.W_q.T + d_K @ self.W_k.T + d_V @ self.W_v.T
        
        # Update with Adam
        self.W_q = optimizer.step(self.W_q, clip_grad(d_W_q), self.key_q)
        self.W_k = optimizer.step(self.W_k, clip_grad(d_W_k), self.key_k)
        self.W_v = optimizer.step(self.W_v, clip_grad(d_W_v), self.key_v)
        
        return d_x

# MULTI-HEAD ATTENTION

class MultiHeadAttention:
    def __init__(self, n_embd, n_head, block_size, layer_id):
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.head_size = n_embd // n_head
        
        self.heads = [
            AttentionHead(n_embd, self.head_size, block_size, layer_id, h)
            for h in range(n_head)
        ]
        
        self.W_o = init_params((n_embd, n_embd))
        self.key_Wo = f"L{layer_id}_Wo"

    def forward(self, x):
        head_outputs = [head.forward(x) for head in self.heads]
        concat = np.concatenate(head_outputs, axis=-1)
        self.cache_concat = concat
        output = concat @ self.W_o
        return output
    
    def backward(self, d_out, optimizer):
        d_concat = d_out @ self.W_o.T
        d_W_o = np.mean(self.cache_concat.transpose(0, 2, 1) @ d_out, axis=0)
        self.W_o = optimizer.step(self.W_o, clip_grad(d_W_o), self.key_Wo)
        
        d_heads = np.split(d_concat, self.n_head, axis=-1)
        d_x_list = [head.backward(d_h, optimizer) for head, d_h in zip(self.heads, d_heads)]
        return sum(d_x_list)

# FEED FORWARD

class FeedForward:
    def __init__(self, n_embd, layer_id):
        hidden_dim = 4 * n_embd
        self.W1 = init_params((n_embd, hidden_dim))
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.W2 = init_params((hidden_dim, n_embd))
        self.b2 = np.zeros(n_embd, dtype=np.float32)
        
        # Adam keys
        self.key_W1 = f"L{layer_id}_FFN_W1"
        self.key_b1 = f"L{layer_id}_FFN_b1"
        self.key_W2 = f"L{layer_id}_FFN_W2"
        self.key_b2 = f"L{layer_id}_FFN_b2"

    def forward(self, x):
        hidden = x @ self.W1 + self.b1
        activated = gelu(hidden)
        output = activated @ self.W2 + self.b2
        self.cache = (x, hidden, activated)
        return output
    
    def backward(self, d_out, optimizer):
        x, hidden, activated = self.cache
        B, T = d_out.shape[0], d_out.shape[1]
        
        d_activated = d_out @ self.W2.T
        
        act_flat = activated.reshape(-1, activated.shape[-1])
        dout_flat = d_out.reshape(-1, d_out.shape[-1])
        d_W2 = (act_flat.T @ dout_flat) / (B * T)
        d_b2 = np.mean(d_out, axis=(0, 1))
        
        h = hidden
        tanh_arg = np.sqrt(2/np.pi) * (h + 0.044715 * h**3)
        tanh_val = np.tanh(tanh_arg)
        dtanh = 1 - tanh_val**2
        darg = np.sqrt(2/np.pi) * (1 + 3 * 0.044715 * h**2)
        dgelu = 0.5 * (1 + tanh_val) + 0.5 * h * dtanh * darg
        d_hidden = d_activated * dgelu
        
        d_x = d_hidden @ self.W1.T
        
        x_flat = x.reshape(-1, x.shape[-1])
        dhid_flat = d_hidden.reshape(-1, d_hidden.shape[-1])
        d_W1 = (x_flat.T @ dhid_flat) / (B * T)
        d_b1 = np.mean(d_hidden, axis=(0, 1))
        
        # Update with Adam
        self.W1 = optimizer.step(self.W1, clip_grad(d_W1), self.key_W1)
        self.b1 = optimizer.step(self.b1, clip_grad(d_b1), self.key_b1)
        self.W2 = optimizer.step(self.W2, clip_grad(d_W2), self.key_W2)
        self.b2 = optimizer.step(self.b2, clip_grad(d_b2), self.key_b2)
        
        return d_x

# LAYER NORM - WITH ADAM

class LayerNorm:
    def __init__(self, n_embd, layer_id, eps=1e-5):
        self.gamma = np.ones(n_embd, dtype=np.float32)
        self.beta = np.zeros(n_embd, dtype=np.float32)
        self.eps = eps
        
        self.key_gamma = f"L{layer_id}_LN_gamma"
        self.key_beta = f"L{layer_id}_LN_beta"

    def forward(self, x):
        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        x_norm = (x - mean) / np.sqrt(var + self.eps)
        output = self.gamma * x_norm + self.beta
        self.cache = (x, mean, var, x_norm)
        return output

    def backward(self, d_out, optimizer):
        x, mean, var, x_norm = self.cache
        N = d_out.shape[-1]
        B, T = d_out.shape[0], d_out.shape[1]
        
        d_gamma = np.sum(d_out * x_norm, axis=(0, 1))
        d_beta = np.sum(d_out, axis=(0, 1))
        
        d_x_norm = d_out * self.gamma
        std_inv = 1.0 / np.sqrt(var + self.eps)
        
        d_var = np.sum(d_x_norm * (x - mean) * (-0.5) * (var + self.eps)**(-1.5), axis=-1, keepdims=True)
        d_mean = np.sum(d_x_norm * (-std_inv), axis=-1, keepdims=True) + d_var * np.mean(-2 * (x - mean), axis=-1, keepdims=True)
        
        d_x = d_x_norm * std_inv + d_var * 2 * (x - mean) / N + d_mean / N
        
        # Update with Adam
        self.gamma = optimizer.step(self.gamma, d_gamma / (B * T), self.key_gamma)
        self.beta = optimizer.step(self.beta, d_beta / (B * T), self.key_beta)
        
        return d_x

# TRANSFORMER BLOCK

class TransformerBlock:
    def __init__(self, n_embd, n_head, block_size, layer_id):
        self.ln1 = LayerNorm(n_embd, f"{layer_id}_attn")
        self.attn = MultiHeadAttention(n_embd, n_head, block_size, layer_id)
        self.ln2 = LayerNorm(n_embd, f"{layer_id}_ffn")
        self.ffn = FeedForward(n_embd, layer_id)

    def forward(self, x):
        self.x1 = x
        attn_out = self.attn.forward(self.ln1.forward(x))
        x = x + attn_out
        
        self.x2 = x
        ffn_out = self.ffn.forward(self.ln2.forward(x))
        x = x + ffn_out
        
        return x
    
    def backward(self, d_out, optimizer):
        # FFN path
        d_ln2 = self.ffn.backward(d_out, optimizer)
        d_x2 = self.ln2.backward(d_ln2, optimizer) + d_out
        
        # Attention path
        d_ln1 = self.attn.backward(d_x2, optimizer)
        d_x1 = self.ln1.backward(d_ln1, optimizer) + d_x2
        
        return d_x1


# LOSS FUNCTION

def cross_entropy_loss(logits, targets):
    B, T, V = logits.shape
    probs = softmax(logits, axis=-1)
    probs = np.clip(probs, 1e-8, 1.0)
    batch_idx = np.arange(B)[:, None]
    time_idx = np.arange(T)[None, :]
    correct_probs = probs[batch_idx, time_idx, targets]
    loss = -np.mean(np.log(correct_probs))
    return loss, probs

# MINI-GPT MODEL - WITH ADAM

class MiniGPT:
    def __init__(self, vocab_size, n_embd, n_head, n_layer, block_size):
        self.block_size = block_size
        self.vocab_size = vocab_size
        self.n_embd = n_embd

        print("\n" + "="*60)
        print("CREATING MINI-GPT")
        print("="*60)

        self.token_emb = init_params((vocab_size, n_embd))
        print(f"Token embeddings: {vocab_size} x {n_embd}")

        self.pos_emb = init_params((block_size, n_embd))
        print(f"Position embeddings: {block_size} x {n_embd}")

        self.blocks = [
            TransformerBlock(n_embd, n_head, block_size, layer_id=i)
            for i in range(n_layer)
        ]
        print(f"{n_layer} transformer blocks")

        self.ln_f = LayerNorm(n_embd, "final")
        self.lm_head = init_params((n_embd, vocab_size))
        print(f"Output head: {n_embd} -> {vocab_size}")

        total = self._count_params()
        print(f"\nTotal Parameters: {total:,}")
        print("="*60 + "\n")

    def _count_params(self):
        total = self.token_emb.size + self.pos_emb.size + self.lm_head.size
        total += self.ln_f.gamma.size + self.ln_f.beta.size
        for block in self.blocks:
            for head in block.attn.heads:
                total += head.W_q.size + head.W_k.size + head.W_v.size
            total += block.attn.W_o.size
            total += block.ffn.W1.size + block.ffn.b1.size
            total += block.ffn.W2.size + block.ffn.b2.size
            total += block.ln1.gamma.size + block.ln1.beta.size
            total += block.ln2.gamma.size + block.ln2.beta.size
        return total

    def forward(self, idx):
        B, T = idx.shape
        self.cache_idx = idx
        x = self.token_emb[idx] + self.pos_emb[:T]
        for block in self.blocks:
            x = block.forward(x)
        x = self.ln_f.forward(x)
        self.cache_final_x = x
        logits = x @ self.lm_head
        return logits
    
    def backward(self, logits, targets, optimizer):
        B, T, V = logits.shape
        
        loss, probs = cross_entropy_loss(logits, targets)
        
        # Gradient of loss
        d_logits = probs.copy()
        batch_idx = np.arange(B)[:, None]
        time_idx = np.arange(T)[None, :]
        d_logits[batch_idx, time_idx, targets] -= 1
        d_logits /= (B * T)
        
        # Through output head
        d_x = d_logits @ self.lm_head.T
        
        final_x_flat = self.cache_final_x.reshape(-1, self.n_embd)
        d_logits_flat = d_logits.reshape(-1, V)
        d_lm_head = final_x_flat.T @ d_logits_flat
        self.lm_head = optimizer.step(self.lm_head, clip_grad(d_lm_head), "lm_head")
        
        # Through final layer norm
        d_x = self.ln_f.backward(d_x, optimizer)
        
        # Through transformer blocks (reverse)
        for block in reversed(self.blocks):
            d_x = block.backward(d_x, optimizer)
        
        # Update embeddings
        np.add.at(self.token_emb, self.cache_idx.ravel(), 
                  (-optimizer.lr * d_x).reshape(-1, self.n_embd))
        
        d_pos = np.sum(d_x, axis=0)
        self.pos_emb[:T] -= optimizer.lr * clip_grad(d_pos)
        
        return loss

    def generate(self, idx, max_new_tokens, temperature=1.0):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits = self.forward(idx_cond)
            logits = logits[:, -1, :] / temperature
            probs = softmax(logits, axis=-1)
            next_idx = np.array([[np.random.choice(self.vocab_size, p=probs[0])]])
            idx = np.concatenate([idx, next_idx], axis=1)
        return idx

# TRAINING

def train_gpt():
    print("  TRAINING MINI-GPT WITH ADAM OPTIMIZER")
    
    # Load Shakespeare
    try:
        with open('input.txt', 'r', encoding='utf-8') as f:
            text = f.read()
        print(f" Loaded Shakespeare: {len(text):,} characters")
    except FileNotFoundError:
        print("input.txt not found!")
        print("Download: curl -O https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt")
        return None, None
    
    tokenizer = CharTokenizer()
    tokenizer.fit(text)
    tokens = tokenizer.encode(text)
    print(f"Total tokens: {len(tokens):,}\n")

    # Hyperparameters
    BLOCK_SIZE = 64
    BATCH_SIZE = 32
    N_EMBD = 64
    N_HEAD = 4
    N_LAYER = 4
    MAX_ITERS =5000
    EVAL_INTERVAL = 500

    loader = DataLoader(tokens, BLOCK_SIZE, BATCH_SIZE)
    
    # model
    model = MiniGPT(
        vocab_size=tokenizer.vocab_size,
        n_embd=N_EMBD,
        n_head=N_HEAD,
        n_layer=N_LAYER,
        block_size=BLOCK_SIZE
    )

    # Adam optimizer
    optimizer = Adam(lr=3e-4)
    
    print(" Training with Adam optimizer...\n")
    losses = []

    for step in range(MAX_ITERS):
        X, Y = loader.get_batch()
        logits = model.forward(X)
        loss = model.backward(logits, Y, optimizer)
        losses.append(loss)

        if step % EVAL_INTERVAL == 0 or step == MAX_ITERS - 1:
            avg_loss = np.mean(losses[-EVAL_INTERVAL:]) if len(losses) >= EVAL_INTERVAL else np.mean(losses)
            print(f"Step {step:5d}/{MAX_ITERS} | Loss: {avg_loss:.4f}")

            prompt = "ROMEO:"
            try:
                context = np.array([tokenizer.encode(prompt)])
                generated = model.generate(context, max_new_tokens=100, temperature=0.8)
                sample = tokenizer.decode(generated[0].tolist())
                print(f"\n Sample:\n{sample[:200]}\n")
            except Exception as e:
                print(f"\n Sample: (error: {e})\n")
            print("-"*60)

    print("TRAINING COMPLETE!")
    print(f"\nFinal Loss: {losses[-1]:.4f}")
    print(f"Loss reduction: {losses[0]:.4f} → {losses[-1]:.4f}\n")

    prompts = ["ROMEO:", "JULIET:", "First Citizen:", "To be or not"]
    for prompt in prompts:
        try:
            context = np.array([tokenizer.encode(prompt)])
            generated = model.generate(context, max_new_tokens=200, temperature=0.7)
            output = tokenizer.decode(generated[0].tolist())
            print(f"'{prompt}' →")
            print(f"{output[:250]}\n")
            print("-"*40 + "\n")
        except Exception as e:
            print(f"'{prompt}' → (error: {e})\n")

    return model, tokenizer

# MAIN

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        train_gpt()
    else:
        print("\nUsage:")
        print("  python train.py train")
        print("\nMake sure input.txt exists!")