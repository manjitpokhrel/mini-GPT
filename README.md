A fully functional GPT (Generative Pre-trained Transformer) built entirely from scratch using only NumPy, just pure math and Python.

Trained on Shakespeare’s complete works to generate Shakespeare-like dialogue.

What This Project Does:

This is a complete transformer-based language model implemented from the ground up to understand GPT at a fundamental level.

Everything is built manually:

Tokenization
Embeddings and positional encoding
Multi-head self-attention
Feed-forward networks
Layer normalization
Residual connections
Cross-entropy loss
Full backpropagation
Adam optimizer
Autoregressive text generation

Goal: Understand GPT by building it.

Specifications
Component	Value
Parameters	211,456
Embedding dim	64
Attention heads	4
Transformer layers	4
FFN hidden dim	256
Context window	64 tokens
Vocabulary	65 characters
Training data	Shakespeare (1.1M characters)
Final loss	1.64

Training Results
Dataset: Shakespeare (1.1M characters)

Step 0/5000    | Loss: 4.21 | Output: "ROMEO:mDi,zQF?BC::"
Step 1000/5000 | Loss: 2.40 | Output: "ROMEO: What the of is..."
Step 3000/5000 | Loss: 1.80 | Output: "ROMEO: What is the matter..."
Step 5000/5000 | Loss: 1.64 | Output: "ROMEO: O cousins you the good..."

Quick Start
1. Clone the Repository
git clone https://github.com/manjitpokhrel/mini-gpt.git
cd mini-gpt
2. Install Dependencies
pip install numpy
3. Download Dataset
python download_data.py
4. Train the Model
python train.py train
5. Watch It Learn
Loaded Shakespeare: 1,115,394 characters
Vocabulary size: 65 characters
Total parameters: 211,456

Step     0/5000 | Loss: 4.21
Sample: ROMEO:xK$Wj&...

Step  2500/5000 | Loss: 1.90
Sample: ROMEO: What is the matter...

Step  5000/5000 | Loss: 1.64
Sample: ROMEO: O cousins you the good made...

Training complete
Architecture Overview
Input tokens (65 vocabulary)
        ↓
Token embeddings (65 × 64)
        ↓
Positional embeddings (64 × 64)
        ↓
Transformer block × 4
        ├─ Layer normalization
        ├─ Multi-head attention (4 heads × 16 dims)
        ├─ Residual connection
        ├─ Layer normalization
        ├─ Feed-forward network (64 → 256 → 64)
        └─ Residual connection
        ↓
Final layer normalization
        ↓
Output head (64 → 65)
        ↓
Softmax → next token prediction


Customization
Train on your own data

text = "your custom text here " * 100
Scale the model
N_EMBD = 128
N_HEAD = 8
N_LAYER = 6
BLOCK_SIZE = 128
Train longer
MAX_ITERS = 10000


License

MIT License - use it freely.

Acknowledgments

Inspired by:

Andrej Karpathy’s nanoGPT
Attention Is All You Need

Built from scratch to prioritize understanding over abstraction.