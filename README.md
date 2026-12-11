# A small LLM, built from scratch

A GPT-style language model written in about 800 lines of commented PyTorch: a BPE tokenizer, a transformer with the same building blocks as Llama, a training loop, and text generation. It trains on a MacBook's GPU in minutes.

The design matches ChatGPT, Claude and Llama. The difference is scale: this model has about 11 million parameters and trains on a few million tokens, while those have hundreds of billions of parameters trained on trillions of tokens.

## Quick start

```bash
source .venv/bin/activate        # PyTorch is installed in this virtual environment

python prepare.py                # 1. download text, train the tokenizer      (~1 second)
python train.py                  # 2. train the model                         (~8 min on an M1 Pro)
python generate.py               # 3. generate text
```

More ways to generate:

```bash
python generate.py --prompt "ROMEO:" --tokens 400
python generate.py --interactive                  # type prompts in a loop
python generate.py --temperature 1.1 --samples 3  # more varied output
```

## Datasets

| Dataset | Size | What the model learns | Commands |
|---|---|---|---|
| Tiny Shakespeare | 1 MB, 0.46M tokens | Shakespeare-flavoured plays (often nonsense, but in the right style) | `python prepare.py` then `python train.py` |
| TinyStories | 22 MB, 5.6M tokens | Simple, mostly coherent children's stories | `python prepare.py --dataset tinystories` then `python train.py --dataset tinystories --dropout 0.1 --max_iters 5000` (~45 min) |
| Your own text | any `.txt` | Whatever is in it | `python prepare.py --input notes.txt --name notes` then `python train.py --dataset notes` |

For your own text, aim for at least 1 MB. Less than that and the model memorises it instead of learning patterns.

## How it works

**1. Tokenizer** ([tokenizer.py](tokenizer.py)). Models work with numbers, not text. Byte-pair encoding (BPE) starts from the 256 byte values and repeatedly merges the most common adjacent pair into a new token: `t`+`h` becomes `th`, then `th`+`e` becomes `the`, and so on until the vocabulary reaches the target size. Common words end up as one token and rare words split into pieces. Because it starts from bytes, any text can be encoded, including emoji.

**2. Data** ([prepare.py](prepare.py)). The whole text is converted to token ids and split 90/10. The model trains on the 90%. The 10% is never trained on and measures whether the model is learning general patterns or just memorising.

**3. Model** ([model.py](model.py)). Each token becomes a vector, and the vectors pass through a stack of transformer blocks:

- **Attention** lets each token gather information from the tokens before it. It is *causal*: a token can never see the future, which is what makes next-token prediction a real task.
- **RoPE** (rotary position embeddings) tells attention how far apart two tokens are.
- **SwiGLU** is the feed-forward layer, where most of the parameters and most of the "knowledge" live.
- **RMSNorm** keeps the numbers at a stable size so training doesn't blow up.

At the end, the model outputs a score for every token in the vocabulary: its guess for what comes next.

**4. Training** ([train.py](train.py)). The script takes random 256-token chunks of text and asks the model to predict each next token. The loss (cross-entropy) measures how wrong it was, backpropagation works out how to adjust every weight to be slightly less wrong, and the AdamW optimizer makes the adjustment. That repeats thousands of times.

- A **loss** around 6.9 means random guessing among 1,024 tokens. Lower is better.
- When **val loss stops falling while train loss keeps dropping**, the model has started memorising. Only the checkpoint with the best val loss is kept, and training stops on its own after 3 checks without improvement (`--patience`).

**5. Generation** ([generate.py](generate.py)). The model predicts the next token, one is sampled, it is appended, and the loop repeats. Three settings control the sampling:

- `--temperature`: lower (0.5) is safer and more repetitive; higher (1.2) is more creative and more chaotic.
- `--top_k` and `--top_p`: ignore unlikely tokens so the output doesn't derail.

## Model size

The defaults are 6 layers, 6 heads, width 384, about 11M parameters, which train at roughly 17k tokens/s on an M1 Pro. Bigger is better only with enough data:

```bash
python train.py --dataset tinystories --n_layer 8 --n_head 8 --n_embd 512 --dropout 0.1 --max_iters 8000
```

This model is about 28M parameters and takes roughly 3x longer per step. On an NVIDIA GPU the same scripts run unchanged, and `train.py` turns on bfloat16 automatically.

## Next steps

- **Train on more data.** The full TinyStories train set (2 GB), or [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) for general web text. Data matters more than anything else.
- **Make it a chatbot.** This is a *base model*: it continues text, it doesn't answer questions. Chat models get a second training stage (supervised fine-tuning) on question/answer conversations.
- **Faster generation.** Add a KV cache, so each new token doesn't re-run attention over the whole prompt.
- **Something useful today.** Training from scratch teaches how LLMs work, but a model you'd actually use needs far more compute. For real tasks, fine-tune an existing open model (for example with LoRA) or call a hosted model's API.
