"""
Step 2: train the model.

  python train.py                          # train on data/shakespeare (run prepare.py first)
  python train.py --dataset tinystories    # train on data/tinystories
  python train.py --resume                 # continue from the last checkpoint

Every --eval_interval steps it measures the loss on held-out text, saves the
model to out/<dataset>/ckpt.pt if that loss improved, and prints a sample so
you can watch it learn. Stop any time with Ctrl+C; the best model is kept.
"""
import argparse
import contextlib
import json
import math
import os
import time
from dataclasses import asdict

import numpy as np
import torch

from model import GPT, GPTConfig
from tokenizer import BPETokenizer


def get_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="shakespeare", help="folder name under data/")
    ap.add_argument("--out_dir", help="where to save checkpoints (default: out/<dataset>)")
    ap.add_argument("--resume", action="store_true", help="continue from out_dir/ckpt.pt")
    # model size
    ap.add_argument("--n_layer", type=int, default=6)
    ap.add_argument("--n_head", type=int, default=6)
    ap.add_argument("--n_embd", type=int, default=384)
    ap.add_argument("--block_size", type=int, default=256, help="context length in tokens")
    ap.add_argument("--dropout", type=float, default=0.2)
    # training
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--grad_accum", type=int, default=1, help="micro-batches per optimizer step")
    ap.add_argument("--max_iters", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min_lr", type=float, default=1e-4)
    ap.add_argument("--warmup_iters", type=int, default=100)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--patience", type=int, default=3,
                    help="stop after this many evals without val improvement (0 = never stop early)")
    # logging
    ap.add_argument("--eval_interval", type=int, default=250)
    ap.add_argument("--eval_iters", type=int, default=50)
    ap.add_argument("--log_interval", type=int, default=25)
    ap.add_argument("--device", default="auto", help="auto, mps, cuda or cpu")
    ap.add_argument("--seed", type=int, default=1337)
    return ap.parse_args()


def pick_device(choice):
    if choice != "auto":
        return choice
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"  # Apple Silicon GPU
    return "cpu"


def lr_at(it, args):
    """Linear warmup, then cosine decay from lr down to min_lr."""
    if it < args.warmup_iters:
        return args.lr * (it + 1) / args.warmup_iters
    progress = min(1.0, (it - args.warmup_iters) / max(1, args.max_iters - args.warmup_iters))
    return args.min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (args.lr - args.min_lr)


def main():
    args = get_args()
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    data_dir = os.path.join("data", args.dataset)
    out_dir = args.out_dir or os.path.join("out", args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    ckpt_path = os.path.join(out_dir, "ckpt.pt")

    # ---------------------------------------------------------------- data
    if not os.path.exists(os.path.join(data_dir, "train.bin")):
        raise SystemExit(f"No data in {data_dir}/. Run: python prepare.py --dataset {args.dataset}")
    with open(os.path.join(data_dir, "meta.json")) as f:
        meta = json.load(f)
    tok = BPETokenizer.load(os.path.join(data_dir, "tokenizer.json"))
    data = {
        split: np.memmap(os.path.join(data_dir, f"{split}.bin"), dtype=np.uint16, mode="r")
        for split in ("train", "val")
    }

    def get_batch(split):
        """Random chunks of text. y is x shifted by one: the token that comes next."""
        d = data[split]
        ix = torch.randint(len(d) - args.block_size - 1, (args.batch_size,))
        x = torch.stack([torch.from_numpy(d[i : i + args.block_size].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(d[i + 1 : i + 1 + args.block_size].astype(np.int64)) for i in ix])
        return x.to(device), y.to(device)

    # --------------------------------------------------------------- model
    start_iter, best_val = 0, float("inf")
    evals_since_best = 0
    if args.resume:
        ckpt = torch.load(ckpt_path, map_location=device)
        cfg = GPTConfig(**ckpt["config"])
        model = GPT(cfg).to(device)
        model.load_state_dict(ckpt["model"])
        start_iter, best_val = ckpt["iter"] + 1, ckpt["best_val_loss"]
        print(f"Resumed from {ckpt_path} at step {start_iter} (best val loss {best_val:.3f})")
    else:
        cfg = GPTConfig(
            vocab_size=meta["vocab_size"], block_size=args.block_size, n_layer=args.n_layer,
            n_head=args.n_head, n_embd=args.n_embd, dropout=args.dropout,
        )
        model = GPT(cfg).to(device)

    # Weight decay on the big matrices only, not on norm gains.
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in params if p.dim() >= 2], "weight_decay": args.weight_decay},
            {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0},
        ],
        lr=args.lr, betas=(0.9, 0.95),
    )
    if args.resume and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])

    # bfloat16 mixed precision speeds things up on recent NVIDIA GPUs.
    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    autocast = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_amp
        else contextlib.nullcontext()
    )

    tokens_per_step = args.batch_size * args.block_size * args.grad_accum
    print(f"Device: {device} | parameters: {model.num_params() / 1e6:.2f}M | vocab: {cfg.vocab_size}")
    print(f"Train tokens: {len(data['train']):,} | tokens per step: {tokens_per_step:,} | "
          f"~{args.max_iters * tokens_per_step / len(data['train']):.1f} passes over the data")

    @torch.no_grad()
    def estimate_loss():
        model.eval()
        out = {}
        for split in ("train", "val"):
            losses = torch.zeros(args.eval_iters)
            for k in range(args.eval_iters):
                x, y = get_batch(split)
                with autocast:
                    _, loss = model(x, y)
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    def sample(n_tokens=120):
        model.eval()
        prompt = torch.tensor([tok.encode(meta["bos_text"])], device=device)
        ids = list(model.generate(prompt, n_tokens, temperature=0.8, top_k=50))
        model.train()
        return tok.decode(ids)

    def save(it):
        torch.save(
            {
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "config": asdict(cfg), "iter": it, "best_val_loss": best_val,
                "tokenizer": tok.to_dict(), "bos_text": meta["bos_text"], "dataset": args.dataset,
            },
            ckpt_path,
        )

    # ------------------------------------------------------------ training
    model.train()
    t_start = t_last = time.time()
    it = start_iter
    try:
        for it in range(start_iter, args.max_iters):
            lr = lr_at(it, args)
            for group in optimizer.param_groups:
                group["lr"] = lr

            if it % args.eval_interval == 0 or it == args.max_iters - 1:
                losses = estimate_loss()
                note = ""
                if losses["val"] < best_val:
                    best_val, evals_since_best = losses["val"], 0
                    save(it)
                    note = "  -> saved"
                else:
                    evals_since_best += 1
                print(f"\nstep {it}: train loss {losses['train']:.3f} | val loss {losses['val']:.3f}{note}")
                print("-" * 60 + "\n" + sample().strip() + "\n" + "-" * 60)
                if args.patience and evals_since_best >= args.patience:
                    print(f"Val loss hasn't improved for {args.patience} evals: the model is memorising "
                          "instead of learning. Stopping early.")
                    break

            # Forward, backward, update. Gradients are accumulated over micro-batches.
            for _ in range(args.grad_accum):
                x, y = get_batch("train")
                with autocast:
                    _, loss = model(x, y)
                (loss / args.grad_accum).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            if it % args.log_interval == 0 and it > start_iter:
                now = time.time()
                dt = (now - t_last) / args.log_interval
                t_last = now
                eta = (args.max_iters - it) * dt
                print(f"step {it:5d} | loss {loss.item():.3f} | lr {lr:.2e} | "
                      f"{dt * 1000:.0f} ms/step | {tokens_per_step / dt:,.0f} tok/s | ETA {eta / 60:.1f} min")
    except KeyboardInterrupt:
        print("\nStopped early.")

    print(f"\nDone in {(time.time() - t_start) / 60:.1f} min. Best val loss {best_val:.3f}, model in {ckpt_path}")
    print(f"Try it: python generate.py --dataset {args.dataset}")


if __name__ == "__main__":
    main()
