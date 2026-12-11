"""
Step 3: generate text with your trained model.

  python generate.py                                   # sample from data/shakespeare's model
  python generate.py --prompt "ROMEO:" --tokens 300
  python generate.py --dataset tinystories --prompt "Once upon a time"
  python generate.py --interactive                     # type prompts in a loop
"""
import argparse
import os
import sys

import torch

from model import GPT, GPTConfig
from tokenizer import BPETokenizer
from train import pick_device


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="shakespeare")
    ap.add_argument("--ckpt", help="checkpoint path (default: out/<dataset>/ckpt.pt)")
    ap.add_argument("--prompt", default="", help="text to continue (default: start from scratch)")
    ap.add_argument("--tokens", type=int, default=300, help="how many tokens to generate")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int)
    args = ap.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
    device = pick_device(args.device)
    ckpt_path = args.ckpt or os.path.join("out", args.dataset, "ckpt.pt")
    if not os.path.exists(ckpt_path):
        raise SystemExit(f"No model at {ckpt_path}. Train one first: python train.py --dataset {args.dataset}")

    ckpt = torch.load(ckpt_path, map_location=device)
    model = GPT(GPTConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    tok = BPETokenizer.from_dict(ckpt["tokenizer"])
    eot = tok.special.get("<|endoftext|>")
    print(f"Loaded {ckpt_path} ({model.num_params() / 1e6:.1f}M params, "
          f"step {ckpt['iter']}, val loss {ckpt['best_val_loss']:.3f})", file=sys.stderr)

    def run(prompt):
        start = prompt or ckpt["bos_text"]
        idx = torch.tensor([tok.encode(start)], device=device)
        decode = tok.stream_decoder()
        if prompt:
            print(prompt, end="", flush=True)
        for token in model.generate(idx, args.tokens, args.temperature, args.top_k, args.top_p, stop_token=eot):
            if token == eot:
                break
            print(decode(token), end="", flush=True)
        print()

    if args.interactive:
        print("Type a prompt and press Enter (Ctrl+C to quit).", file=sys.stderr)
        try:
            while True:
                prompt = input("\n> ")
                print()
                run(prompt)
        except (KeyboardInterrupt, EOFError):
            print()
    else:
        for i in range(args.samples):
            if i:
                print("\n" + "-" * 60)
            run(args.prompt)


if __name__ == "__main__":
    main()
