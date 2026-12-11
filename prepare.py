"""
Step 1: get the text, train the tokenizer, and turn the text into token ids.

  python prepare.py                                  # Tiny Shakespeare (1 MB, quick)
  python prepare.py --dataset tinystories            # TinyStories (22 MB, better English)
  python prepare.py --input my_text.txt --name mine  # any .txt file of your own

Writes to data/<name>/:
  input.txt       the raw text
  tokenizer.json  the trained BPE tokenizer
  train.bin       token ids for training (90%)
  val.bin         token ids held out to measure real progress (10%)
  meta.json       vocab size and a few stats
"""
import argparse
import json
import os
import time
import urllib.request

import numpy as np

from tokenizer import EOT, BPETokenizer

DATASETS = {
    # name: (url, default vocab size)
    "shakespeare": (
        "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
        1024,
    ),
    "tinystories": (
        "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt",
        4096,
    ),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=DATASETS, default="shakespeare")
    ap.add_argument("--input", help="path to your own .txt file (overrides --dataset)")
    ap.add_argument("--name", help="folder name under data/ (default: dataset or file name)")
    ap.add_argument("--vocab_size", type=int, help="tokenizer vocabulary size")
    ap.add_argument("--val_fraction", type=float, default=0.1)
    args = ap.parse_args()

    if args.input:
        name = args.name or os.path.splitext(os.path.basename(args.input))[0]
        vocab_size = args.vocab_size or 2048
    else:
        name = args.name or args.dataset
        vocab_size = args.vocab_size or DATASETS[args.dataset][1]

    out_dir = os.path.join("data", name)
    os.makedirs(out_dir, exist_ok=True)
    raw_path = os.path.join(out_dir, "input.txt")

    # 1. Get the text
    if args.input:
        with open(args.input, encoding="utf-8") as f:
            text = f.read()
        with open(raw_path, "w", encoding="utf-8") as f:
            f.write(text)
    else:
        if not os.path.exists(raw_path):
            url = DATASETS[args.dataset][0]
            print(f"Downloading {args.dataset} ...")
            urllib.request.urlretrieve(url, raw_path)
        with open(raw_path, encoding="utf-8") as f:
            text = f.read()
    print(f"Text: {len(text):,} characters")

    # 2. Train the tokenizer
    t0 = time.time()
    print(f"Training BPE tokenizer (target vocab {vocab_size}) ...")
    tok = BPETokenizer().train(text, vocab_size)
    tok.save(os.path.join(out_dir, "tokenizer.json"))
    print(f"  done in {time.time() - t0:.1f}s")

    # 3. Encode everything into token ids
    t0 = time.time()
    ids = tok.encode(text)
    assert tok.decode(ids) == text, "tokenizer round-trip failed"
    print(f"Encoded into {len(ids):,} tokens ({len(text) / len(ids):.2f} chars/token) in {time.time() - t0:.1f}s")

    sample = text[:80]
    pieces = [tok.decode([i]) for i in tok.encode(sample)]
    print("Example tokenization:", " | ".join(repr(p)[1:-1] for p in pieces[:25]))

    # 4. Split into train / validation and save as compact uint16 arrays
    ids = np.array(ids, dtype=np.uint16)
    split = int(len(ids) * (1 - args.val_fraction))
    ids[:split].tofile(os.path.join(out_dir, "train.bin"))
    ids[split:].tofile(os.path.join(out_dir, "val.bin"))

    meta = {
        "vocab_size": tok.vocab_size,
        "train_tokens": int(split),
        "val_tokens": int(len(ids) - split),
        # Prompt used when generating "from nothing": the document separator if
        # the data has one (TinyStories), otherwise a newline.
        "bos_text": EOT if EOT in text else "\n",
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved {meta['train_tokens']:,} train / {meta['val_tokens']:,} val tokens to {out_dir}/")


if __name__ == "__main__":
    main()
