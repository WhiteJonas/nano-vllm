"""Generate a seeded synthetic Qwen3 checkpoint for framework prefix and TP checks."""
from pathlib import Path
import argparse
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM, AutoTokenizer

p=argparse.ArgumentParser()
p.add_argument("--out",required=True)
p.add_argument("--tokenizer",required=True)
args=p.parse_args()
tok=AutoTokenizer.from_pretrained(args.tokenizer)
cfg=Qwen3Config(vocab_size=len(tok),hidden_size=128,intermediate_size=256,
               num_hidden_layers=4,num_attention_heads=4,num_key_value_heads=4,
               head_dim=32,max_position_embeddings=8192,tie_word_embeddings=False)
torch.manual_seed(0)
model=Qwen3ForCausalLM(cfg).to(torch.bfloat16).eval()
model.save_pretrained(args.out)
tok.save_pretrained(args.out)
Path(args.out,"FIXTURE.txt").write_text("Seed=0; synthetic random weights. Structural checks only; no real model performance claims.\n")
print("SYNTHETIC_FIXTURE",args.out)
