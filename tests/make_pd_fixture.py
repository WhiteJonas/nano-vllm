"""Generate a tiny random dense-Qwen3 checkpoint for eight-process CPU testing."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast
from nanovllm.models.qwen3 import Qwen3ForCausalLM


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=False)
    config = dict(model_type='qwen3', vocab_size=64, hidden_size=32, head_dim=4,
                  num_attention_heads=8, num_key_value_heads=4, num_hidden_layers=2,
                  intermediate_size=64, max_position_embeddings=128, rope_theta=10000,
                  rms_norm_eps=1e-6, tie_word_embeddings=False, eos_token_id=2,
                  attention_bias=False, hidden_act='silu', use_cache=True)
    (out / 'config.json').write_text(json.dumps(config))
    torch.manual_seed(231)
    model = Qwen3ForCausalLM(SimpleNamespace(**config))
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(0, 0.2)
    state = {}
    for key, value in model.state_dict().items():
        if 'qkv_proj' in key:
            for name, shard in zip(['q_proj', 'k_proj', 'v_proj'], value.split([32, 16, 16])):
                state[key.replace('qkv_proj', name)] = shard.clone()
        elif 'gate_up_proj' in key:
            for name, shard in zip(['gate_proj', 'up_proj'], value.chunk(2)):
                state[key.replace('gate_up_proj', name)] = shard.clone()
        else:
            state[key] = value.contiguous()
    save_file(state, str(out / 'model.safetensors'))
    vocab = {f't{i}': i for i in range(64)}
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(vocab, unk_token='t0')),
                                       unk_token='t0', bos_token='t1', eos_token='t2', pad_token='t0')
    tokenizer.save_pretrained(out)
    cases = [dict(id=f'tiny-{i}', prompt_token_ids=[3 + (j + i) % 50 for j in range(n)])
             for i, n in enumerate([7, 12, 5, 9, 13])]
    (out / 'cases.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in cases))


if __name__ == '__main__':
    main()
