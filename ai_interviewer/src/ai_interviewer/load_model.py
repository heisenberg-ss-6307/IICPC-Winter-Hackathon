"""Load a local model or download pretrained weights on first use."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from .local_llm import LocalLLM


def load_local_llm(model_id='Qwen/Qwen3-0.6B', offline=False):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = torch.float16 if device == 'cuda' else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=offline)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=dtype, local_files_only=offline
    ).to(device)
    return LocalLLM(model, tokenizer)
