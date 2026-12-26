"""Load a local model or download pretrained weights on first use."""
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from .local_llm import LocalLLM


def load_local_llm(model_id='Qwen/Qwen3-0.6B', offline=False, quantize_4bit=False, adapter_path=None):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = torch.float16 if device == 'cuda' else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=offline)
    options = {'dtype': dtype, 'local_files_only': offline}
    if quantize_4bit:
        if device != 'cuda':
            raise RuntimeError('4-bit loading requires a compatible CUDA GPU')
        from transformers import BitsAndBytesConfig
        options.update(quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4',
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True),
            device_map='auto')
    model = AutoModelForCausalLM.from_pretrained(model_id, **options)
    if not quantize_4bit:
        model = model.to(device)
    if adapter_path is None:
        bundled = Path(__file__).resolve().parents[2] / 'adapters/qwen3-cpu-lora'
        adapter_path = bundled if (bundled / 'adapter_config.json').is_file() else None
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter_path), local_files_only=True)
    return LocalLLM(model, tokenizer)
