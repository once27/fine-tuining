import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

#MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_NAME = "Qwen/Qwen3-0.6B"


bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,                     # REQUIRED for 4GB VRAM
    bnb_4bit_quant_type="nf4",             
    bnb_4bit_compute_dtype=torch.float16,  
    bnb_4bit_use_double_quant=True
)

print("Loading model...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

print("✅ Model loaded successfully")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"VRAM used: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
