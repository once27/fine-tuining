import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


#BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
BASE_MODEL = "Qwen/Qwen3-0.6B"


# 4-bit config (same as training)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.pad_token = tokenizer.eos_token

print("Loading base model...")
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True
)
model.eval() 


def ask(question):
    # This prompt format is from your training data, so keep it the same!
    prompt = f"### Instruction:\n{question}\n\n### Response:\n" 
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    outputs = model.generate(
        **inputs,
        max_new_tokens=256,
        temperature=0.7,
        top_p=0.9
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# Test prompts
print("\n--- Base Model Output ---")
print(ask("Explain recursion in simple terms."))
print(ask("Write a Python function to reverse a string."))