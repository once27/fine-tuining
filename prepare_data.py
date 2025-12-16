from datasets import load_dataset

dataset = load_dataset("tatsu-lab/alpaca", split="train")

dataset = dataset.select(range(3000))

def format_example(example):
    instruction = example["instruction"]
    input_text = example.get("input", "").strip()
    output = example["output"]

    if input_text:
        prompt = (
            f"### Instruction:\n{instruction}\n\n"
            f"### Input:\n{input_text}\n\n"
            f"### Response:\n{output}"
        )
    else:
        prompt = (
            f"### Instruction:\n{instruction}\n\n"
            f"### Response:\n{output}"
        )

    return {"text": prompt}

dataset = dataset.map(format_example, remove_columns=dataset.column_names)

dataset = dataset.train_test_split(test_size=0.1, seed=42)

train_data = dataset["train"]
val_data = dataset["test"]

print(f"Training samples: {len(train_data)}")
print(f"Validation samples: {len(val_data)}")

print("\nSample training example:\n")
print(train_data[0]["text"][:800])
