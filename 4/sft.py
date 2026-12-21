# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Lab 4 · Part I — Teaching Qwen to write Python
# Convert with `python -m jupytext --to notebook lab4_part1.py`.
# In a fresh Colab T4 runtime, run the cells in order. Sign in to W&B when
# prompted. Download the final ZIP before ending the session.
# For a local CUDA environment, install the packages listed below with pip.

# %%
import subprocess
import sys

packages = [
    "transformers==4.56.2", "trl==0.23.1", "datasets==4.1.1",
    "peft==0.17.1", "accelerate==1.10.1", "bitsandbytes==0.47.0",
    "wandb>=0.21,<1",
]
in_colab = "google.colab" in sys.modules
if in_colab:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *packages])

# %% [markdown]
# ## Set up one reproducible experiment
# With one example per batch and four batches per update, 2,500 examples
# give 625 optimizer updates in one epoch.

# %%
import json
import shutil
from pathlib import Path

import torch

if not torch.cuda.is_available():
    raise RuntimeError("Select a GPU runtime in Colab or use CUDA-enabled PyTorch.")

import wandb
from datasets import Dataset, load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
from trl import SFTConfig, SFTTrainer

MODEL = "Qwen/Qwen2-1.5B-Instruct"
DATA = "flytech/python-codes-25k"
SEED = 42
COUNT = 2500
MAX_LENGTH = 1024
SYSTEM = "Write a clear, working Python solution to the user's request."
set_seed(SEED)
print(torch.cuda.get_device_name(0))
tokenizer = AutoTokenizer.from_pretrained(MODEL)
tokenizer.padding_side = "right"

# %% [markdown]
# ## Build prompt and completion pairs
# The dataset's instruction contains the request. Some input fields contain
# conversational introductions. Inspect a row before choosing what to include.
# Here we use the instruction and code output, skipping duplicate pairs and
# examples that would lose part of their answer at the token limit.

# %%
def make_prompt(request):
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": request},
    ]


def prepare_examples(rows, count):
    examples = []
    seen = set()
    for row in rows:
        request = (row["instruction"] or "").strip()
        answer = (row["output"] or "").strip()
        if not request or not answer or (request, answer) in seen:
            continue
        prompt = make_prompt(request)
        completion = [{"role": "assistant", "content": answer}]
        tokens = tokenizer.apply_chat_template(prompt + completion, tokenize=True)
        if len(tokens) > MAX_LENGTH:
            continue
        seen.add((request, answer))
        examples.append({"prompt": prompt, "completion": completion})
        if len(examples) == count:
            return Dataset.from_list(examples)
    raise ValueError(f"Only {len(examples)} usable examples for {count} requested.")


# %%
raw = load_dataset(DATA, split="train").shuffle(seed=SEED)
print(raw[0])
train_data = prepare_examples(raw, COUNT)
print(train_data[0])

# %% [markdown]
# ## Load Qwen in 4-bit NF4 and configure LoRA
# The base weights stay frozen. Rank 16 controls the size of each trainable
# adapter. FP16 keeps the computation compatible with a T4.

# %%
quantization = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, quantization_config=quantization, device_map={"": 0}, dtype=torch.float16
)
model.config.use_cache = False
lora = LoraConfig(
    task_type="CAUSAL_LM", r=16, lora_alpha=32, target_modules="all-linear",
    lora_dropout=0.05, bias="none",
)

# %% [markdown]
# ## Configure the trainer
# The learning rate warms up over the first 3% of updates and then decreases
# linearly. Completion-only loss uses the boundary between the two fields.

# %%
args = SFTConfig(
    output_dir="part1_checkpoints",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    num_train_epochs=1,
    learning_rate=2e-4,
    optim="paged_adamw_8bit",
    max_length=MAX_LENGTH,
    completion_only_loss=True,
    lr_scheduler_type="linear",
    warmup_ratio=0.03,
    fp16=True,
    bf16=False,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    logging_steps=10,
    logging_first_step=True,
    report_to="wandb",
    save_steps=125,
    save_total_limit=2,
    seed=SEED,
)
trainer = SFTTrainer(
    model=model, args=args, train_dataset=train_data,
    processing_class=tokenizer, peft_config=lora,
)
trainer.model.print_trainable_parameters()

# %% [markdown]
# ## Check exactly what gets scored
# The trainer uses -100 to exclude tokens from loss. The first printout
# includes the request. The second should start with the example answer.

# %%
batch = next(iter(trainer.get_train_dataloader()))
ids = batch["input_ids"][0]
labels = batch["labels"][0]
scored = labels != -100
print("Full conversation\n", tokenizer.decode(ids.tolist()))
print("Scored tokens\n", tokenizer.decode(labels[scored].tolist()))
assert scored.any() and (~scored).any()
assert torch.equal(ids[scored], labels[scored])

# Check the boundary against Qwen's own rendering for every training pair.
for pair, encoded in zip(train_data, trainer.train_dataset, strict=True):
    prefix = tokenizer.apply_chat_template(pair["prompt"], add_generation_prompt=True)
    boundary = len(prefix)
    mask = encoded["completion_mask"]
    assert encoded["input_ids"][:boundary] == prefix
    assert not any(mask[:boundary]) and len(mask) > boundary and all(mask[boundary:])
print(f"Verified answer-only masks for {len(train_data)} examples.")

# %% [markdown]
# ## Compare the same request before and after training
# Greedy decoding makes the comparison repeatable. Check whether the function
# returns [3, 1, 2] for [3, 1, 3, 2] and [] for an empty list.

# %%
question = "Write a Python function unique_in_order(items) that removes duplicates while preserving first occurrence order."


@torch.inference_mode()
def generate_answer(request):
    trainer.model.eval()
    prompt_ids = tokenizer.apply_chat_template(
        make_prompt(request), add_generation_prompt=True, return_tensors="pt"
    ).to(trainer.model.device)
    output = trainer.model.generate(
        input_ids=prompt_ids, attention_mask=torch.ones_like(prompt_ids),
        max_new_tokens=256, do_sample=False, pad_token_id=tokenizer.pad_token_id,
    )
    return tokenizer.decode(output[0, prompt_ids.shape[1]:], skip_special_tokens=True)


with trainer.model.disable_adapter():
    before = generate_answer(question)
print(before)

# %% [markdown]
# ## Train and save the adapter for Part II
# W&B records loss and learning rate. The ZIP includes the adapter, tokenizer,
# training history and comparison. Reload the adapter on the original Qwen model.

# %%
with wandb.init(project="nlp-lab4", name="qwen-sft", config={
    "base_model": MODEL, "dataset": DATA, "examples": COUNT, "rank": 16,
}) as run:
    result = trainer.train()
    folder = Path("part1_results") / run.id
    trainer.save_model(str(folder / "adapter"))
    tokenizer.save_pretrained(folder / "adapter")
    trainer.state.save_to_json(str(folder / "history.json"))
    print(result.metrics)

# %%
after = generate_answer(question)
print("Before training\n", before)
print("After training\n", after)
comparison = {"system": SYSTEM, "question": question, "before": before, "after": after}
(folder / "comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
archive = shutil.make_archive(str(folder), "zip", root_dir=folder)
print("Saved", archive)
if in_colab:
    from google.colab import files
    files.download(archive)
