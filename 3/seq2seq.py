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
#     display_name: nlp
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Data Setup

# %%
import numpy as np
from transformers import AutoTokenizer
from datasets import load_from_disk

SEED = 17

dataset = load_from_disk("dataset/parallel_en_fr_corpus")
tokens_fr = AutoTokenizer.from_pretrained("dataset/tokenizer_fr")
tokens_en = AutoTokenizer.from_pretrained("dataset/tokenizer_en")

print(dataset)
print(tokens_en)
print(tokens_fr)

assert (tokens_fr.pad_token_id, tokens_fr.bos_token_id, tokens_fr.eos_token_id) == (tokens_en.pad_token_id, tokens_en.bos_token_id, tokens_en.eos_token_id), \
    f"Source and target vocab must have the same special tokens, but got {tokens_fr.pad_token_id, tokens_fr.bos_token_id, tokens_fr.eos_token_id} and {tokens_en.pad_token_id, tokens_en.bos_token_id, tokens_en.eos_token_id}"

SRC_VOCAB_SIZE = len(tokens_fr)
TARGET_VOCAB_SIZE = len(tokens_en)

assert SRC_VOCAB_SIZE == TARGET_VOCAB_SIZE, f"Source and target vocab sizes must be equal, but got {SRC_VOCAB_SIZE} and {TARGET_VOCAB_SIZE}"

MAX_LEN = 32 #baseline transformer config

def tokenize(batch):
    src = tokens_fr(batch["text_fr"], truncation=True, max_length=MAX_LEN)["input_ids"]
    tgt = tokens_en(batch["text_en"], truncation=True, max_length=MAX_LEN)["input_ids"]
    return {"src": src, "tgt": tgt}
