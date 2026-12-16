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

MAX_LEN = 32 #baseline transformer config

def tokenize(batch):
    src = tokens_fr(batch["text_fr"], truncation=True, max_length=MAX_LEN)["input_ids"]
    tgt = tokens_en(batch["text_en"], truncation=True, max_length=MAX_LEN)["input_ids"]
    return {"src": src, "tgt": tgt}

dataset = dataset.map(tokenize, batched=True)
print(dataset["train"][0])

# %% [markdown]
# # Build Tensors

# %%
import torch
from torch.nn.utils.rnn import pad_sequence

def collate_fn(batch):
    src = pad_sequence(
        [torch.tensor(x["src"]) for x in batch],
        batch_first=True,
        padding_value=tokens_fr.pad_token_id
    )

    tgt = pad_sequence(
        [torch.tensor(x["tgt"]) for x in batch],
        batch_first=True,
        padding_value=tokens_en.pad_token_id
    )

    src_lengths = (src != tokens_fr.pad_token_id).sum(dim=1)

    return {
        "src": src,
        "tgt": tgt,
        "src_lengths": src_lengths
    }

from torch.utils.data import DataLoader

BATCH_SIZE = 32
train_loader = DataLoader(dataset["train"], batch_size=BATCH_SIZE, shuffle=True, generator=torch.Generator().manual_seed(SEED), collate_fn=collate_fn)
val_loader = DataLoader(dataset["validation"], batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
test_loader = DataLoader(dataset["test"], batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

print (f"Train batches: {len(train_loader)}, Validation batches: {len(val_loader)}, Test batches: {len(test_loader)}")

# %% [markdown]
# # Part 1: Transformer

# %%
import math
import time
import torch.nn as nn

PAD = tokens_en.pad_token_id
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# baseline config from the assignment
config = dict(hidden_size=32, intermediate_size=32 * 4, num_heads=4,
              num_encoder_layers=3, num_decoder_layers=3, max_len=MAX_LEN, dropout=0.1)
LR = 1e-3
EPOCHS = 10


class Embedding(nn.Module):
    """token embedding + learned positional embedding (no dropout here, per the assignment)"""
    def __init__(self, vocab_size, d, max_len):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d)
        self.pos = nn.Embedding(max_len, d)

    def forward(self, ids):                                   # ids: (B, n)
        positions = torch.arange(ids.size(1), device=ids.device)
        return self.tok(ids) + self.pos(positions)            # (B, n, d), pos broadcasts over B


class MultiHeadAttention(nn.Module):
    def __init__(self, d, num_heads):
        super().__init__()
        assert d % num_heads == 0
        self.h, self.d_k = num_heads, d // num_heads
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)

    def split_heads(self, x):                                 # (B, n, d) -> (B, h, n, d_k)
        B, n, _ = x.shape
        return x.view(B, n, self.h, self.d_k).transpose(1, 2)

    def forward(self, query, key_value, mask):
        # mask: bool, broadcastable to (B, h, n_q, n_k), True = allowed to attend
        q = self.split_heads(self.q(query))
        k = self.split_heads(self.k(key_value))
        v = self.split_heads(self.v(key_value))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_k)   # (B, h, n_q, n_k)
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = scores.softmax(dim=-1)                          # no dropout on attention weights
        self.attn_weights = weights.detach()                      # kept for plotting
        out = weights @ v                                         # (B, h, n_q, d_k)
        B, _, n_q, _ = out.shape
        out = out.transpose(1, 2).reshape(B, n_q, -1)             # concat heads -> (B, n_q, d)
        return self.o(out)


class FeedForward(nn.Module):
    def __init__(self, d, d_ff):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, d_ff), nn.ReLU(), nn.Linear(d_ff, d))

    def forward(self, x):
        return self.net(x)


class EncoderLayer(nn.Module):
    def __init__(self, d, num_heads, d_ff, dropout, attn_cls=MultiHeadAttention):
        super().__init__()
        self.self_attn = attn_cls(d, num_heads)
        self.ff = FeedForward(d, d_ff)
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, src_mask):
        # post-norm "Add & Norm", as in the paper's figure
        x = self.norm1(x + self.drop(self.self_attn(x, x, src_mask)))
        return self.norm2(x + self.drop(self.ff(x)))


class DecoderLayer(nn.Module):
    def __init__(self, d, num_heads, d_ff, dropout, attn_cls=MultiHeadAttention):
        super().__init__()
        self.self_attn = attn_cls(d, num_heads)
        self.cross_attn = attn_cls(d, num_heads)
        self.ff = FeedForward(d, d_ff)
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.norm3 = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, y, memory, tgt_mask, src_mask):
        y = self.norm1(y + self.drop(self.self_attn(y, y, tgt_mask)))           # masked self-attention
        y = self.norm2(y + self.drop(self.cross_attn(y, memory, src_mask)))     # queries from decoder, keys/values from encoder
        return self.norm3(y + self.drop(self.ff(y)))


class Transformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, hidden_size, intermediate_size, num_heads,
                 num_encoder_layers, num_decoder_layers, max_len, dropout, attn_cls=MultiHeadAttention):
        super().__init__()
        self.src_emb = Embedding(src_vocab_size, hidden_size, max_len)
        self.tgt_emb = Embedding(tgt_vocab_size, hidden_size, max_len)
        self.encoder = nn.ModuleList([EncoderLayer(hidden_size, num_heads, intermediate_size, dropout, attn_cls)
                                      for _ in range(num_encoder_layers)])
        self.decoder = nn.ModuleList([DecoderLayer(hidden_size, num_heads, intermediate_size, dropout, attn_cls)
                                      for _ in range(num_decoder_layers)])
        self.out = nn.Linear(hidden_size, tgt_vocab_size, bias=False)
        self.out.weight = self.tgt_emb.tok.weight              # weight tying: same (V_d, d) matrix

    def encode(self, src):                                     # src: (B, S)
        src_mask = (src != PAD)[:, None, None, :]              # (B, 1, 1, S): hide padded keys
        x = self.src_emb(src)
        for layer in self.encoder:
            x = layer(x, src_mask)
        return x, src_mask

    def decode(self, tgt_in, memory, src_mask):                # tgt_in: (B, T)
        T = tgt_in.size(1)
        causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=tgt_in.device))  # (T, T)
        tgt_mask = (tgt_in != PAD)[:, None, None, :] & causal  # (B, 1, T, T): no future, no padding
        y = self.tgt_emb(tgt_in)
        for layer in self.decoder:
            y = layer(y, memory, tgt_mask, src_mask)
        return self.out(y)                                     # (B, T, V_d) logits

    def forward(self, src, tgt_in):
        memory, src_mask = self.encode(src)
        return self.decode(tgt_in, memory, src_mask)


# %%
# sanity checks: output shape, and the causal mask really hides the future
_m = Transformer(SRC_VOCAB_SIZE, TARGET_VOCAB_SIZE, **config).eval()
_batch = collate_fn([dataset["train"][i] for i in range(4)])
_src, _tgt = _batch["src"], _batch["tgt"]
_logits = _m(_src, _tgt)
assert _logits.shape == (*_tgt.shape, TARGET_VOCAB_SIZE)
_tgt2 = _tgt.clone()
_tgt2[:, -1] = 5                                               # change only the last token
assert torch.allclose(_m(_src, _tgt2)[:, :-1], _logits[:, :-1], atol=1e-6)
del _m, _batch, _src, _tgt, _tgt2, _logits

# %% [markdown]
# ## Training

# %%
loss_fn = nn.CrossEntropyLoss(ignore_index=PAD)               # padded target positions don't count


def run_epoch(model, loader, optimizer=None):
    """one pass over loader; trains if an optimizer is given. Returns mean loss per (non-pad) token."""
    training = optimizer is not None
    model.train(training)
    total_loss, total_tokens = 0.0, 0
    with torch.set_grad_enabled(training):
        for batch in loader:
            src, tgt = batch["src"].to(DEVICE), batch["tgt"].to(DEVICE)
            tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]          # teacher forcing: predict the next token
            logits = model(src, tgt_in)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            n_tokens = (tgt_out != PAD).sum().item()
            total_loss += loss.item() * n_tokens
            total_tokens += n_tokens
    return total_loss / total_tokens


def train(model, epochs=EPOCHS, lr=LR):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    epoch_times = []
    for epoch in range(1, epochs + 1):
        start = time.time()
        train_loss = run_epoch(model, train_loader, optimizer)
        epoch_times.append(time.time() - start)               # .item() per batch already syncs the GPU
        val_loss = run_epoch(model, val_loader)
        print(f"epoch {epoch:2d} | train loss {train_loss:.3f} | val loss {val_loss:.3f} "
              f"| val ppl {math.exp(val_loss):.1f} | {epoch_times[-1]:.1f}s")
    return epoch_times


# %%
torch.manual_seed(SEED)
transformer = Transformer(SRC_VOCAB_SIZE, TARGET_VOCAB_SIZE, **config).to(DEVICE)
print(f"parameters: {sum(p.numel() for p in transformer.parameters()):,}")   # tied weight counted once
transformer_times = train(transformer)
print(f"total {sum(transformer_times):.1f}s, avg epoch {sum(transformer_times) / len(transformer_times):.1f}s")

# %% [markdown]
# ## Checkpoints

# %%
import os

os.makedirs("checkpoints", exist_ok=True)


def save_checkpoint(model, path, config):
    torch.save({"model": model.state_dict(), "config": config}, path)


def load_checkpoint(model, path):
    """loads weights into an already-built model of the same architecture"""
    model.load_state_dict(torch.load(path, map_location=DEVICE)["model"])
    return model.eval()


save_checkpoint(transformer, "checkpoints/transformer.pt", config)

# %% [markdown]
# ## Beam search + BLEU

# %%
import sacrebleu

BOS, EOS = tokens_en.bos_token_id, tokens_en.eos_token_id


@torch.no_grad()
def beam_search(model, src_ids, beam_size=5, max_len=MAX_LEN):
    """translates one sentence (list of source ids). Returns the best list of target ids."""
    model.eval()
    src = torch.tensor([src_ids], device=DEVICE)
    memory, src_mask = model.encode(src)                     # encode once, reuse every step
    beams = [([BOS], 0.0)]                                   # (tokens, total log-prob)
    finished = []
    for _ in range(max_len - 1):                             # decoder input may not exceed max_len positions
        k = len(beams)
        tgt_in = torch.tensor([tokens for tokens, _ in beams], device=DEVICE)       # (k, t): all beams same length
        logits = model.decode(tgt_in, memory.expand(k, -1, -1), src_mask.expand(k, -1, -1, -1))
        log_probs = logits[:, -1].log_softmax(dim=-1)        # next-token log-probs, (k, V)
        scores = torch.tensor([score for _, score in beams], device=DEVICE)[:, None] + log_probs
        V = log_probs.size(-1)
        top_scores, top_idx = scores.view(-1).topk(beam_size)  # best k extensions across all beams
        new_beams = []
        for score, idx in zip(top_scores.tolist(), top_idx.tolist()):
            tokens = beams[idx // V][0] + [idx % V]            # idx // V = which beam, idx % V = which token
            (finished if idx % V == EOS else new_beams).append((tokens, score))
        beams = new_beams
        if not beams or len(finished) >= beam_size:
            break
    finished += beams                                        # beams that hit max_len without EOS
    # length normalisation: otherwise short outputs win because every token adds a negative log-prob
    best_tokens, _ = max(finished, key=lambda b: b[1] / len(b[0]))
    return best_tokens


def detokenize(ids):
    # the provided tokenizer.json has no decoder, so decode() leaves the "▁" word markers in
    return tokens_en.decode(ids, skip_special_tokens=True).replace(" ", "").replace("▁", " ").strip()


assert detokenize(tokens_en("i m trustworthy .")["input_ids"]) == "i m trustworthy ."


def translate(model, sentence, beam_size=5):
    src_ids = tokens_fr(sentence, truncation=True, max_length=MAX_LEN)["input_ids"]
    return detokenize(beam_search(model, src_ids, beam_size))


def bleu(model, split="test", beam_size=5):
    hyps = [detokenize(beam_search(model, ex["src"], beam_size)) for ex in dataset[split]]
    return sacrebleu.corpus_bleu(hyps, [list(dataset[split]["text_en"])]).score


# %%
# beam size 1 must equal greedy decoding: argmax at every step
_src_ids = dataset["test"][0]["src"]
_greedy = [BOS]
with torch.no_grad():
    _memory, _src_mask = transformer.encode(torch.tensor([_src_ids], device=DEVICE))
    while _greedy[-1] != EOS and len(_greedy) < MAX_LEN:
        _logits = transformer.decode(torch.tensor([_greedy], device=DEVICE), _memory, _src_mask)
        _greedy.append(_logits[0, -1].argmax().item())
assert beam_search(transformer, _src_ids, beam_size=1) == _greedy

for ex in dataset["test"].select(range(5)):
    print(f"fr  : {ex['text_fr']}\nref : {ex['text_en']}\nhyp : {translate(transformer, ex['text_fr'])}\n")

transformer_bleu = bleu(transformer)
print(f"Transformer test BLEU (beam 5): {transformer_bleu:.2f}")

# reloading the checkpoint must give the same BLEU
_reloaded = load_checkpoint(Transformer(SRC_VOCAB_SIZE, TARGET_VOCAB_SIZE, **config).to(DEVICE),
                            "checkpoints/transformer.pt")
assert bleu(_reloaded) == transformer_bleu

# %% [markdown]
# ## Attention plots

# %%
import matplotlib.pyplot as plt


def plot_cross_attention(model, sentence, layer=-1, beam_size=5):
    """translates the sentence, then shows every head of one decoder layer's cross-attention"""
    src_ids = tokens_fr(sentence, truncation=True, max_length=MAX_LEN)["input_ids"]
    out_ids = beam_search(model, src_ids, beam_size)
    # Only materialize linear attention weights for the selected plot.
    attention = model.decoder[layer].cross_attn
    attention.record_weights = True
    with torch.no_grad():
        model(torch.tensor([src_ids], device=DEVICE), torch.tensor([out_ids[:-1]], device=DEVICE))
    attention.record_weights = False
    weights = attention.attn_weights[0].cpu()   # (h, T, S)
    src_tokens = tokens_fr.convert_ids_to_tokens(src_ids)
    out_tokens = tokens_en.convert_ids_to_tokens(out_ids[1:])         # what each decoder row predicted
    fig, axes = plt.subplots(1, weights.size(0), figsize=(4 * weights.size(0), 4))
    for head, ax in enumerate(axes):
        ax.imshow(weights[head], cmap="viridis")
        ax.set_xticks(range(len(src_tokens)), src_tokens, rotation=90)
        ax.set_yticks(range(len(out_tokens)), out_tokens)
        ax.set_title(f"head {head}")
    fig.suptitle(f"cross-attention, decoder layer {layer}")
    plt.tight_layout()
    plt.show()


for ex in dataset["test"].select(range(2)):
    plot_cross_attention(transformer, ex["text_fr"])

# %% [markdown]
# ## Hyperparameter experiments
# Each run changes one setting from the baseline. Runs are compared on **validation** BLEU,
# so the test set is only used once, for the final model.

# %%
import pandas as pd

experiments = {
    "baseline":    {},
    "hidden 64":   dict(hidden_size=64, intermediate_size=64 * 4),
    "hidden 128":  dict(hidden_size=128, intermediate_size=128 * 4),
    "heads 2":     dict(num_heads=2),
    "heads 8":     dict(num_heads=8),
    "layers 2+2":  dict(num_encoder_layers=2, num_decoder_layers=2),
    "layers 4+4":  dict(num_encoder_layers=4, num_decoder_layers=4),
    "dropout 0.0": dict(dropout=0.0),
    "dropout 0.3": dict(dropout=0.3),
    "lr 5e-4":     dict(lr=5e-4),
    "lr 3e-3":     dict(lr=3e-3),
    "epochs 20":   dict(epochs=20),
}


def run_experiment(name, changes):
    changes = dict(changes)
    lr, epochs = changes.pop("lr", LR), changes.pop("epochs", EPOCHS)   # training settings, not model settings
    torch.manual_seed(SEED)                                   # same initial weights...
    train_loader.generator.manual_seed(SEED)                  # ...and same batch order for every run
    model = Transformer(SRC_VOCAB_SIZE, TARGET_VOCAB_SIZE, **{**config, **changes}).to(DEVICE)
    print(f"--- {name}")
    times = train(model, epochs=epochs, lr=lr)
    return model, dict(name=name, params=sum(p.numel() for p in model.parameters()),
                       val_loss=round(run_epoch(model, val_loader), 3),
                       val_bleu=round(bleu(model, "validation"), 2),
                       total_train_s=sum(times), avg_epoch_s=sum(times) / len(times))
    
results = pd.DataFrame([run_experiment(name, changes)[1] for name, changes in experiments.items()])
print(results.sort_values("val_bleu", ascending=False).to_string(index=False))



# %% [markdown]
# Round 2: width (hidden size) was by far the biggest win, and lr / epochs also helped,
# so combine them on top of hidden 128 and check whether the trend continues at 256.

# %%
H128 = dict(hidden_size=128, intermediate_size=128 * 4)
round2 = {
    "h128 + lr 3e-3":              dict(H128, lr=3e-3),
    "h128 + 20 epochs":            dict(H128, epochs=20),
    "h128 + 20 epochs + drop 0.3": dict(H128, epochs=20, dropout=0.3),
    "hidden 256":                  dict(hidden_size=256, intermediate_size=256 * 4),
}
results2 = pd.DataFrame([run_experiment(name, changes)[1] for name, changes in round2.items()])
print(results2.sort_values("val_bleu", ascending=False).to_string(index=False))

# %% [markdown]
# ## Final configuration
# Validation BLEU from the runs above (our machine; small run-to-run noise on GPU):
#
# | change from baseline | val BLEU | why |
# |---|---|---|
# | baseline (d=32) | 20.7 | too small: val loss still falling at epoch 10 |
# | hidden 128 | 43.1 | biggest single gain, the baseline is capacity-limited |
# | hidden 256 | 41.9 | no gain over 128, 3x the parameters |
# | heads 2 / 8, layers 2+2 / 4+4 | 18.5 to 19.7 | little effect at d=32 |
# | dropout 0.3 (d=32) | 16.4 | hurts a model that is already underfitting |
# | lr 5e-4 / 3e-3 (d=32) | 12.9 / 34.0 | 5e-4 is too slow for 10 epochs |
# | hidden 128 + lr 3e-3 | 1.2 | diverged: post-norm with no warmup is unstable at high lr |
# | hidden 128 + 20 epochs | 49.2 | overfits: train loss 0.30 vs val loss 2.03 |
# | **hidden 128 + 20 epochs + dropout 0.3** | **52.6** | dropout fixes the overfitting, chosen |
#
# Kept from the baseline: 4 heads, 3+3 layers, lr 1e-3, batch 32, max length 32 (longer than every sentence).
# Part 2 uses this same configuration so the comparison is fair.

# %%
FINAL_CHANGES = dict(H128, dropout=0.3)
FINAL_EPOCHS = 20
final_config = {**config, **FINAL_CHANGES}

transformer_final, final_row = run_experiment("final", dict(FINAL_CHANGES, epochs=FINAL_EPOCHS))
save_checkpoint(transformer_final, "checkpoints/transformer_final.pt", final_config)
print(final_row)
final_bleu = bleu(transformer_final)
print(f"final Transformer test BLEU (beam 5): {final_bleu:.2f}")

for ex in dataset["test"].select(range(5)):
    print(f"fr  : {ex['text_fr']}\nref : {ex['text_en']}\nhyp : {translate(transformer_final, ex['text_fr'])}\n")

for ex in dataset["test"].select(range(2)):
    plot_cross_attention(transformer_final, ex["text_fr"])


# %% [markdown]
# # Part 2: Linear Attention Transformer
#

# %%
class MultiHeadLinearAttention(MultiHeadAttention):
    record_weights = False

    def forward(self, query, key_value, mask):
        q = nn.functional.elu(self.split_heads(self.q(query)), alpha=1.0) + 1
        k = nn.functional.elu(self.split_heads(self.k(key_value)), alpha=1.0) + 1
        v = self.split_heads(self.v(key_value))

        if mask.size(-2) == 1:
            # Encoder self-attention and cross-attention 
            # Uses only a padding mask
            padding_mask = mask.transpose(-2, -1)
            k = k.masked_fill(~padding_mask, 0)
            kv_sum = k.transpose(-2, -1) @ v
            key_sum = k.sum(dim=2)

            numerator = q @ kv_sum
            denominator = q @ key_sum.unsqueeze(-1)
        else:
            # Decoder self-atten.
            # Uses a causal mask + padding mask
            valid = mask.diagonal(dim1=-2, dim2=-1)
            k = k.masked_fill(~valid.unsqueeze(-1), 0)
            key_column = k.unsqueeze(-1)
            value_row = v.unsqueeze(-2)
            kv = key_column @ value_row

            # Each position gets the sums up to and including itself.
            kv_prefix = kv.cumsum(dim=2)
            key_prefix = k.cumsum(dim=2)

            query_row = q.unsqueeze(-2)
            numerator = (query_row @ kv_prefix).squeeze(-2)
            denominator = (q * key_prefix).sum(dim=-1, keepdim=True)

        #checks if denom is too small to avoid division by zero
        denominator = torch.where(denominator < 0.000001, 0.000001, denominator)
        out = numerator / denominator
        if self.record_weights:
            scores = (q @ k.transpose(-2, -1)).masked_fill(~mask, 0)
            self.attn_weights = (scores / denominator).detach()

        B, _, n_q, _ = out.shape
        out = out.transpose(1, 2).reshape(B, n_q, -1)             # concat heads -> (B, n_q, d)
        return self.o(out)


# %%
# Check both fast paths against explicitly normalized pairwise scores.
@torch.no_grad()
def check_linear_attention():
    attention = MultiHeadLinearAttention(8, 2).eval()
    x = torch.randn(2, 4, 8)
    valid = torch.tensor([[True, True, False, False], [True, True, True, False]])
    padding = valid[:, None, None, :]
    causal = padding & torch.ones(4, 4, dtype=torch.bool).tril()
    for query, mask in [(x, padding), (x[:, :2], padding), (x, causal)]:
        q = nn.functional.elu(attention.split_heads(attention.q(query))) + 1
        k = nn.functional.elu(attention.split_heads(attention.k(x))) + 1
        v = attention.split_heads(attention.v(x))
        scores = (q @ k.transpose(-2, -1)).masked_fill(~mask, 0)
        weights = scores / scores.sum(-1, keepdim=True)
        expected = attention.o((weights @ v).transpose(1, 2).reshape_as(query))
        torch.testing.assert_close(attention(query, x, mask), expected)


check_linear_attention()

# %% [markdown]
# ## Train and evaluate with the final Part 1 settings
# run_experiment resets the initialization and shuffle seeds for each model.
# Training times exclude validation, beam search and plotting.

# %%
linear_model, linear_row = run_experiment(
    "Linear Transformer", dict(FINAL_CHANGES, epochs=FINAL_EPOCHS, attn_cls=MultiHeadLinearAttention)
)
linear_path = "checkpoints/linear_transformer.pt"
save_checkpoint(linear_model, linear_path, final_config)
linear_bleu = bleu(linear_model)

linear_reloaded = load_checkpoint(
    Transformer(SRC_VOCAB_SIZE, TARGET_VOCAB_SIZE, **final_config,
                attn_cls=MultiHeadLinearAttention).to(DEVICE), linear_path
)
assert bleu(linear_reloaded) == linear_bleu

# %%
comparison = pd.DataFrame([
    dict(final_row, name="Transformer", test_bleu=final_bleu),
    dict(linear_row, test_bleu=linear_bleu)
])[["name", "test_bleu", "total_train_s", "avg_epoch_s", "params"]]
print(comparison.round(2).to_string(index=False))

time_change = 100 * (linear_row["total_train_s"] / final_row["total_train_s"] - 1)
print(f"With linear attention, training time changed by {time_change:+.2f}% "
      f"and test BLEU changed by {linear_bleu - final_bleu:+.2f} points.")
print("Both models learn the same projections. Linear attention changes how they "
      "combine tokens, so the parameter count stays the same. Its normalized ELU "
      "scores can give different translation alignments from softmax. At fixed "
      "head width, the attention sums scale linearly with sequence length. "
      "Here sequences have at most 32 tokens and each head has 32 features, "
      "so accumulating a 32 x 32 matrix per decoder step can offset any speedup.")

# %%
for ex in dataset["test"].select(range(5)):
    print(f"fr  : {ex['text_fr']}\nref : {ex['text_en']}\nhyp : {translate(linear_reloaded, ex['text_fr'])}\n")

for ex in dataset["test"].select(range(2)):
    plot_cross_attention(linear_reloaded, ex["text_fr"])

# %% [markdown]
# # Part 3: RNN-Based Seq2Seq

# %%
from torch.nn.utils.rnn import (
    pack_padded_sequence,
    pad_packed_sequence
)

EMBED_SIZE = 256
HIDDEN_SIZE = 512
ENCODER_LAYERS = 1
LSTM_DROPOUT = 0.3


# %%

class LSTMEncoder(nn.Module):
    def __init__(
        self,
        src_vocab_size,
        embed_size,
        hidden_size,
        num_layers=1,
        dropout=0.3,
        pad_idx=0
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # Convert French token IDs into embeddings
        self.embedding = nn.Embedding(
            src_vocab_size,
            embed_size,
            padding_idx=pad_idx
        )

        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=embed_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

    def forward(self, src, src_lengths):
        """
        Args:
            src:         [B, S] source token IDs
            src_lengths: [B] actual source sentence lengths

        Returns:
            outputs: [B, S, 2H]
            hidden:  [B, 2H] (final forward + backward states)
            cell:    [B, 2H] (final forward + backward states)
        """

        # 1. Embedding
        embedded = self.embedding(src)
        # [B, S, E]

        # 2. Pack sequences to ignore padding
        packed = pack_padded_sequence(
            embedded,
            src_lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        # 3. Bidirectional LSTM
        packed_outputs, (hidden, cell) = self.lstm(packed)

        # 4. Restore outputs to the original padded sequence length
        outputs, _ = pad_packed_sequence(
            packed_outputs,
            batch_first=True,
            total_length=src.size(1)
        )
        # [B, S, 2H]

        # 5. Concatenate final forward and backward states
        # hidden shape: [num_layers * 2, B, H]
        # cell shape:   [num_layers * 2, B, H]

        # Take the final layer's forward and backward states
        forward_hidden = hidden[-2]
        backward_hidden = hidden[-1]

        forward_cell = cell[-2]
        backward_cell = cell[-1]

        hidden = torch.cat(
            (forward_hidden, backward_hidden),
            dim=1
        )
        cell = torch.cat(
            (forward_cell, backward_cell),
            dim=1
        )

        # [B, 2H]

        return outputs, hidden, cell



# %%

encoder = LSTMEncoder(
    src_vocab_size=SRC_VOCAB_SIZE,
    embed_size=EMBED_SIZE,
    hidden_size=HIDDEN_SIZE,
    num_layers=ENCODER_LAYERS,
    dropout=LSTM_DROPOUT,
    pad_idx=tokens_fr.pad_token_id
).to(DEVICE)

# Get a sample batch
batch = next(iter(train_loader))

src = batch["src"].to(DEVICE)
src_lengths = batch["src_lengths"]

# Forward pass
outputs, hidden, cell = encoder(src, src_lengths)

print("Source:", src.shape)
print("Encoder outputs:", outputs.shape)
print("Hidden state:", hidden.shape)
print("Cell state:", cell.shape)

# Verify expected dimensions
B, S = src.shape

assert outputs.shape == (B, S, HIDDEN_SIZE * 2)
assert hidden.shape == (B, HIDDEN_SIZE * 2)
assert cell.shape == (B, HIDDEN_SIZE * 2)

print("Encoder tests passed!")

# %% [markdown]
# ## Part 3: additive attention + lstm decoder
# paste these cells after the encoder test cell

# %%
DECODER_LAYERS = ENCODER_LAYERS          # decoder depth matches the encoder


class AdditiveAttention(nn.Module):
    """bahdanau attention: score = v^T tanh(W_enc * enc + W_dec * dec)"""
    def __init__(self, enc_dim, dec_dim, attn_dim):
        super().__init__()
        self.W_enc = nn.Linear(enc_dim, attn_dim, bias=False)
        self.W_dec = nn.Linear(dec_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, dec_hidden, enc_out, src_mask):
        # dec_hidden: (B, h), enc_out: (B, S, 2h), src_mask: (B, S) true = real token
        # score every source token against the current decoder state
        scores = self.v(torch.tanh(self.W_enc(enc_out) + self.W_dec(dec_hidden)[:, None, :])).squeeze(-1)  # (B, S)
        # padded tokens get zero weight
        scores = scores.masked_fill(~src_mask, float("-inf"))
        weights = scores.softmax(dim=-1)                                # (B, S)
        # weighted sum of encoder states
        context = (weights[:, :, None] * enc_out).sum(dim=1)            # (B, 2h)
        return context, weights


class LSTMDecoder(nn.Module):
    def __init__(self, vocab_size, embed_size, hidden_size, num_layers, dropout, pad_idx):
        super().__init__()
        self.num_layers = num_layers
        self.emb = nn.Embedding(vocab_size, embed_size, padding_idx=pad_idx)
        self.attn = AdditiveAttention(2 * hidden_size, hidden_size, hidden_size)
        # input each step = previous token embedding + context
        # lstm dropout only works between layers, so turn it off for 1 layer
        self.lstm = nn.LSTM(embed_size + 2 * hidden_size, hidden_size, num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        # project encoder final states (fwd + bwd) to decoder initial states
        self.init_h = nn.Linear(2 * hidden_size, hidden_size)
        self.init_c = nn.Linear(2 * hidden_size, hidden_size)
        # output uses hidden state + context + previous embedding
        self.out = nn.Linear(hidden_size + 2 * hidden_size + embed_size, vocab_size)
        self.drop = nn.Dropout(dropout)

    def init_state(self, enc_hidden, enc_cell):
        # enc_hidden, enc_cell: (B, 2h) from the encoder (last layer, fwd + bwd)
        h = torch.tanh(self.init_h(enc_hidden))                         # (B, h)
        c = self.init_c(enc_cell)                                       # (B, h)
        # same start state for every decoder layer -> (layers, B, h)
        return h.unsqueeze(0).repeat(self.num_layers, 1, 1), c.unsqueeze(0).repeat(self.num_layers, 1, 1)

    def step(self, prev_token, state, enc_out, src_mask):
        # one decoding step, prev_token: (B,)
        emb = self.drop(self.emb(prev_token))                           # (B, d)
        # attend using the top layer's previous hidden state
        context, weights = self.attn(state[0][-1], enc_out, src_mask)   # (B, 2h), (B, S)
        # run the lstm for one step
        lstm_in = torch.cat([emb, context], dim=-1)[:, None, :]         # (B, 1, d + 2h)
        output, state = self.lstm(lstm_in, state)
        output = output[:, 0]                                           # (B, h)
        # scores over target vocab
        logits = self.out(self.drop(torch.cat([output, context, emb], dim=-1)))  # (B, V)
        return logits, state, weights

    def forward(self, tgt_in, state, enc_out, src_mask):
        # teacher forcing: feed the true previous token at every step
        all_logits, all_weights = [], []
        for t in range(tgt_in.size(1)):
            logits, state, weights = self.step(tgt_in[:, t], state, enc_out, src_mask)
            all_logits.append(logits)
            all_weights.append(weights)
        # (B, T, V) logits, (B, T, S) attention
        return torch.stack(all_logits, dim=1), torch.stack(all_weights, dim=1)


class Seq2Seq(nn.Module):
    """friend's encoder + our decoder, same call as the transformer: model(src, tgt_in)"""
    def __init__(self, src_vocab_size, tgt_vocab_size, embed_size, hidden_size, num_layers, dropout):
        super().__init__()
        self.encoder = LSTMEncoder(src_vocab_size, embed_size, hidden_size, num_layers, dropout, pad_idx=PAD)
        self.decoder = LSTMDecoder(tgt_vocab_size, embed_size, hidden_size, num_layers, dropout, pad_idx=PAD)

    def encode(self, src):
        # lengths come from the mask, so run_epoch doesn't need to pass them
        src_mask = src != PAD                                           # (B, S)
        enc_out, hidden, cell = self.encoder(src, src_mask.sum(dim=1))
        return enc_out, src_mask, self.decoder.init_state(hidden, cell)

    def forward(self, src, tgt_in):
        enc_out, src_mask, state = self.encode(src)
        logits, weights = self.decoder(tgt_in, state, enc_out, src_mask)
        self.attn_weights = weights.detach()                            # kept for plotting
        return logits


rnn_config = dict(embed_size=EMBED_SIZE, hidden_size=HIDDEN_SIZE, num_layers=DECODER_LAYERS, dropout=LSTM_DROPOUT)

# %%
# sanity check: output shape matches the transformer's
_m = Seq2Seq(SRC_VOCAB_SIZE, TARGET_VOCAB_SIZE, **rnn_config).to(DEVICE).eval()
_batch = collate_fn([dataset["train"][i] for i in range(4)])
_src, _tgt = _batch["src"].to(DEVICE), _batch["tgt"].to(DEVICE)
assert _m(_src, _tgt).shape == (*_tgt.shape, TARGET_VOCAB_SIZE)
assert _m.attn_weights.shape == (_tgt.size(0), _tgt.size(1), _src.size(1))
del _m, _batch, _src, _tgt

# %% [markdown]
# ## Beam search for the lstm
# same idea as part 1, but each beam keeps its own (h, c) instead of re-reading the prefix

# %%
@torch.no_grad()
def rnn_beam_search(model, src_ids, beam_size=5, max_len=MAX_LEN):
    model.eval()
    src = torch.tensor([src_ids], device=DEVICE)
    enc_out, src_mask, state = model.encode(src)                    # encode once
    beams = [([BOS], 0.0, state)]                                   # (tokens, log-prob, lstm state)
    finished = []
    for _ in range(max_len - 1):
        k = len(beams)
        # stack all beams into one batch
        prev = torch.tensor([tokens[-1] for tokens, _, _ in beams], device=DEVICE)   # (k,)
        h = torch.cat([s[0] for _, _, s in beams], dim=1)           # (layers, k, h)
        c = torch.cat([s[1] for _, _, s in beams], dim=1)
        logits, (h, c), _ = model.decoder.step(prev, (h, c), enc_out.expand(k, -1, -1), src_mask.expand(k, -1))
        log_probs = logits.log_softmax(dim=-1)                      # (k, V)
        scores = torch.tensor([score for _, score, _ in beams], device=DEVICE)[:, None] + log_probs
        V = log_probs.size(-1)
        # best extensions across all beams
        top_scores, top_idx = scores.view(-1).topk(beam_size)
        new_beams = []
        for score, idx in zip(top_scores.tolist(), top_idx.tolist()):
            b, token = idx // V, idx % V                            # which beam, which token
            new_state = (h[:, b:b + 1], c[:, b:b + 1])              # that beam's new state
            (finished if token == EOS else new_beams).append((beams[b][0] + [token], score, new_state))
        beams = new_beams
        if not beams or len(finished) >= beam_size:
            break
    finished += beams
    # length normalisation, same as part 1
    best_tokens, _, _ = max(finished, key=lambda b: b[1] / len(b[0]))
    return best_tokens


def rnn_translate(model, sentence, beam_size=5):
    src_ids = tokens_fr(sentence, truncation=True, max_length=MAX_LEN)["input_ids"]
    return detokenize(rnn_beam_search(model, src_ids, beam_size))


def rnn_bleu(model, split="test", beam_size=5):
    hyps = [detokenize(rnn_beam_search(model, ex["src"], beam_size)) for ex in dataset[split]]
    return sacrebleu.corpus_bleu(hyps, [list(dataset[split]["text_en"])]).score


# %% [markdown]
# ## Train, save, evaluate

# %%
torch.manual_seed(SEED)
train_loader.generator.manual_seed(SEED)
rnn = Seq2Seq(SRC_VOCAB_SIZE, TARGET_VOCAB_SIZE, **rnn_config).to(DEVICE)
print(f"parameters: {sum(p.numel() for p in rnn.parameters()):,}")
rnn_times = train(rnn)                                              # same train / run_epoch as part 1
print(f"total {sum(rnn_times):.1f}s, avg epoch {sum(rnn_times) / len(rnn_times):.1f}s")

save_checkpoint(rnn, "checkpoints/rnn.pt", rnn_config)
rnn_test_bleu = rnn_bleu(rnn)
print(f"LSTM test BLEU (beam 5): {rnn_test_bleu:.2f}")

# reloading must give the same bleu
_reloaded = load_checkpoint(Seq2Seq(SRC_VOCAB_SIZE, TARGET_VOCAB_SIZE, **rnn_config).to(DEVICE), "checkpoints/rnn.pt")
assert rnn_bleu(_reloaded) == rnn_test_bleu

for ex in dataset["test"].select(range(5)):
    print(f"fr  : {ex['text_fr']}\nref : {ex['text_en']}\nhyp : {rnn_translate(rnn, ex['text_fr'])}\n")

# %% [markdown]
# ## Attention plots

# %%
import matplotlib.pyplot as plt

def plot_rnn_attention(model, sentence, beam_size=5):
    # translate, then re-run with the translation to grab the attention weights
    src_ids = tokens_fr(sentence, truncation=True, max_length=MAX_LEN)["input_ids"]
    out_ids = rnn_beam_search(model, src_ids, beam_size)
    with torch.no_grad():
        model(torch.tensor([src_ids], device=DEVICE), torch.tensor([out_ids[:-1]], device=DEVICE))
    weights = model.attn_weights[0].cpu()                           # (T, S), one head only
    plt.figure(figsize=(5, 5))
    plt.imshow(weights, cmap="viridis")
    plt.xticks(range(len(src_ids)), tokens_fr.convert_ids_to_tokens(src_ids), rotation=90)
    plt.yticks(range(len(out_ids) - 1), tokens_en.convert_ids_to_tokens(out_ids[1:]))
    plt.title("lstm additive attention")
    plt.tight_layout()
    plt.show()


for ex in dataset["test"].select(range(2)):
    plot_rnn_attention(rnn, ex["text_fr"])

# %% [markdown]
# ## LSTM hyperparameter experiments
# baseline overfits after ~epoch 5 (val loss rises while train loss keeps falling),
# so try less capacity, more regularisation, and fewer epochs

# %%
import pandas as pd

def run_rnn_experiment(name, changes):
    changes = dict(changes)
    lr, epochs = changes.pop("lr", LR), changes.pop("epochs", EPOCHS)   # training settings
    torch.manual_seed(SEED)                                             # same init
    train_loader.generator.manual_seed(SEED)                            # same batch order
    model = Seq2Seq(SRC_VOCAB_SIZE, TARGET_VOCAB_SIZE, **{**rnn_config, **changes}).to(DEVICE)
    print(f"--- {name}")
    times = train(model, epochs=epochs, lr=lr)
    return model, dict(name=name, params=sum(p.numel() for p in model.parameters()),
                       val_loss=round(run_epoch(model, val_loader), 3),
                       val_bleu=round(rnn_bleu(model, "validation"), 2),
                       total_train_s=sum(times), avg_epoch_s=sum(times) / len(times))


rnn_experiments = {
    "baseline":    {},
    "epochs 5":    dict(epochs=5),          # stop near the val loss minimum
    "dropout 0.5": dict(dropout=0.5),       # more regularisation
    "hidden 256":  dict(hidden_size=256),   # less capacity
    "embed 128":   dict(embed_size=128),
    "layers 2":    dict(num_layers=2),      # also turns on lstm dropout between layers
    "lr 5e-4":     dict(lr=5e-4),
}
rnn_results = pd.DataFrame([run_rnn_experiment(n, c)[1] for n, c in rnn_experiments.items()])
print(rnn_results.sort_values("val_bleu", ascending=False).to_string(index=False))

# %% [markdown]
# round 2: dropout 0.5 and lr 5e-4 both lowered the best val loss, so try them together

# %%
_, row = run_rnn_experiment("dropout 0.5 + lr 5e-4", dict(dropout=0.5, lr=5e-4))
print(row)

# %% [markdown]
# ## LSTM final configuration
# Validation BLEU, beam 5. val loss is at the last epoch.
#
# | change from baseline | params | val BLEU | why |
# |---|---|---|---|
# | baseline (d=256, h=512, 1 layer, drop 0.3) | 16.0M | 57.16 | already near the best; overfits after ~epoch 5 but BLEU holds |
# | dropout 0.5 | 16.0M | 57.19 | delays overfitting by ~1 epoch, no real BLEU gain |
# | epochs 5 | 16.0M | 56.87 | same quality at half the training time |
# | lr 5e-4 | 16.0M | 56.33 | lowest val loss (1.176) but learns too slowly for 10 epochs |
# | layers 2 | 24.4M | 56.10 | 50% more params, 40% slower, no gain on 8.7k sentences |
# | embed 128 | 14.0M | 55.01 | less capacity hurts |
# | hidden 256 | 7.5M | 54.48 | less capacity hurts most |
# | **dropout 0.5 + lr 5e-4** | 16.0M | **57.68** | lowest val loss (1.166), smallest train/val gap, same cost, chosen |
#
# Rising val loss with stable BLEU means the model becomes overconfident on single tokens,
# while its top beam-search choices stay correct.

# %%
FINAL_RNN_CHANGES = dict(dropout=0.5)
FINAL_RNN_LR = 5e-4
rnn_final_config = {**rnn_config, **FINAL_RNN_CHANGES}

# retrain the chosen config with the same seeds
rnn_final, rnn_final_row = run_rnn_experiment("final lstm", dict(FINAL_RNN_CHANGES, lr=FINAL_RNN_LR))
save_checkpoint(rnn_final, "checkpoints/rnn_final.pt", rnn_final_config)
print(rnn_final_row)

# test set used only once, for the final model
rnn_final_bleu = rnn_bleu(rnn_final)
print(f"final LSTM test BLEU (beam 5): {rnn_final_bleu:.2f}")

# reloading must give the same bleu
_reloaded = load_checkpoint(Seq2Seq(SRC_VOCAB_SIZE, TARGET_VOCAB_SIZE, **rnn_final_config).to(DEVICE),
                            "checkpoints/rnn_final.pt")
assert rnn_bleu(_reloaded) == rnn_final_bleu

for ex in dataset["test"].select(range(5)):
    print(f"fr  : {ex['text_fr']}\nref : {ex['text_en']}\nhyp : {rnn_translate(rnn_final, ex['text_fr'])}\n")

for ex in dataset["test"].select(range(2)):
    plot_rnn_attention(rnn_final, ex["text_fr"])

# %% [markdown]
# # Live demo
# Loads the saved checkpoints (with the config stored inside them), so no training cell has to run first.

# %%
import re
import unicodedata


def normalize_fr(sentence):
    """match the corpus format: lowercase, no accents, no apostrophes, punctuation split off"""
    s = unicodedata.normalize("NFD", sentence.lower())
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")   # drop the accent marks
    s = re.sub(r"['’]", " ", s)                                        # j'en -> j en
    s = re.sub(r"([.!?,])", r" \1 ", s)                                # suis. -> suis .
    return " ".join(s.split())


assert normalize_fr("J'en suis contente.") == "j en suis contente ."
assert normalize_fr("Vous êtes si gentils!") == "vous etes si gentils !"


def load_saved(model_cls, path, **extra):
    cfg = torch.load(path, map_location=DEVICE)["config"]
    return load_checkpoint(model_cls(SRC_VOCAB_SIZE, TARGET_VOCAB_SIZE, **cfg, **extra).to(DEVICE), path)


# name -> (model, translate function, attention plot function)
demo_models = {
    "Transformer": (load_saved(Transformer, "checkpoints/transformer_final.pt"),
                    translate, plot_cross_attention),
    "Linear Transformer": (load_saved(Transformer, "checkpoints/linear_transformer.pt",
                                      attn_cls=MultiHeadLinearAttention),
                           translate, plot_cross_attention),
}
if os.path.exists("checkpoints/rnn_final.pt"):
    demo_models["LSTM"] = (load_saved(Seq2Seq, "checkpoints/rnn_final.pt"), rnn_translate, plot_rnn_attention)
else:
    print("checkpoints/rnn_final.pt not found: run the LSTM final-configuration cell once to create it")


def demo(sentence, beam_size=5, plot=False):
    sentence = normalize_fr(sentence)
    print(f"fr (normalized): {sentence}")
    for name, (model, translate_fn, plot_fn) in demo_models.items():
        print(f"{name:>20}: {translate_fn(model, sentence, beam_size)}")
        if plot:
            plot_fn(model, sentence, beam_size=beam_size)


# %%
demo("Je suis très fatigué.")
demo("Elle est plus grande que moi!", plot=True)
