#!/usr/bin/env python3
"""VOID ZERO — Kimi K3.1 tokenizer, rebuilt from the checkpoint's own DATA files (no remote code is executed):
  tiktoken.model (BPE ranks, SHA-256 b6c497a7…) + the pre-tokenisation pattern and the 256 reserved special-token
  slots as defined in the checkpoint's tokenization_kimi.py (read, not imported) + tokenizer_config.json
  added_tokens_decoder (ids 163584 [BOS], 163585 [EOS], 163586 <|end_of_msg|>, ...).
"""
import json
import os

import tiktoken
from tiktoken.load import load_tiktoken_bpe

META = os.environ.get("VZ_KIMI_META", "/home/user/models/kimi_meta")
PAT = "|".join([
    r"""[\p{Han}]+""",
    r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
    r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
    r"""\p{N}{1,3}""",
    r""" ?[^\s\p{L}\p{N}]+[\r\n]*""",
    r"""\s*[\r\n]+""",
    r"""\s+(?!\S)""",
    r"""\s+""",
])
NRES = 256


class KimiTokenizer:
    def __init__(self, meta=META):
        ranks = load_tiktoken_bpe(os.path.join(meta, "tiktoken.model"))
        nb = len(ranks)
        added = json.load(open(os.path.join(meta, "tokenizer_config.json"))).get("added_tokens_decoder", {})
        names = {int(k): v["content"] for k, v in added.items()}
        self.special = {names.get(i, f"<|reserved_token_{i}|>"): i for i in range(nb, nb + NRES)}
        self.enc = tiktoken.Encoding(name="kimi_k3", pat_str=PAT, mergeable_ranks=ranks, special_tokens=self.special)
        self.n_base = nb
        self.bos, self.eos = self.special["[BOS]"], self.special["[EOS]"]

    def encode(self, s, bos=False):
        ids = self.enc.encode(s, allowed_special="all")
        return [self.bos] + ids if bos else ids

    def decode(self, ids):
        return self.enc.decode(list(ids))


if __name__ == "__main__":
    t = KimiTokenizer()
    for s in ("The capital of France is", "1, 2, 3, 4,"):
        ids = t.encode(s)
        print(repr(s), ids, [t.decode([i]) for i in ids])
    print("base", t.n_base, "bos", t.bos, "eos", t.eos)
