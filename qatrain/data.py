
import json, hashlib
from pathlib import Path
import torch
from torch.utils.data import Dataset
try:
    from tokenizers import Tokenizer
except Exception:
    Tokenizer = None

def load_tokenizer(tok_path: str):
    if Tokenizer is None:
        raise RuntimeError("The 'tokenizers' package is required to load a HF tokenizer json.")
    tok = Tokenizer.from_file(tok_path)
    # Best-effort ensure specials exist
    for special in ['[BOS]', '[EOS]', '[PAD]']:
        try:
            tok.token_to_id(special)
        except Exception:
            pass
    return tok

def _tokenizer_hash(tokenizer):
    try:
        j = tokenizer.to_str()
    except Exception:
        j = json.dumps({
            "vocab_size": tokenizer.get_vocab_size(),
            "pad": tokenizer.token_to_id('[PAD]') if tokenizer.token_to_id('[PAD]') is not None else -1,
            "bos": tokenizer.token_to_id('[BOS]') if tokenizer.token_to_id('[BOS]') is not None else -1,
            "eos": tokenizer.token_to_id('[EOS]') if tokenizer.token_to_id('[EOS]') is not None else -1,
        }, sort_keys=True)
    import hashlib
    return hashlib.sha256(j.encode('utf-8')).hexdigest()

def _cache_file(cache_dir, split, tok_hash):
    cache_dir = Path(cache_dir); cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"tinystories_{split}_{tok_hash}.npy"

def _encode_corpus_to_ids(hf_name, split, tokenizer, limit_examples=None, streaming=False, add_eos=True):
    from datasets import load_dataset
    import numpy as np
    ds = load_dataset(hf_name, split=split, streaming=streaming)
    it = ds if streaming else iter(ds)
    ids = []
    n = 0
    for ex in it:
        if limit_examples is not None and n >= limit_examples: break
        text = ex.get('text') or ex.get('content') or ""
        if add_eos and tokenizer.token_to_id('[EOS]') is not None:
            text = text + ' [EOS]'
        enc = tokenizer.encode(text)
        ids.extend(enc.ids)
        n += 1
    arr = np.array(ids, dtype='int64')
    return arr, n

class HFTinyStoriesSubwordLM(Dataset):
    def __init__(self, hf_name, split, tokenizer, seq_len=192, cache_dir='cache', limit=None, streaming=False):
        self.seq_len = seq_len; self.streaming = streaming
        tok_hash = _tokenizer_hash(tokenizer); cache_path = _cache_file(cache_dir, split, tok_hash)
        arr = None
        if cache_path.exists() and not streaming:
            try:
                import numpy as np
                arr = np.load(cache_path); print(f"[cache] loaded {cache_path}")
            except Exception as e:
                print(f"[cache] could not load cache ({e})")
        if arr is None:
            arr, _ = _encode_corpus_to_ids(hf_name, split, tokenizer, limit_examples=limit, streaming=streaming)
            try:
                import numpy as np
                np.save(cache_path, arr); print(f"[cache] wrote {cache_path}")
            except Exception as e:
                print(f"[cache] could not write cache ({e})")
        self.data = torch.tensor(arr, dtype=torch.long)
        self.max_start = max(0, len(self.data) - (self.seq_len + 1))
        self.count = max(1, (self.max_start if limit is None else min(self.max_start, limit)))
    def __len__(self):
        return self.count
    def __getitem__(self, idx):
        span = (self.max_start + 1) if self.max_start > 0 else 1
        s = torch.randint(0, span, (1,), dtype=torch.int64).item()
        seq = self.data[s:s+self.seq_len]; target = self.data[s+self.seq_len]
        return seq, target
