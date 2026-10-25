import numpy as np
import torch
from sentence_transformers import SentenceTransformer


def chunk_spans(n, size, overlap):
    if n <= 0:
        raise ValueError("cannot chunk an empty token sequence")
    if not 0 <= overlap < size:
        raise ValueError("need 0 <= overlap < size")
    spans = []
    prev = 0
    for s in range(0, n, size - overlap):
        e = min(s + size, n)
        spans.append((s, e, e - prev))
        prev = e
        if e == n:
            break
    return spans


class Sentence:
    name = "sentence"

    # chunk=None encodes each text whole, cut at the model's max length; otherwise chunk content tokens with overlap
    def __init__(self, model_id, revision=None, device="cpu", chunk=None, overlap=0, batch_size=32):
        self.m = SentenceTransformer(model_id, revision=revision, device=device)
        self.m.eval()
        self.chunk = chunk
        self.overlap = overlap
        self.batch_size = batch_size
        self.dim = self.m.get_embedding_dimension()
        # full documents are tokenized on purpose, the length warning is expected
        self.m.tokenizer.deprecation_warnings["sequence-length-is-longer-than-the-specified-maximum"] = True

    # chunks=True also returns each text's unit chunk vectors, zero padded to (n, max chunks, dim), and their mask
    def encode(self, texts, chunks=False):
        tok = self.m.tokenizer
        toks = tok(list(texts), add_special_tokens=False, truncation=False)["input_ids"]
        ntok = np.array([len(t) for t in toks])
        if self.chunk is None:
            x = self.m.encode(list(texts), batch_size=self.batch_size, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
            n = np.ones(len(toks), dtype=int)
            return (x, ntok, n, x[:, None], np.ones((len(x), 1), bool)) if chunks else (x, ntok, n)
        limit = min(self.m.max_seq_length, tok.model_max_length)
        # transformers 5 has no build_inputs_with_special_tokens, so read the wrapping off a probe
        probe = tok("a")["input_ids"]
        j = tok.get_special_tokens_mask(probe, already_has_special_tokens=True).index(0)
        pre, suf = probe[:j], probe[j + 1:]
        assert len(pre) + len(suf) == tok.num_special_tokens_to_add()
        docs, ws, seqs = [], [], []
        for d, ids in enumerate(toks):
            if not ids:
                raise ValueError(f"text {d} has no content tokens")
            for s, e, w in chunk_spans(len(ids), self.chunk, self.overlap):
                seq = pre + ids[s:e] + suf
                assert len(seq) <= limit
                docs.append(d)
                ws.append(w)
                seqs.append(seq)
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        vecs = np.zeros((len(seqs), self.dim), np.float32)
        with torch.no_grad():
            for b in range(0, len(order), self.batch_size):
                idx = order[b:b + self.batch_size]
                f = tok.pad({"input_ids": [seqs[i] for i in idx]}, padding=True, return_tensors="pt")
                if "token_type_ids" in tok.model_input_names:
                    f["token_type_ids"] = torch.zeros_like(f["input_ids"])
                vecs[idx] = self.m({k: v.to(self.m.device) for k, v in f.items()})["sentence_embedding"].cpu().numpy()
        # chunks are weighted by the tokens they add, so the overlap is not counted twice
        x = np.zeros((len(toks), self.dim))
        np.add.at(x, docs, np.array(ws)[:, None] * vecs)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        n = np.bincount(docs, minlength=len(toks))
        if not chunks:
            return x.astype(np.float32), ntok, n
        # chunks are made in text order, so a chunk's slot is its rank within its text
        slot = np.arange(len(docs)) - np.repeat(np.cumsum(n) - n, n)
        cx = np.zeros((len(toks), n.max(), self.dim), np.float32)
        cx[docs, slot] = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
        return x.astype(np.float32), ntok, n, cx, np.arange(n.max()) < n[:, None]
