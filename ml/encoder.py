"""SPECTER2 paper embeddings (allenai/specter2_base + proximity adapter)."""
from pathlib import Path

import numpy as np
import torch
from adapters import AutoAdapterModel
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

MODELS = Path(__file__).parent / "data/models"
BASE = ("allenai/specter2_base", "3447645e1def9117997203454fa4495937bfbd83")
ADAPTER = ("allenai/specter2", "2081559630a80fc5851d8f798a05ba81e9468089")


def _fetch(repo, revision):
    return snapshot_download(repo, revision=revision, local_dir=MODELS / repo.split("/")[1])


class Encoder:
    def __init__(self, device=None):
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        base = _fetch(*BASE)
        self.tokenizer = AutoTokenizer.from_pretrained(base)
        self.model = AutoAdapterModel.from_pretrained(base)
        name = self.model.load_adapter(_fetch(*ADAPTER), load_as="proximity", set_active=True)
        assert self.model.active_adapters is not None, f"adapter {name} is not active"
        self.model.to(self.device).eval()
        if self.device != "cpu":
            self.model.half()

    @torch.inference_mode()
    def encode(self, papers, batch_size=32, progress=False):
        """papers: list of (title, abstract). Returns unit-length float32 rows."""
        texts = [t + self.tokenizer.sep_token + (a or "") for t, a in papers]
        order = np.argsort([-len(t) for t in texts], kind="stable")  # similar lengths together
        out = np.empty((len(texts), self.model.config.hidden_size), dtype=np.float32)
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            batch = self.tokenizer(
                [texts[i] for i in idx], padding=True, truncation=True, max_length=512,
                return_tensors="pt", return_token_type_ids=False,
            ).to(self.device)
            out[idx] = self.model(**batch).last_hidden_state[:, 0].float().cpu().numpy()
            if progress and start // batch_size % 100 == 0:
                print(f"{start + len(idx)}/{len(order)}", flush=True)
        return out / np.linalg.norm(out, axis=1, keepdims=True)
