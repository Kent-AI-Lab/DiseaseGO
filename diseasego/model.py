"""DiseaseGO inference.

DiseaseGO adds a disease slot to the pretrained GoBERT backbone. A gene is given as
its set of GO terms; the model returns

  * a disease-relevance score for each of the 24 disease categories, and
  * a 1024-d gene embedding (mean of the contextual GO-token representations).

Input layout:  [CLS] <disease slot> GO_1 ... GO_n [SEP]
The disease slot is either "unknown" (default) or one of the 24 categories.
"""
import json
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from safetensors import safe_open
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer, BertConfig, BertForPreTraining

DEFAULT_GOBERT = "MM-YY-WW/GoBERT"
DEFAULT_MAX_TERMS = 47


@dataclass
class Prediction:
    """Outputs for a list of genes. Genes without any usable GO term get NaN rows."""

    diseases: List[str]        # the 24 category names, in column order
    scores: np.ndarray         # [n_genes, 24] disease-relevance scores in [0, 1]
    logits: np.ndarray         # [n_genes, 24] the same scores before the sigmoid
    embeddings: np.ndarray     # [n_genes, 1024] gene embeddings
    n_terms: np.ndarray        # [n_genes] number of GO terms actually used


class DiseaseGO:
    def __init__(self, weights: str, gobert: str = DEFAULT_GOBERT,
                 device: Optional[str] = None, max_terms: int = DEFAULT_MAX_TERMS):
        """
        weights   : path to diseasego.safetensors
        gobert    : Hugging Face name or local folder of the pretrained GoBERT backbone
        device    : "cuda", "cuda:0", "cpu", ... (default: GPU if available)
        max_terms : GO terms used per gene (sorted by GO ID, then truncated)
        """
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.max_terms = max_terms

        self.tokenizer = AutoTokenizer.from_pretrained(gobert, use_fast=False, trust_remote_code=True)
        config = BertConfig.from_pretrained(gobert)
        config.tie_word_embeddings = False
        backbone = BertForPreTraining.from_pretrained(gobert, config=config)

        tensors = {}
        with safe_open(weights, framework="pt", device="cpu") as f:
            self.diseases: List[str] = json.loads(f.metadata()["diseases"])
            for key in f.keys():
                tensors[key] = f.get_tensor(key)

        state = backbone.state_dict()
        for key, value in tensors.items():
            if key.startswith("backbone."):
                name = key[len("backbone."):]
                if name not in state:
                    raise KeyError(f"unexpected weight in checkpoint: {name}")
                state[name] = value
        backbone.load_state_dict(state)

        hidden = config.hidden_size
        n_dis = len(self.diseases)
        self.unknown_index = n_dis  # last row of the disease table = "disease unknown"
        self.disease_emb = nn.Embedding(n_dis + 1, hidden)
        self.disease_emb.weight.data.copy_(tensors["disease_emb.weight"])
        self.disease_head = nn.Linear(hidden, n_dis)
        self.disease_head.weight.data.copy_(tensors["disease_head.weight"])
        self.disease_head.bias.data.copy_(tensors["disease_head.bias"])

        self.bert = backbone.bert.to(self.device).eval()
        self.disease_emb.to(self.device).eval()
        self.disease_head.to(self.device).eval()

        self.vocab = set(self.tokenizer.get_vocab())
        self._cls = self.tokenizer.cls_token_id
        self._sep = self.tokenizer.sep_token_id
        self._pad = self.tokenizer.pad_token_id

    # ------------------------------------------------------------------ helpers
    def clean_terms(self, go_terms: Iterable[str]) -> List[str]:
        """Keep GO IDs known to the model, de-duplicate, sort, truncate."""
        terms = sorted({t for t in go_terms if t in self.vocab and t.startswith("GO:")})
        return terms[: self.max_terms]

    def _slot_index(self, disease: Optional[str]) -> int:
        if disease is None:
            return self.unknown_index
        if disease not in self.diseases:
            raise ValueError(f"unknown disease '{disease}'. Choose from: {', '.join(self.diseases)}")
        return self.diseases.index(disease)

    # ------------------------------------------------------------------ main API
    @torch.no_grad()
    def predict(self, genes: Sequence[Iterable[str]], disease: Optional[str] = None,
                batch_size: int = 128) -> Prediction:
        """
        genes   : one iterable of GO IDs per gene, e.g. [["GO:0005739", "GO:0006915"], ...]
        disease : None  -> disease slot set to "unknown" (use this for the disease scores);
                  a category name -> condition the gene embedding on that disease.
        """
        slot = self._slot_index(disease)
        cleaned = [self.clean_terms(g) for g in genes]
        n, n_dis, hidden = len(cleaned), len(self.diseases), self.disease_emb.embedding_dim
        logits = np.full((n, n_dis), np.nan, dtype=np.float32)
        emb = np.full((n, hidden), np.nan, dtype=np.float32)
        n_terms = np.array([len(t) for t in cleaned])

        order = sorted((i for i in range(n) if cleaned[i]), key=lambda i: len(cleaned[i]))
        word_emb = self.bert.embeddings.word_embeddings
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            # position 1 holds a placeholder that is replaced by the disease-slot embedding
            ids = [torch.tensor([self._cls, self._pad]
                                + self.tokenizer.convert_tokens_to_ids(cleaned[i]) + [self._sep])
                   for i in idx]
            ids = pad_sequence(ids, batch_first=True, padding_value=self._pad).to(self.device)
            attention = (ids != self._pad).long()
            attention[:, 1] = 1
            inputs = word_emb(ids)
            inputs[:, 1, :] = self.disease_emb(torch.full((len(idx),), slot, device=self.device))
            hidden_states = self.bert(inputs_embeds=inputs, attention_mask=attention)[0]

            batch_logits = self.disease_head(hidden_states[:, 1, :])
            go_mask = torch.zeros_like(ids, dtype=torch.bool)
            for row, i in enumerate(idx):
                go_mask[row, 2:2 + len(cleaned[i])] = True
            weights = go_mask.unsqueeze(-1).float()
            pooled = (hidden_states * weights).sum(1) / weights.sum(1).clamp(min=1)

            logits[idx] = batch_logits.float().cpu().numpy()
            emb[idx] = pooled.float().cpu().numpy()

        scores = 1.0 / (1.0 + np.exp(-logits))
        return Prediction(self.diseases, scores, logits, emb, n_terms)
