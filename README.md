# DiseaseGO

DiseaseGO is a disease-aware Gene Ontology (GO) foundation model. Given the GO
annotations of a gene, one forward pass returns

- a **disease-relevance score** for each of 24 Disease Ontology categories, and
- a 1024-d **gene embedding** that can be used as a feature in downstream models.

No expression or genetic data are needed. This repository contains the inference
code and the disease-specific GO sets; it lets you run the trained model on your
own genes.

## Installation

```bash
conda create -n diseasego python=3.10
conda activate diseasego
pip install -r requirements.txt
```

```

Download the DiseaseGO weights (`diseasego.safetensors`, 326 MB) from
[Google Drive](https://drive.google.com/drive/folders/1U3GnPn9gtEDn8AKbU3WcNNsLnGrbBhka?usp=sharing)
and put the file in the `weights/` folder of this repository:

```
DiseaseGO/
└── weights/
    └── diseasego.safetensors
```

If you keep the file somewhere else, pass its location with `--weights /path/to/diseasego.safetensors`.

The pretrained GoBERT backbone is downloaded automatically from Hugging Face
([MM-YY-WW/GoBERT](https://huggingface.co/MM-YY-WW/GoBERT)) the first time you run
the model. To use a local copy, pass `--gobert /path/to/GoBERT`.

## Quick start

```bash
python predict.py --input examples/example_genes.tsv --output scores.csv
```

`scores.csv` has one row per gene and one column per disease category:

| gene | n_go_terms_used | Alzheimer_disease | Parkinson_disease | ... |
|---|---|---|---|---|
| 1600014C10Rik | 8 | 0.250 | 0.661 | ... |

Scores lie in [0, 1]; higher means more relevant to that category.

## Input

**Option 1 – genes with their GO terms** (`--input`). One gene per line, a gene
name, a tab, then GO IDs separated by spaces:

```
1600014C10Rik	GO:0005739 GO:0005783 GO:0005829 GO:0006914 GO:0006915
1700012B09Rik	GO:0036064 GO:0060271 GO:0097546
```

**Option 2 – gene symbols plus a GO annotation file** (`--genes` and `--gaf`).
`--genes` is a text file with one gene symbol per line; `--gaf` is a GO annotation
file such as `goa_human.gaf.gz` from the
[GO Consortium](https://current.geneontology.org/products/pages/downloads.html):

```bash
python predict.py --genes my_genes.txt --gaf goa_human.gaf.gz --output scores.csv
```

Notes on how GO terms are handled:

- Use the annotations as they appear in the annotation file; they do not need to
  be propagated to ancestor terms.
- GO IDs that are not in the model vocabulary (47,729 terms) are ignored.
- Terms are sorted by GO ID and the first 47 are used (`--max-terms` changes this).
- Genes with no usable GO term get empty rows.

## Gene embeddings

```bash
python predict.py --input examples/example_genes.tsv --output scores.csv --embeddings emb.npz
```

```python
import numpy as np
data = np.load("emb.npz")
data["genes"], data["embeddings"]   # (n_genes,), (n_genes, 1024)
```

The embedding is the mean of the contextual GO-token representations. By default
the disease slot is set to "unknown", which gives one disease-agnostic embedding
per gene. Add `--disease <category>` to condition the embedding on a disease.

## Ranking pathways for a disease

`score_pathways.py` ranks gene sets by the mean DiseaseGO score of their member
genes for one disease category (scores are averaged before the sigmoid):

```bash
python score_pathways.py --gmt my_pathways.gmt --gaf goa_human.gaf.gz \
    --disease inflammatory_bowel_disease --output pathways.csv
```

Gene names in the GMT file must match those in the annotation source.

## Python API

```python
from diseasego import DiseaseGO

model = DiseaseGO("weights/diseasego.safetensors")
pred = model.predict([
    ["GO:0005739", "GO:0005783", "GO:0005829", "GO:0006914", "GO:0006915"],
    ["GO:0036064", "GO:0060271", "GO:0097546"],
])
pred.diseases     # 24 category names
pred.scores       # array [n_genes, 24], values in [0, 1]
pred.logits       # the same scores before the sigmoid
pred.embeddings   # array [n_genes, 1024]
```

## Disease categories

Alzheimer_disease, Parkinson_disease, amyotrophic_lateral_sclerosis, cancer,
cardiovascular_system_disease, cerebrovascular_disease,
chronic_lower_respiratory_disease, diabetes_mellitus,
disease_of_cellular_proliferation, disease_of_metabolism, eye_disease,
heart_disease, hematopoietic_system_disease, immune_system_disease,
infectious_disease, inflammatory_bowel_disease, integumentary_system_disease,
kidney_disease, liver_disease, multiple_sclerosis,
musculoskeletal_system_disease, neurodegenerative_disease,
reproductive_system_disease, schizophrenia.

The disease-specific GO set of each category is in
`data/disease_go_sets/<category>.txt` (one GO ID per line).

## Citation

If you use DiseaseGO, please cite our paper **[TODO: add reference]** and GoBERT:

```bibtex
@inproceedings{miao2025gobert,
  title={GoBERT: Gene Ontology Graph Informed BERT for Universal Gene Function Prediction},
  author={Miao, Yuwei and Guo, Yuzhi and Ma, Hehuan and Yan, Jingquan and Jiang, Feng and Liao, Rui and Huang, Junzhou},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={39},
  number={1},
  pages={622--630},
  year={2025}
}
```
