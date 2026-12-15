#!/usr/bin/env python
"""Rank gene sets (pathways) by their relevance to one disease category.

A pathway's score is the mean DiseaseGO score (before the sigmoid) of its member
genes for the chosen disease. No expression data are used.

Example
-------
python score_pathways.py --gmt examples/example_pathways.gmt \
    --input examples/example_genes.tsv \
    --disease inflammatory_bowel_disease --output pathways.csv

Gene GO annotations come from --input (GENE<TAB>GO terms) or from --gaf.
Gene names in the GMT file must match the names in that annotation source.
"""
import argparse
import sys

import numpy as np
import pandas as pd

from diseasego import DiseaseGO, read_gaf, read_gene_go, read_gmt
from diseasego.model import DEFAULT_GOBERT, DEFAULT_MAX_TERMS


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gmt", required=True, help="gene sets in GMT format")
    ap.add_argument("--disease", required=True, help="one of the 24 disease categories")
    ap.add_argument("--input", help="gene GO annotations: GENE<TAB>GO:... GO:...")
    ap.add_argument("--gaf", help="GO annotation file (GAF, may be .gz)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--min-genes", type=int, default=1, help="minimum scored genes per pathway")
    ap.add_argument("--weights", default="weights/diseasego.safetensors")
    ap.add_argument("--gobert", default=DEFAULT_GOBERT)
    ap.add_argument("--max-terms", type=int, default=DEFAULT_MAX_TERMS)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    if args.input:
        names, terms = read_gene_go(args.input)
        gene_go = dict(zip(names, terms))
    elif args.gaf:
        gene_go = read_gaf(args.gaf)
    else:
        sys.exit("Give --input or --gaf so that genes can be mapped to GO terms.")

    pathways = read_gmt(args.gmt)
    genes = sorted({g for members in pathways.values() for g in members if g in gene_go})
    if not genes:
        sys.exit("None of the pathway genes were found in the annotation source.")

    model = DiseaseGO(args.weights, gobert=args.gobert, device=args.device, max_terms=args.max_terms)
    if args.disease not in model.diseases:
        sys.exit(f"Unknown disease '{args.disease}'. Choose from:\n  " + "\n  ".join(model.diseases))
    pred = model.predict([gene_go[g] for g in genes], batch_size=args.batch_size)
    column = pred.logits[:, model.diseases.index(args.disease)]
    gene_score = {g: s for g, s in zip(genes, column) if not np.isnan(s)}

    rows = []
    for name, members in pathways.items():
        scored = [gene_score[g] for g in members if g in gene_score]
        if len(scored) >= args.min_genes:
            rows.append((name, float(np.mean(scored)), len(scored), len(members)))
    table = pd.DataFrame(rows, columns=["pathway", "score", "n_genes_scored", "n_genes"])
    table = table.sort_values("score", ascending=False).reset_index(drop=True)
    table.insert(0, "rank", table.index + 1)
    table.to_csv(args.output, index=False, float_format="%.6g")
    print(f"{len(table)} pathways ranked for {args.disease} -> {args.output}")


if __name__ == "__main__":
    main()
