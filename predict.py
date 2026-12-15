#!/usr/bin/env python
"""Disease-relevance scores and gene embeddings for your own genes.

Examples
--------
# genes given directly with their GO terms
python predict.py --input examples/example_genes.tsv --output scores.csv

# genes given as symbols, GO terms looked up in a GO annotation file
python predict.py --genes my_genes.txt --gaf goa_human.gaf.gz --output scores.csv

# also save the 1024-d gene embeddings
python predict.py --input examples/example_genes.tsv --output scores.csv --embeddings emb.npz
"""
import argparse
import sys

import numpy as np
import pandas as pd

from diseasego import DiseaseGO, read_gaf, read_gene_go, read_gene_list
from diseasego.model import DEFAULT_GOBERT, DEFAULT_MAX_TERMS


def load_genes(args):
    if args.input:
        return read_gene_go(args.input)
    if not (args.genes and args.gaf):
        sys.exit("Give either --input, or --genes together with --gaf.")
    gene_go = read_gaf(args.gaf)
    names = read_gene_list(args.genes)
    return names, [sorted(gene_go.get(g, ())) for g in names]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", help="file with one gene per line: GENE<TAB>GO:... GO:...")
    ap.add_argument("--genes", help="file with one gene symbol per line (needs --gaf)")
    ap.add_argument("--gaf", help="GO annotation file (GAF, may be .gz) used to look up --genes")
    ap.add_argument("--output", required=True, help="CSV of disease-relevance scores")
    ap.add_argument("--embeddings", help="optional .npz file for the gene embeddings")
    ap.add_argument("--disease", default=None,
                    help="condition the embeddings on this disease category (default: unknown)")
    ap.add_argument("--logits", action="store_true", help="write pre-sigmoid scores instead of [0,1] scores")
    ap.add_argument("--weights", default="weights/diseasego.safetensors")
    ap.add_argument("--gobert", default=DEFAULT_GOBERT, help="GoBERT backbone (Hugging Face name or local folder)")
    ap.add_argument("--max-terms", type=int, default=DEFAULT_MAX_TERMS)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    names, terms = load_genes(args)
    model = DiseaseGO(args.weights, gobert=args.gobert, device=args.device, max_terms=args.max_terms)

    # Disease scores are always read with the disease slot set to "unknown".
    pred = model.predict(terms, disease=None, batch_size=args.batch_size)
    values = pred.logits if args.logits else pred.scores
    table = pd.DataFrame(values, columns=pred.diseases)
    table.insert(0, "n_go_terms_used", pred.n_terms)
    table.insert(0, "gene", names)
    table.to_csv(args.output, index=False, float_format="%.6g")

    missing = int((pred.n_terms == 0).sum())
    print(f"{len(names)} genes -> {args.output}")
    if missing:
        print(f"  {missing} genes had no GO term known to the model; their rows are empty.")

    if args.embeddings:
        emb = pred.embeddings
        if args.disease is not None:
            emb = model.predict(terms, disease=args.disease, batch_size=args.batch_size).embeddings
        np.savez_compressed(args.embeddings, genes=np.array(names), embeddings=emb)
        print(f"embeddings {emb.shape} -> {args.embeddings}")


if __name__ == "__main__":
    main()
