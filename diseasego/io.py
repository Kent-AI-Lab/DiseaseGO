"""Reading gene / GO-annotation / gene-set files."""
import gzip
from collections import defaultdict
from typing import Dict, List, Set, Tuple


def _open(path: str):
    return gzip.open(path, "rt") if str(path).endswith(".gz") else open(path)


def read_gene_go(path: str) -> Tuple[List[str], List[List[str]]]:
    """One gene per line. Either

        GENE<TAB>GO:0005739 GO:0006915 ...
    or just
        GO:0005739 GO:0006915 ...

    GO IDs may be separated by spaces, commas or semicolons.
    Lines without a gene name are named line_1, line_2, ...
    """
    names, terms = [], []
    with _open(path) as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "\t" in line:
                name, rest = line.split("\t", 1)
            elif line.startswith("GO:"):
                name, rest = f"line_{n}", line
            else:
                parts = line.split(None, 1)
                name, rest = parts[0], (parts[1] if len(parts) > 1 else "")
            gos = [t for t in rest.replace(",", " ").replace(";", " ").split() if t.startswith("GO:")]
            names.append(name.strip())
            terms.append(gos)
    return names, terms


def read_gaf(path: str, skip_not: bool = True) -> Dict[str, Set[str]]:
    """Gene symbol -> GO IDs from a GO annotation file (GAF 2.x, optionally .gz),
    e.g. goa_human.gaf from https://current.geneontology.org/products/pages/downloads.html
    """
    gene_go: Dict[str, Set[str]] = defaultdict(set)
    with _open(path) as f:
        for line in f:
            if line.startswith("!"):
                continue
            col = line.rstrip("\n").split("\t")
            if len(col) < 5:
                continue
            if skip_not and "NOT" in col[3]:
                continue
            gene_go[col[2]].add(col[4])
    return gene_go


def read_gene_list(path: str) -> List[str]:
    with _open(path) as f:
        return [line.strip().split()[0] for line in f if line.strip() and not line.startswith("#")]


def read_gmt(path: str) -> Dict[str, List[str]]:
    """Gene sets in GMT format: NAME<TAB>DESCRIPTION<TAB>GENE1<TAB>GENE2..."""
    sets = {}
    with _open(path) as f:
        for line in f:
            col = line.rstrip("\n").split("\t")
            if len(col) >= 3:
                sets[col[0]] = [g for g in col[2:] if g]
    return sets
