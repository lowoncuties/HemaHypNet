"""Lineage trees for the 14 classes, derived from Fig. 1 of the manuscript.

Each tree is a parent map rooted at the hematopoietic stem cell (HSC). Nodes that
are not classes (progenitors, band eosinophil/basophil, monoblast, ...) only
contribute to distances. Tree distance = number of edges between two nodes.
TREE_MAIN attaches the umbrella classes Blast and Immature_wbc to the root;
TREE_ALT (sensitivity analysis) places Blast under the myeloid progenitor and
Immature_wbc under the myeloblast.
"""
import numpy as np

TREE_MAIN = {
    "HSC": None,
    "LymphoidProgenitor": "HSC", "Lymphoblast": "LymphoidProgenitor",
    "Lymphocyte": "Lymphoblast", "Lymphocyte_atypical": "Lymphocyte",
    "MyeloidProgenitor": "HSC", "Myeloblast": "MyeloidProgenitor",
    "Promyelocyte": "Myeloblast", "Myelocyte": "Promyelocyte", "Metamyelocyte": "Myelocyte",
    "Neutrophil_band": "Metamyelocyte", "Neutrophil": "Neutrophil_band",
    "BandEosinophil": "Metamyelocyte", "Eosinophil": "BandEosinophil",
    "BandBasophil": "Metamyelocyte", "Basophil": "BandBasophil",
    "Monoblast": "Myeloblast", "Promonocyte": "Monoblast", "Monocyte": "Promonocyte",
    "Proerythroblast": "MyeloidProgenitor", "Erythroblast": "Proerythroblast",
    "Blast": "HSC", "Immature_wbc": "HSC",
}
TREE_ALT = dict(TREE_MAIN, Blast="MyeloidProgenitor", Immature_wbc="Myeloblast")


def _path_to_root(node, parent):
    path = [node]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    return path


def tree_distance(a, b, parent):
    pa, pb = _path_to_root(a, parent), _path_to_root(b, parent)
    common = set(pa) & set(pb)
    lca = next(n for n in pa if n in common)
    return pa.index(lca) + pb.index(lca)


def lineage_lca_is_root(a, b, parent):
    pa, pb = _path_to_root(a, parent), _path_to_root(b, parent)
    common = set(pa) & set(pb)
    return next(n for n in pa if n in common) == "HSC"


def distance_matrix(classes, parent=TREE_MAIN):
    return np.array([[tree_distance(a, b, parent) for b in classes] for a in classes], dtype=np.float64)


if __name__ == "__main__":
    from common import CLASSES
    for name, tree in (("main", TREE_MAIN), ("alt", TREE_ALT)):
        D = distance_matrix(CLASSES, tree)
        assert (D == D.T).all() and (np.diag(D) == 0).all()
        print(name, "max distance", D.max())
        print("  Myelocyte-Metamyelocyte", D[CLASSES.index("Myelocyte"), CLASSES.index("Metamyelocyte")],
              "Blast-Neutrophil", D[CLASSES.index("Blast"), CLASSES.index("Neutrophil")],
              "Blast-Myeloblast", D[CLASSES.index("Blast"), CLASSES.index("Myeloblast")])
