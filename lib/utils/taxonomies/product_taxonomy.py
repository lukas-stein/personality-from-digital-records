from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Iterable, Tuple, Callable
import re
import pandas as pd
import math
from collections import defaultdict
import numpy as np


PATH_SEP = " > "

@dataclass(eq=False)
class CategoryNode:
    """A node in the taxonomy tree."""
    name: str
    parent: Optional["CategoryNode"] = None
    id: Optional[str] = None
    children: Dict[str, "CategoryNode"] = field(default_factory=dict)
    # Optional embedding attached to this node (commonly used on leaves)
    embedding: Optional[List[float]] = None

    # --- Convenience properties ---
    @property
    def level(self) -> int:
        """Root = 1 (top-level category), then 2, 3, ..."""
        lvl = 1
        cur = self.parent
        while cur is not None:
            lvl += 1
            cur = cur.parent
        return lvl

    @property
    def path(self) -> List[str]:
        parts = []
        cur = self
        while cur is not None:
            parts.append(cur.name)
            cur = cur.parent
        return list(reversed(parts))

    @property
    def path_ids(self) -> List[str]:
        parts = []
        cur = self
        while cur is not None:
            parts.append(cur.id)
            cur = cur.parent
        return list(reversed(parts))

    def path_str(self, sep: str = PATH_SEP) -> str:
        return sep.join(self.path)

    def iter_children(self) -> Iterable["CategoryNode"]:
        return self.children.values()

    def iter_descendants(self) -> Iterable["CategoryNode"]:
        for child in self.children.values():
            yield child
            yield from child.iter_descendants()

    def iter_leaves(self) -> Iterable["CategoryNode"]:
        """
        Yield all leaf nodes under this node (including self if it is a leaf).
        """
        if len(self.children) == 0:
            yield self
            return
        for child in self.children.values():
            yield from child.iter_leaves()

    def leaves(self) -> List["CategoryNode"]:
        """
        Return a list of all leaf nodes under this node.
        """
        return list(self.iter_leaves())

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0

    def __hash__(self) -> int:
        # Identity-based hashing so nodes can be used as keys in caches
        return id(self)


class CategoryIndex:
    """
    Holds the taxonomy tree + fast lookups by id and path.
    Build with CategoryIndex.from_text(...).
    """
    def __init__(self) -> None:
        self._roots: Dict[str, CategoryNode] = {}
        self._by_id: Dict[str, CategoryNode] = {}
        self._by_path: Dict[Tuple[str, ...], CategoryNode] = {}
        # Track a common embedding dimension (if embeddings are attached)
        self._embedding_dim: Optional[int] = None
        # Caches for hierarchy operations
        self._leaves_under_cache: Dict[CategoryNode, List[CategoryNode]] = {}
        self._ancestors_cache: Dict[CategoryNode, List[CategoryNode]] = {}
        self._leaf_id_list: Optional[List[str]] = None

    # ---------------- Parsing ----------------
    @classmethod
    def from_text(cls, raw_text: str) -> "CategoryIndex":
        """Parse taxonomy TXT content (Shopify or Google-style) into a tree index."""
        idx = cls()
        line_re_google = re.compile(r"^\s*(\d+)\s*-\s*(.+?)\s*$")
        line_re_shopify = re.compile(
            r"^\s*gid://shopify/TaxonomyCategory/([A-Za-z0-9\-]+)\s*:\s*(.+?)\s*$"
        )

        for raw_line in raw_text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            cat_id_str: Optional[str] = None
            path_str: Optional[str] = None

            m_shopify = line_re_shopify.match(line)
            if m_shopify:
                cat_id_str = m_shopify.group(1)
                path_str = m_shopify.group(2)
            else:
                m_google = line_re_google.match(line)
                if m_google:
                    cat_id_str = str(m_google.group(1))
                    path_str = m_google.group(2)
                else:
                    # Be forgiving: skip malformed lines
                    continue

            parts = [p.strip() for p in path_str.split(">")]

            # Build / fetch nodes along the path
            parent = None
            for depth, part in enumerate(parts):
                key = tuple(parts[: depth + 1])

                if key in idx._by_path:
                    node = idx._by_path[key]
                else:
                    if parent is None:
                        node = idx._roots.get(part)
                        if node is None:
                            node = CategoryNode(name=part, parent=None)
                            idx._roots[part] = node
                    else:
                        node = parent.children.get(part)
                        if node is None:
                            node = CategoryNode(name=part, parent=parent)
                            parent.children[part] = node

                    idx._by_path[key] = node

                parent = node

            # The line's id belongs to the last path component
            leaf = parent
            if leaf is not None:
                leaf.id = cat_id_str
                idx._by_id[cat_id_str] = leaf

        return idx

    # ---------------- Lookups ----------------
    def get_by_id(self, cat_id: str) -> Optional[CategoryNode]:
        return self._by_id.get(cat_id)

    def get_by_path(self, path_str: str) -> Optional[CategoryNode]:
        parts = tuple(p.strip() for p in path_str.split(PATH_SEP))
        return self._by_path.get(parts)

    # ---------------- Iteration helpers ----------------
    def iter_roots(self) -> Iterable[CategoryNode]:
        return self._roots.values()

    def children_of_id(self, cat_id: str) -> Iterable[CategoryNode]:
        node = self.get_by_id(cat_id)
        return node.iter_children() if node else []

    def children_of_path(self, path_str: str) -> Iterable[CategoryNode]:
        node = self.get_by_path(path_str)
        return node.iter_children() if node else []

    def iter_leaves(self) -> Iterable[CategoryNode]:
        for node in self._by_path.values():
            if node.is_leaf:
                yield node
    
    def iter_nodes(self) -> Iterable[CategoryNode]:
        for node in self._by_path.values():
            yield node

    # ---------------- ADD: hierarchy utilities ----------------
    def _ancestors(self, node: CategoryNode) -> List[CategoryNode]:
        """
        Returns [node, parent, grandparent, ..., root], cached.
        """
        if node in self._ancestors_cache:
            return self._ancestors_cache[node]
        path: List[CategoryNode] = []
        cur: Optional[CategoryNode] = node
        while cur is not None:
            path.append(cur)
            cur = cur.parent
        self._ancestors_cache[node] = path
        return path

    def ancestors_of_id(self, cat_id: str) -> List[CategoryNode]:
        node = self.get_by_id(cat_id)
        if node is None:
            raise KeyError(f"No category with id {cat_id}")
        return self._ancestors(node)

    def _compute_leaves_under(self, node: CategoryNode) -> List[CategoryNode]:
        """
        Post-order collection of leaf descendants under node, cached.
        """
        if node in self._leaves_under_cache:
            return self._leaves_under_cache[node]
        leaves: List[CategoryNode] = []
        if node.is_leaf:
            leaves.append(node)
        else:
            for ch in node.iter_children():
                leaves.extend(self._compute_leaves_under(ch))
        self._leaves_under_cache[node] = leaves
        return leaves

    def leaves_under_node(self, node: CategoryNode) -> List[CategoryNode]:
        return self._compute_leaves_under(node)

    def leaves_under_id(self, cat_id: str) -> List[CategoryNode]:
        node = self.get_by_id(cat_id)
        if node is None:
            raise KeyError(f"No category with id {cat_id}")
        return self._compute_leaves_under(node)

    def lca_nodes(self, a: CategoryNode, b: CategoryNode) -> Optional[CategoryNode]:
        """
        Lowest Common Ancestor via ancestor-set intersection.
        Depth <= 7 in your taxonomy, so this O(depth) method is fine.
        """
        A = set(self._ancestors(a))
        for x in self._ancestors(b):
            if x in A:
                return x
        return None

    def lca_by_id(self, id_a: str, id_b: str) -> Optional[CategoryNode]:
        a = self.get_by_id(id_a)
        b = self.get_by_id(id_b)
        if a is None or b is None:
            return None
        return self.lca_nodes(a, b)

    def tree_distance_by_id(self, id_a: str, id_b: str) -> int:
        """
        dist(i,j) = depth(i) + depth(j) - 2*depth(LCA(i,j))
        Here we use node.level (root=1), so subtract 2*(level(lca)-1) equivalently.
        """
        a = self.get_by_id(id_a)
        b = self.get_by_id(id_b)
        if a is None or b is None:
            raise KeyError(f"Invalid ids: {id_a}, {id_b}")
        lca = self.lca_nodes(a, b)
        if lca is None:
            # disjoint forest edge-case; treat as far apart
            return (a.level - 1) + (b.level - 1)
        return (a.level - 1) + (b.level - 1) - 2 * (lca.level - 1)

    # ---------------- ADD: class list helpers ----------------
    def leaf_id_list(self) -> List[str]:
        """
        Stable list of leaf ids (class order). Useful for building dense targets.
        """
        if self._leaf_id_list is None:
            self._leaf_id_list = [n.id for n in self.iter_leaves() if n.id is not None]
        return self._leaf_id_list

    def label_to_index(self, leaf_ids: Optional[List[str]] = None) -> Dict[str, int]:
        """
        Map leaf_id -> class index [0..C-1] in the order returned by leaf_id_list()
        or a provided leaf_ids list.
        """
        ids = leaf_ids if leaf_ids is not None else self.leaf_id_list()
        return {cid: i for i, cid in enumerate(ids)}

    # ---------------- ADD: neighborhood within radius ----------------
    def neighbor_leaf_ids_within_radius(self, true_id: str, radius: int = 4) -> Dict[str, int]:
        """Return {neighbor_leaf_id: tree_distance} for all leaves within a given
        tree-distance radius of the true leaf (including itself at distance 0)."""
        node = self.get_by_id(true_id)
        if node is None:
            raise KeyError(f"No category with id {true_id}")
        if not node.is_leaf:
            # you can allow internal nodes, but typical training uses leaves
            raise ValueError(
                f"neighbor_leaf_ids_within_radius expects a leaf id, got non-leaf {true_id}"
            )

        out: Dict[str, int] = {true_id: 0}
        path = self._ancestors(node)  # [self, parent, grandparent, ..., root]
        # walk up; for ancestor 'a' at height h, collect leaves in all child subtrees except the on-path child
        for a_idx in range(1, len(path)):  # skip 0 (self)
            a = path[a_idx]
            d_up = a_idx  # going up from leaf to ancestor
            if d_up > radius:
                break
            child_on_path = path[a_idx - 1]
            # all leaves under 'a' but not under the on-path child
            leaves_other = set(self.leaves_under_node(a)) - set(
                self.leaves_under_node(child_on_path)
            )
            for leaf_node in leaves_other:
                d = d_up + (leaf_node.level - a.level)
                if d <= radius and leaf_node.id is not None:
                    # keep the minimum distance if multiple paths (shouldn't happen in a tree)
                    out[leaf_node.id] = min(out.get(leaf_node.id, 10**9), d)
        return out

    # ---------------- ADD: soft target builders ----------------
    def soft_target_for_id(
        self,
        true_id: str,
        *,
        beta: float = 0.8,
        radius: Optional[int] = 4,
        leaf_ids: Optional[List[str]] = None,
        sparse: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Build a soft target distribution centered on 'true_id'."""
        ids = leaf_ids if leaf_ids is not None else self.leaf_id_list()
        label2idx = {cid: i for i, cid in enumerate(ids)}

        if radius is None:
            # dense over all leaves (slower but simple)
            dists = np.array(
                [self.tree_distance_by_id(true_id, cid) for cid in ids], dtype=np.float32
            )
            weights = np.exp(-beta * dists)
            weights /= weights.sum() if weights.sum() > 0 else 1.0
            if sparse:
                nz = np.nonzero(weights > 0)[0]
                return nz.astype(np.int64), weights[nz]
            else:
                return np.arange(len(ids), dtype=np.int64), weights

        # sparse neighborhood within radius
        neigh = self.neighbor_leaf_ids_within_radius(true_id, radius=radius)  # {leaf_id: dist}
        idxs: List[int] = []
        vals: List[float] = []
        for cid, dist in neigh.items():
            w = math.exp(-beta * float(dist))
            idxs.append(label2idx[cid])
            vals.append(w)
        vals_arr = np.asarray(vals, dtype=np.float32)
        vals_arr = vals_arr / (vals_arr.sum() if vals_arr.sum() > 0 else 1.0)
        return np.asarray(idxs, dtype=np.int64), vals_arr

    def batch_dense_soft_targets(
        self,
        true_ids: List[str],
        *,
        beta: float = 0.8,
        radius: Optional[int] = 4,
        leaf_ids: Optional[List[str]] = None,
        dtype: str = "float32",
    ) -> np.ndarray:
        """
        Build a dense [B, C] soft-target matrix for a batch of 'true_ids'.
        Uses a sparse neighborhood per row and densifies into a matrix.
        """
        ids = leaf_ids if leaf_ids is not None else self.leaf_id_list()
        C = len(ids)
        T = np.zeros((len(true_ids), C), dtype=dtype)
        for i, y in enumerate(true_ids):
            idxs, vals = self.soft_target_for_id(
                y, beta=beta, radius=radius, leaf_ids=ids, sparse=True
            )
            T[i, idxs] = vals
        return T

    # ---------------- Embeddings ----------------
    def _validate_and_set_dim(self, vector: Iterable[float]) -> List[float]:
        values = [float(x) for x in vector]
        if len(values) == 0:
            raise ValueError("Embedding must be non-empty")
        if self._embedding_dim is None:
            self._embedding_dim = len(values)
        elif len(values) != self._embedding_dim:
            raise ValueError(
                f"All embeddings must have the same dimension {self._embedding_dim}, got {len(values)}"
            )
        return values

    def set_embedding_for_id(
        self, cat_id: str, embedding: Iterable[float], *, normalize: bool = True
    ) -> None:
        node = self.get_by_id(cat_id)
        if node is None:
            raise KeyError(f"No category with id {cat_id}")
        values = self._validate_and_set_dim(embedding)
        if normalize:
            norm = math.sqrt(sum(x * x for x in values))
            if norm == 0.0:
                raise ValueError("Embedding norm is zero after normalization attempt")
            values = [x / norm for x in values]
        node.embedding = values

    def set_embedding_for_path(
        self, path_str: str, embedding: Iterable[float], *, normalize: bool = True
    ) -> None:
        node = self.get_by_path(path_str)
        if node is None:
            raise KeyError(f"No category with path '{path_str}'")
        values = self._validate_and_set_dim(embedding)
        if normalize:
            norm = math.sqrt(sum(x * x for x in values))
            if norm == 0.0:
                raise ValueError("Embedding norm is zero after normalization attempt")
            values = [x / norm for x in values]
        node.embedding = values

    def bulk_set_embeddings_by_id(
        self, mapping: Dict[str, Iterable[float]], *, normalize: bool = True
    ) -> None:
        for cat_id, emb in mapping.items():
            self.set_embedding_for_id(cat_id, emb, normalize=normalize)

    # ---------------- Search ----------------
    def search(
        self,
        query: str,
        *,
        in_names: bool = True,
        in_paths: bool = True,
        max_results: Optional[int] = None,
    ) -> List[CategoryNode]:
        """
        Case-insensitive substring search over names and/or full paths.
        Returns nodes (deduplicated).
        """
        q = query.lower()
        hits: List[CategoryNode] = []

        # Prefer deterministic order: by level then path
        all_nodes = sorted(
            self._by_path.values(),
            key=lambda n: (n.level, n.path_str),
        )

        seen = set()
        for n in all_nodes:
            name_hit = in_names and q in n.name.lower()
            path_hit = in_paths and q in n.path_str.lower()
            if name_hit or path_hit:
                if id(n) not in seen:
                    hits.append(n)
                    seen.add(id(n))
                if max_results is not None and len(hits) >= max_results:
                    break
        return hits

    # ---------------- Tabular export ----------------
    def to_dataframe(self, *, include_embeddings: bool = False) -> pd.DataFrame:
        """
        Build a tidy table of categories.
        Columns: id, name, full_path, level, parent_id
        If include_embeddings=True, adds 'is_leaf' and 'embedding' columns.
        """
        rows = []
        for node in self._by_path.values():
            row = {
                "id": node.id,
                "name": node.name,
                "full_path": node.path_str,
                "level": node.level,
                "parent_id": node.parent.id if node.parent else None,
            }
            if include_embeddings:
                row["is_leaf"] = node.is_leaf
                row["embedding"] = node.embedding if node.embedding is not None else None
            rows.append(row)
        df = pd.DataFrame(rows).drop_duplicates(subset=["full_path"]).sort_values(
            ["level", "full_path"], kind="stable"
        )
        # Ensure id and parent_id are string dtype (allows <NA>)
        if "id" in df.columns:
            try:
                df["id"] = df["id"].astype("string")
            except Exception:
                pass
        if "parent_id" in df.columns:
            try:
                df["parent_id"] = df["parent_id"].astype("string")
            except Exception:
                pass
        return df

    # ---------------- Tabular import ----------------
    @classmethod
    def from_dataframe(cls, df: pd.DataFrame) -> "CategoryIndex":
        """
        Rebuild a taxonomy from a DataFrame previously produced by to_dataframe.
        If the DataFrame includes an 'embedding' column, embeddings are attached
        to the corresponding nodes (commonly leaves).
        """
        required_cols = {"name", "full_path", "level", "parent_id", "id"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"DataFrame missing required columns: {sorted(missing)}")

        has_embedding = "embedding" in df.columns

        # Deterministic build order
        df_sorted = df.drop_duplicates(subset=["full_path"]).sort_values(
            ["level", "full_path"], kind="stable"
        )

        idx = cls()

        for _, row in df_sorted.iterrows():
            full_path = str(row["full_path"])
            parts = [p.strip() for p in full_path.split(PATH_SEP)]

            parent = None
            for depth, part in enumerate(parts):
                key = tuple(parts[: depth + 1])
                if key in idx._by_path:
                    node = idx._by_path[key]
                else:
                    if parent is None:
                        node = idx._roots.get(part)
                        if node is None:
                            node = CategoryNode(name=part, parent=None)
                            idx._roots[part] = node
                    else:
                        node = parent.children.get(part)
                        if node is None:
                            node = CategoryNode(name=part, parent=parent)
                            parent.children[part] = node
                    idx._by_path[key] = node
                parent = node

            # Assign id to the last component when present (string ids)
            leaf = parent
            raw_id = row["id"]
            if leaf is not None and pd.notna(raw_id):
                cat_id_str = str(raw_id)
                leaf.id = cat_id_str
                idx._by_id[cat_id_str] = leaf

            if has_embedding and leaf is not None:
                emb = row["embedding"]
                if emb is not None and not (isinstance(emb, float) and math.isnan(emb)):
                    # Accept list-like; do not normalize because we expect it stored as-is
                    values = idx._validate_and_set_dim(emb)
                    leaf.embedding = values

        return idx

    # ---------------- Nearest neighbors ----------------
    def nearest_neighbors(
        self,
        query_embedding: Iterable[float],
        *,
        k: int = 5,
        metric: str = "cosine",
        include_non_leaf: bool = False,
        return_scores: bool = True,
    ) -> List[Tuple[CategoryNode, float]]:
        """Find the closest k leaf nodes (with embeddings) to the given query embedding."""
        values = self._validate_and_set_dim(query_embedding)
        if metric not in {"cosine", "euclidean"}:
            raise ValueError("metric must be 'cosine' or 'euclidean'")

        # For cosine, normalize query
        if metric == "cosine":
            qnorm = math.sqrt(sum(x * x for x in values))
            if qnorm == 0.0:
                raise ValueError("Query embedding has zero norm")
            q = [x / qnorm for x in values]
        else:
            q = values

        candidates: List[Tuple[CategoryNode, float]] = []
        nodes_iter = self.iter_nodes() if include_non_leaf else self.iter_leaves()
        for node in nodes_iter:
            if node.embedding is None:
                continue
            e = node.embedding
            if metric == "cosine":
                # embeddings stored normalized (by default); safe regardless
                sim = sum(a * b for a, b in zip(q, e))
                candidates.append((node, sim))
            else:
                dist = math.sqrt(sum((a - b) * (a - b) for a, b in zip(q, e)))
                candidates.append((node, dist))

        if not candidates:
            return []

        if metric == "cosine":
            # Higher is better
            candidates.sort(key=lambda t: t[1], reverse=True)
        else:
            # Lower is better
            candidates.sort(key=lambda t: t[1])

        return candidates[: max(0, k)]

