import os
import re
import json
import shutil
import zipfile
import subprocess
import sys
from pathlib import Path

from eval_faithfulness import load_relations_info

WORK_ROOT = Path("/kaggle/working")
REPO_DIR = WORK_ROOT / "RNNLogic"
TARGET_COMMIT = "c890b02"
INPUT_ROOT = Path("/kaggle/input")
DATA_WORK_ROOT = WORK_ROOT / "work_data"

REQUIRED_SPLIT_FILES = [
    "T.txt",
    "V.txt",
    "S_I.txt",
    "S_M.txt",
    "relations.dict",
    "valid_examples_scores.tsv",
    "test_examples_scores.tsv",
]


def prepare_rnnlogic_workdir(split_name: str, raw_dir: Path) -> Path:
    """
    Create zero-leakage RNNLogic data folder using ONLY T.txt and V.txt,
    expanding every forward triple (h, r, t) with its inverse (t, !r, h)
    so KnowledgeGraph.relation2adjacency[R..2R-1] is populated identically
    to official DeepGraphLearning/RNNLogic datasets.
    S_I.txt and S_M.txt are NEVER referenced here.
    """
    out_dir = DATA_WORK_ROOT / split_name
    out_dir.mkdir(parents=True, exist_ok=True)

    rel2id, id2rel, num_fwd_rel, num_dir_rel = load_relations_info(raw_dir / "relations.dict")

    # Write standardized 2*R relations.dict (id\tname)
    rel_lines = [f"{rid}\t{id2rel[rid]}" for rid in range(num_dir_rel)]
    (out_dir / "relations.dict").write_text("\n".join(rel_lines) + "\n", encoding="utf-8")

    entities = set()

    def _expand_and_write(src_name: str, dst_name: str):
        seen = set()
        out_lines = []
        for ln in (raw_dir / src_name).read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            h, r, t = re.split(r"\s+", ln)[:3]
            if r not in rel2id:
                raise KeyError(f"Relation '{r}' in {src_name} not found in relations.dict")
            rid = rel2id[r]
            entities.add(h)
            entities.add(t)

            # Forward / given triple
            if (h, r, t) not in seen:
                seen.add((h, r, t))
                out_lines.append(f"{h}\t{r}\t{t}")

            # Reciprocal triple
            inv_rid = (rid + num_fwd_rel) if rid < num_fwd_rel else (rid - num_fwd_rel)
            inv_r = id2rel[inv_rid]
            if (t, inv_r, h) not in seen:
                seen.add((t, inv_r, h))
                out_lines.append(f"{t}\t{inv_r}\t{h}")

        (out_dir / dst_name).write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    _expand_and_write("T.txt", "train.txt")
    _expand_and_write("V.txt", "valid.txt")

    # Dummy test.txt = valid.txt so KnowledgeGraph.__init__ never touches S_I/S_M
    shutil.copyfile(out_dir / "valid.txt", out_dir / "test.txt")

    # KnowledgeGraph.__init__ strictly parses `id\tentity`
    ent_lines = [f"{i}\t{e}" for i, e in enumerate(sorted(entities))]
    (out_dir / "entities.dict").write_text("\n".join(ent_lines) + "\n", encoding="utf-8")

    mined_src = raw_dir / "mined_rules.txt"
    if mined_src.exists():
        shutil.copyfile(mined_src, out_dir / "mined_rules.txt")

    return out_dir
