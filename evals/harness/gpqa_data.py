"""Shared GPQA-Diamond item construction (must match gen.py)."""
import csv, os, random
def gpqa_rows(data_dir):
    """data_dir: folder that contains gpqa/gpqa_diamond.csv (same as EVALS_DATA in gen.py)."""
    rows = list(csv.DictReader(open(os.path.join(data_dir, "gpqa/gpqa_diamond.csv"))))
    out = []
    for i, r in enumerate(rows):
        ch = [r["Correct Answer"], r["Incorrect Answer 1"], r["Incorrect Answer 2"], r["Incorrect Answer 3"]]
        perm = list(range(4)); random.Random(i).shuffle(perm)
        opts = [ch[p].strip() for p in perm]; gold = "ABCD"[perm.index(0)]
        q = ("Answer the following multiple choice question. The last line of your response should be of the following format: "
             "'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering.\n\n"
             + r["Question"].strip() + "\n\n" + "\n".join(f"{L}) {o}" for L, o in zip("ABCD", opts)))
        out.append((f"gpqa_{i}", q, gold))
    return out
