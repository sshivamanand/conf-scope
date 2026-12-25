"""How far does publication year alone get you on the original dataset?"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).parent
DATA = ROOT.parent / "server/data"


def main():
    years, labels = [], []
    for label in ("acl", "conll", "iclr", "rejected"):
        for path in sorted((DATA / label).glob("*.json")):
            years.append(json.loads(path.read_text())["metadata"].get("year") or 0)
            labels.append(label)
    x, y = np.array(years).reshape(-1, 1), np.array(labels)

    # Same split settings as server/models/train_model.py (row order differs).
    accs = []
    for seed in range(20):
        a, b, ya, yb = train_test_split(x, y, test_size=0.2, random_state=seed, stratify=y)
        accs.append(accuracy_score(yb, DecisionTreeClassifier().fit(a, ya).predict(b)))
    result = {
        "papers": len(y),
        "majority_accuracy": max(Counter(labels).values()) / len(y),
        "year_only_accuracy_mean": float(np.mean(accs)),
        "year_only_accuracy_std": float(np.std(accs)),
        "rejected_before_2016": float((x[y == "rejected"] < 2016).mean()),
        "conference_before_2016": float((x[y != "rejected"] < 2016).mean()),
    }
    print(json.dumps(result, indent=2))
    out = ROOT / "results/old_data_audit.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
