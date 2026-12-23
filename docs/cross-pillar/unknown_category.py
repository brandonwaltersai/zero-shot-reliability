"""How often the complaint classifier accepts a category it was never taught.

Run from a checkout of ai-service-delivery with its requirements installed:
    python /path/to/unknown_category.py
Nothing in that repository is changed. Each category is left out of training once, then its
complaints in the test split are scored with the released review rule. No setting is fitted.
"""

import json
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, ".")
from scripts.assess_reliability import model, reviewable
from src.app import LOW_CONFIDENCE_THRESHOLD
from src.train import DATA_PATH, RANDOM_SEED

data = pd.read_csv(DATA_PATH)
train, test = train_test_split(data, test_size=0.2, stratify=data["label"], random_state=RANDOM_SEED)
results = {}
for left_out in sorted(data["label"].unique()):
    known = train[train["label"] != left_out]
    fitted = model().fit(known["narrative"], known["label"])
    unknown = test[test["label"] == left_out]
    confidence = fitted.predict_proba(unknown["narrative"]).max(1)
    accepted = reviewable(fitted, unknown["narrative"], confidence) >= LOW_CONFIDENCE_THRESHOLD
    results[left_out] = {
        "n": len(unknown),
        "accepted": int(accepted.sum()),
        "accepted_at_0.90_or_more": int((accepted & (confidence >= 0.9)).sum()),
    }
print(json.dumps(results, indent=1))
