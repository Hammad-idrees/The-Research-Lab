"""Score a human-reviewed claim match matrix. Run: python score_claims.py reviewed_claims.json"""

import argparse
import json
from pathlib import Path


def score(review):
    references = review["reference_claims"]
    claims = review["conclusion_claims"]
    if not isinstance(references, dict) or not references:
        raise ValueError("Provide reference claim IDs and their text.")
    if not isinstance(claims, list):
        raise ValueError("Provide conclusion claims as a list.")

    covered = set()
    supported = 0
    for claim in claims:
        matches = claim["matched_reference_ids"]
        if not isinstance(matches, list) or any(key not in references for key in matches):
            raise ValueError(f"Invalid matches for claim: {claim['text']}")
        supported += bool(matches)
        covered.update(matches)

    precision = supported / len(claims) if claims else 0.0
    recall = len(covered) / len(references)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return supported, covered, precision, recall, f1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    args = parser.parse_args()
    review = json.loads(args.review.read_text(encoding="utf-8"))
    supported, covered, precision, recall, f1 = score(review)
    for claim in review["conclusion_claims"]:
        matches = ", ".join(claim["matched_reference_ids"]) or "unmatched"
        print(f"{claim['text']} -> {matches}")
    print(f"Precision: {supported}/{len(review['conclusion_claims'])} ({precision:.1%})")
    print(f"Recall: {len(covered)}/{len(review['reference_claims'])} ({recall:.1%})")
    print(f"F1: {f1:.1%}")
