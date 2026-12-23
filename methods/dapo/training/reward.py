"""Use job 25210's local answer verifier with DAPO scores."""

from math_verifier import is_correct


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    correct = bool(solution_str and ground_truth and is_correct(solution_str, ground_truth))
    return {"score": 1.0 if correct else -1.0, "acc": float(correct), "extra_info": {}}
