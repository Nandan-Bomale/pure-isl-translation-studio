import pytest
from src.eval.metrics import compute_metrics, compute_retrieval_recall
import numpy as np


def test_perfect_translation():
    refs = ["the weather is nice today", "she went to the market"]
    hyps = ["the weather is nice today", "she went to the market"]
    results = compute_metrics(hyps, refs)
    
    assert results["count"] == 2
    assert results["bleu_4"] == pytest.approx(100.0, rel=1e-2)
    assert results["chrf"] == pytest.approx(100.0, rel=1e-2)
    assert results["rouge_l"] == pytest.approx(100.0, rel=1e-2)


def test_empty_hypotheses():
    results = compute_metrics([], [])
    assert results["count"] == 0
    assert results["bleu_4"] == 0.0


def test_retrieval_recall():
    # 4 items, diagonal is correct
    sim_matrix = np.array([
        [1.0, 0.2, 0.1, 0.0],
        [0.3, 0.9, 0.4, 0.1],
        [0.1, 0.2, 0.8, 0.5],
        [0.1, 0.4, 0.2, 0.7]
    ])
    recalls = compute_retrieval_recall(sim_matrix, top_k=(1, 2))
    assert recalls["recall@1"] == 100.0
    assert recalls["recall@2"] == 100.0
