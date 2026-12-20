from typing import Any, Dict, List, Optional
import sacrebleu
from rouge_score import rouge_scorer
import numpy as np


def compute_metrics(
    hypotheses: List[str],
    references: List[str],
    include_semantic: bool = False
) -> Dict[str, Any]:
    """Compute standard SLT evaluation metrics: BLEU 1-4, chrF, and ROUGE-L.
    
    Args:
        hypotheses: List of predicted target sentences.
        references: List of gold target reference sentences.
        include_semantic: Whether to compute embedding cosine similarity.
        
    Returns:
        Dictionary containing metric scores and sacrebleu signatures.
    """
    if len(hypotheses) != len(references):
        raise ValueError(f"Mismatch: {len(hypotheses)} hypotheses vs {len(references)} references")
    
    if len(hypotheses) == 0:
        return {"count": 0, "bleu_4": 0.0, "chrf": 0.0, "rouge_l": 0.0}

    # Normalize whitespace
    hyps_clean = [h.strip() for h in hypotheses]
    refs_clean = [r.strip() for r in references]

    # SacreBLEU metrics instances
    bleu_obj = sacrebleu.metrics.BLEU()
    chrf_obj = sacrebleu.metrics.CHRF()
    
    bleu_score = bleu_obj.corpus_score(hyps_clean, [refs_clean])
    chrf_score = chrf_obj.corpus_score(hyps_clean, [refs_clean])

    # ROUGE
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    r1_scores, r2_scores, rl_scores = [], [], []
    for hyp, ref in zip(hyps_clean, refs_clean):
        scores = scorer.score(ref, hyp)
        r1_scores.append(scores["rouge1"].fmeasure)
        r2_scores.append(scores["rouge2"].fmeasure)
        rl_scores.append(scores["rougeL"].fmeasure)

    results: Dict[str, Any] = {
        "count": len(hyps_clean),
        "bleu_1": round(bleu_score.precisions[0], 2) if len(bleu_score.precisions) > 0 else 0.0,
        "bleu_2": round(bleu_score.precisions[1], 2) if len(bleu_score.precisions) > 1 else 0.0,
        "bleu_3": round(bleu_score.precisions[2], 2) if len(bleu_score.precisions) > 2 else 0.0,
        "bleu_4": round(bleu_score.score, 2),
        "bleu_signature": str(bleu_obj.get_signature()),
        "chrf": round(chrf_score.score, 2),
        "chrf_signature": str(chrf_obj.get_signature()),
        "rouge_1": round(float(np.mean(r1_scores)) * 100, 2),
        "rouge_2": round(float(np.mean(r2_scores)) * 100, 2),
        "rouge_l": round(float(np.mean(rl_scores)) * 100, 2),
    }

    return results


def compute_retrieval_recall(
    sim_matrix: np.ndarray,
    top_k: tuple = (1, 5, 10)
) -> Dict[str, float]:
    """Compute Recall@K for video-to-text retrieval evaluation (Stage A).
    
    Args:
        sim_matrix: (N, N) similarity matrix where sim_matrix[i, j] is similarity
                    between video i and text j. Correct match is diagonal i == j.
        top_k: Tuple of K values.
        
    Returns:
        Dictionary of Recall@K percentages.
    """
    n = sim_matrix.shape[0]
    ranks = np.argsort(-sim_matrix, axis=1)  # Descending sort
    recalls = {}
    for k in top_k:
        correct = 0
        for i in range(n):
            if i in ranks[i, :k]:
                correct += 1
        recalls[f"recall@{k}"] = round((correct / n) * 100.0, 2)
    return recalls
