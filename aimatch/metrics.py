from __future__ import annotations

from dataclasses import dataclass

from .models import MatchPrediction


@dataclass(frozen=True)
class EvalPoint:
    threshold: float
    precision: float
    recall: float
    tpr: float
    fmr: float
    fpir: float
    tp: int
    fp: int
    fn: int
    accepted: int


def evaluate_curve(
    predictions: list[MatchPrediction],
    ground_truth: dict[str, str | None],
) -> list[EvalPoint]:
    thresholds = sorted({round(p.score, 6) for p in predictions}, reverse=True)
    if 0.0 not in thresholds:
        thresholds.append(0.0)
    return [_evaluate_at_threshold(predictions, ground_truth, t) for t in thresholds]


def best_recall_at_precision(points: list[EvalPoint], min_precision: float) -> EvalPoint | None:
    viable = [p for p in points if p.precision >= min_precision]
    if not viable:
        return None
    viable.sort(key=lambda p: (p.recall, -p.threshold), reverse=True)
    return viable[0]


def precision_from_rates(tpr: float, fmr: float, fpir: float, pi: float) -> float:
    numerator = pi * tpr
    denominator = pi * (tpr + fmr) + (1.0 - pi) * fpir
    if denominator <= 0.0:
        return 0.0
    return numerator / denominator


def _evaluate_at_threshold(
    predictions: list[MatchPrediction],
    ground_truth: dict[str, str | None],
    threshold: float,
) -> EvalPoint:
    tp = fp = fn = accepted = 0
    genuine_total = sum(1 for gt in ground_truth.values() if gt is not None)
    impostor_total = sum(1 for gt in ground_truth.values() if gt is None)
    wrong_on_genuine = 0
    fpir_count = 0

    for pred in predictions:
        gt = ground_truth.get(pred.query_id)
        is_accept = (not pred.abstained) and pred.score >= threshold and pred.candidate_id is not None
        if is_accept:
            accepted += 1
            if gt is not None and pred.candidate_id == gt:
                tp += 1
            else:
                fp += 1
                if gt is None:
                    fpir_count += 1
                else:
                    wrong_on_genuine += 1
        else:
            if gt is not None:
                fn += 1

    precision = tp / accepted if accepted > 0 else 0.0
    recall = tp / genuine_total if genuine_total > 0 else 0.0
    tpr = recall
    fmr = wrong_on_genuine / genuine_total if genuine_total > 0 else 0.0
    fpir = fpir_count / impostor_total if impostor_total > 0 else 0.0
    return EvalPoint(
        threshold=threshold,
        precision=precision,
        recall=recall,
        tpr=tpr,
        fmr=fmr,
        fpir=fpir,
        tp=tp,
        fp=fp,
        fn=fn,
        accepted=accepted,
    )

