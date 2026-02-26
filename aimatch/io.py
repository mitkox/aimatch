from __future__ import annotations

import json
from pathlib import Path

from .models import MatchPrediction, RawProfile


def load_profiles_jsonl(path: str | Path) -> list[RawProfile]:
    src = Path(path)
    profiles: list[RawProfile] = []
    with src.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            texts = _read_texts(item)
            profile_id = str(item.get("id", item.get("profile_id")))
            metadata = item.get("metadata", {})
            profiles.append(RawProfile(profile_id=profile_id, texts=texts, metadata=metadata))
    return profiles


def load_ground_truth(path: str | Path) -> dict[str, str | None]:
    src = Path(path)
    truth: dict[str, str | None] = {}
    with src.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            query_id = str(item.get("query_id", item.get("id")))
            if query_id is None:
                raise ValueError("Ground truth rows require query_id or id.")
            candidate_id = item.get("candidate_id")
            truth[query_id] = str(candidate_id) if candidate_id is not None else None
    return truth


def save_predictions_jsonl(path: str | Path, predictions: list[MatchPrediction]) -> None:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as handle:
        for pred in predictions:
            row = {
                "query_id": pred.query_id,
                "candidate_id": pred.candidate_id,
                "score": pred.score,
                "abstained": pred.abstained,
                "debug": pred.debug,
            }
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def load_predictions_jsonl(path: str | Path) -> list[MatchPrediction]:
    src = Path(path)
    results: list[MatchPrediction] = []
    with src.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            results.append(
                MatchPrediction(
                    query_id=str(item["query_id"]),
                    candidate_id=(str(item["candidate_id"]) if item.get("candidate_id") else None),
                    score=float(item.get("score", 0.0)),
                    abstained=bool(item.get("abstained", False)),
                    debug=item.get("debug", {}),
                )
            )
    return results


def _read_texts(item: dict) -> list[str]:
    if "texts" in item and isinstance(item["texts"], list):
        return [str(t) for t in item["texts"]]
    if "text" in item:
        return [str(item["text"])]
    if "posts" in item and isinstance(item["posts"], list):
        return [str(t) for t in item["posts"]]
    return []

