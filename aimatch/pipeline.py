from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import sys
import time
from typing import Callable

from .calibration import DirectConfidenceCalibrator, SwissTournamentCalibrator
from .embed import SparseTfidfEmbedder
from .extract import HeuristicExtractor
from .llm import LLMExtractor, LLMReasoner, OpenAICompatibleClient, OpenAICompatibleConfig
from .models import ExtractedProfile, MatchPrediction, RawProfile, ReasonedMatch, SearchHit
from .reason import HeuristicReasoner
from .search import top_k_candidates


@dataclass(frozen=True)
class AIMatchConfig:
    search_top_k: int = 100
    reason_top_k: int = 15
    abstain_threshold: float = 0.55
    decision_threshold: float = 0.50
    calibration: str = "direct"  # direct | swiss
    tournament_rounds: int = 15
    extractor_backend: str = "heuristic"  # heuristic | llm
    reasoner_backend: str = "heuristic"  # heuristic | llm
    llm_base_url: str = "http://localhost:8000/v1"
    llm_model: str = "mitko"
    llm_api_key: str | None = None
    llm_timeout_seconds: float = 30.0
    llm_temperature: float = 0.0
    llm_max_tokens: int = 400
    llm_max_concurrency: int = 8
    activity_log: bool = False
    activity_log_every: int = 25


class AIMatchPipeline:
    def __init__(self, config: AIMatchConfig | None = None) -> None:
        self.config = config if config is not None else AIMatchConfig()
        heuristic_extractor = HeuristicExtractor()
        heuristic_reasoner = HeuristicReasoner(abstain_threshold=self.config.abstain_threshold)
        llm_client = self._build_llm_client()

        self.extractor = heuristic_extractor
        self.reasoner = heuristic_reasoner
        if self.config.extractor_backend == "llm":
            self.extractor = LLMExtractor(
                llm_client,
                max_tags=heuristic_extractor.max_tags,
                max_concurrency=self.config.llm_max_concurrency,
                fallback=heuristic_extractor,
            )
        if self.config.reasoner_backend == "llm":
            self.reasoner = LLMReasoner(
                llm_client,
                abstain_threshold=self.config.abstain_threshold,
                fallback=heuristic_reasoner,
            )

        self.embedder = SparseTfidfEmbedder()
        self.calibrator = self._build_calibrator()

    def run(
        self,
        queries: list[RawProfile],
        candidates: list[RawProfile],
    ) -> list[MatchPrediction]:
        start_all = time.perf_counter()
        self._log(
            f"Run started: queries={len(queries)} candidates={len(candidates)} "
            f"extractor={self.config.extractor_backend} reasoner={self.config.reasoner_backend} "
            f"llm_max_concurrency={self.config.llm_max_concurrency}"
        )
        if not queries:
            self._log("Run finished: no queries provided.")
            return []
        if not candidates:
            self._log("Run finished: no candidates provided.")
            return [
                MatchPrediction(
                    query_id=q.profile_id,
                    candidate_id=None,
                    score=0.0,
                    abstained=True,
                    debug={"reason": "no_candidates"},
                )
                for q in queries
            ]

        t0 = time.perf_counter()
        self._log("Stage fit: building extractor corpus statistics.")
        self.extractor.fit(candidates + queries)
        self._log(f"Stage fit complete in {time.perf_counter() - t0:.2f}s.")

        t0 = time.perf_counter()
        self._log("Stage extract(candidates) started.")
        extracted_candidates = self.extractor.batch_extract(
            candidates,
            progress_callback=self._make_progress_callback("extract(candidates)"),
        )
        self._log(f"Stage extract(candidates) complete in {time.perf_counter() - t0:.2f}s.")

        t0 = time.perf_counter()
        self._log("Stage extract(queries) started.")
        extracted_queries = self.extractor.batch_extract(
            queries,
            progress_callback=self._make_progress_callback("extract(queries)"),
        )
        self._log(f"Stage extract(queries) complete in {time.perf_counter() - t0:.2f}s.")

        t0 = time.perf_counter()
        self._log("Stage search started.")
        candidate_docs = {cid: item.fingerprint for cid, item in extracted_candidates.items()}
        candidate_vectors = self.embedder.fit_transform(candidate_docs)

        reasoned_by_id: dict[str, ReasonedMatch] = {}
        search_cache: dict[str, list[SearchHit]] = {}
        reason_inputs: list[tuple[str, ExtractedProfile, list[SearchHit]]] = []
        search_progress = self._make_progress_callback("search")
        for query in queries:
            qx = extracted_queries[query.profile_id]
            qvec = self.embedder.transform(qx.fingerprint)
            hits = top_k_candidates(qvec, candidate_vectors, k=self.config.search_top_k)
            hits = hits[: self.config.reason_top_k]
            search_cache[query.profile_id] = hits
            reason_inputs.append((query.profile_id, qx, hits))
            if search_progress is not None:
                search_progress(len(reason_inputs), len(queries))
        self._log(f"Stage search complete in {time.perf_counter() - t0:.2f}s.")

        t0 = time.perf_counter()
        self._log("Stage reason started.")
        if (
            self.config.reasoner_backend == "llm"
            and self.config.llm_max_concurrency > 1
            and len(reason_inputs) > 1
        ):
            progress = self._make_progress_callback("reason")
            with ThreadPoolExecutor(max_workers=self.config.llm_max_concurrency) as pool:
                futures = {
                    pool.submit(self.reasoner.choose, qx, hits, extracted_candidates): query_id
                    for query_id, qx, hits in reason_inputs
                }
                done = 0
                for future in as_completed(futures):
                    query_id = futures[future]
                    try:
                        reasoned_by_id[query_id] = future.result()
                    except Exception as exc:  # noqa: BLE001
                        reasoned_by_id[query_id] = ReasonedMatch(
                            query_id=query_id,
                            candidate_id=None,
                            confidence=0.0,
                            evidence={"reason_error": str(exc)[:200]},
                        )
                    done += 1
                    if progress is not None:
                        progress(done, len(reason_inputs))
        else:
            progress = self._make_progress_callback("reason")
            for idx, (query_id, qx, hits) in enumerate(reason_inputs, 1):
                reasoned_by_id[query_id] = self.reasoner.choose(qx, hits, extracted_candidates)
                if progress is not None:
                    progress(idx, len(reason_inputs))
        self._log(f"Stage reason complete in {time.perf_counter() - t0:.2f}s.")

        reasoned: list[ReasonedMatch] = [reasoned_by_id[q.profile_id] for q in queries]

        t0 = time.perf_counter()
        self._log("Stage calibrate started.")
        calibrated_scores = self.calibrator.calibrate(reasoned)
        self._log(f"Stage calibrate complete in {time.perf_counter() - t0:.2f}s.")

        t0 = time.perf_counter()
        self._log("Stage assemble_predictions started.")
        predictions: list[MatchPrediction] = []
        for match in reasoned:
            score = calibrated_scores.get(match.query_id, 0.0)
            abstained = (
                match.candidate_id is None
                or score < self.config.decision_threshold
            )
            predictions.append(
                MatchPrediction(
                    query_id=match.query_id,
                    candidate_id=None if abstained else match.candidate_id,
                    score=score,
                    abstained=abstained,
                    debug={
                        "reason_confidence": match.confidence,
                        "evidence": match.evidence,
                        "search_hits": [
                            {"candidate_id": h.candidate_id, "score": h.score}
                            for h in search_cache[match.query_id][:5]
                        ],
                    },
                )
            )
        self._log(f"Stage assemble_predictions complete in {time.perf_counter() - t0:.2f}s.")
        self._log(f"Run complete in {time.perf_counter() - start_all:.2f}s.")
        return predictions

    def _build_calibrator(self) -> DirectConfidenceCalibrator | SwissTournamentCalibrator:
        if self.config.calibration == "swiss":
            return SwissTournamentCalibrator(rounds=self.config.tournament_rounds)
        return DirectConfidenceCalibrator()

    def _build_llm_client(self) -> OpenAICompatibleClient:
        return OpenAICompatibleClient(
            OpenAICompatibleConfig(
                base_url=self.config.llm_base_url,
                model=self.config.llm_model,
                api_key=self.config.llm_api_key,
                timeout_seconds=self.config.llm_timeout_seconds,
                temperature=self.config.llm_temperature,
                max_tokens=self.config.llm_max_tokens,
            )
        )

    def _log(self, message: str) -> None:
        if not self.config.activity_log:
            return
        stamp = time.strftime("%H:%M:%S")
        print(f"[aimatch {stamp}] {message}", file=sys.stderr, flush=True)

    def _make_progress_callback(self, stage: str) -> Callable[[int, int], None] | None:
        if not self.config.activity_log:
            return None
        every = max(1, self.config.activity_log_every)
        state = {"last": 0}

        def _callback(done: int, total: int) -> None:
            if done == total or done - state["last"] >= every:
                state["last"] = done
                self._log(f"{stage}: {done}/{total}")

        return _callback
