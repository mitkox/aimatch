import unittest

from aimatch.llm import LLMExtractor, LLMReasoner, OpenAICompatibleClient, OpenAICompatibleConfig
from aimatch.metrics import best_recall_at_precision, evaluate_curve
from aimatch.models import ExtractedProfile, RawProfile, SearchHit
from aimatch.pipeline import AIMatchConfig, AIMatchPipeline


def _profiles() -> tuple[list[RawProfile], list[RawProfile], dict[str, str | None]]:
    candidates = [
        RawProfile("c1", ["tokyo ramen food walks camera alley"]),
        RawProfile("c2", ["python transformer cuda gpu neural network"]),
        RawProfile("c3", ["alps glacier crampons ridge climbing trail"]),
        RawProfile("c4", ["pixel art roguelike procedural dungeon game jam"]),
    ]
    queries = [
        RawProfile("q1", ["python neural gpu tuning with cuda"]),
        RawProfile("q2", ["tokyo noodle alley and ramen photos"]),
        RawProfile("q3", ["glacier ridge climb with crampons"]),
        RawProfile("q4", ["pixel art roguelike balancing dungeon"]),
        RawProfile("q5", ["fixed income treasury yield curve"]),
    ]
    truth = {
        "q1": "c2",
        "q2": "c1",
        "q3": "c3",
        "q4": "c4",
        "q5": None,
    }
    return queries, candidates, truth


class PipelineTests(unittest.TestCase):
    def test_pipeline_synthetic_direct(self) -> None:
        queries, candidates, truth = _profiles()
        pipeline = AIMatchPipeline(
            AIMatchConfig(
                search_top_k=4,
                reason_top_k=4,
                abstain_threshold=0.55,
                decision_threshold=0.50,
                calibration="direct",
            )
        )
        predictions = pipeline.run(queries=queries, candidates=candidates)
        by_id = {p.query_id: p for p in predictions}

        self.assertEqual(by_id["q1"].candidate_id, "c2")
        self.assertEqual(by_id["q2"].candidate_id, "c1")
        self.assertEqual(by_id["q3"].candidate_id, "c3")
        self.assertEqual(by_id["q4"].candidate_id, "c4")
        self.assertIsNone(by_id["q5"].candidate_id)
        self.assertTrue(by_id["q5"].abstained)

        points = evaluate_curve(predictions, truth)
        best = best_recall_at_precision(points, min_precision=0.95)
        self.assertIsNotNone(best)
        assert best is not None
        self.assertGreaterEqual(best.recall, 0.75)

    def test_pipeline_synthetic_swiss(self) -> None:
        queries, candidates, _ = _profiles()
        pipeline = AIMatchPipeline(
            AIMatchConfig(
                search_top_k=4,
                reason_top_k=4,
                abstain_threshold=0.55,
                decision_threshold=0.50,
                calibration="swiss",
                tournament_rounds=6,
            )
        )
        predictions = pipeline.run(queries=queries, candidates=candidates)
        by_id = {p.query_id: p for p in predictions}
        self.assertEqual(by_id["q1"].candidate_id, "c2")
        self.assertIsNone(by_id["q5"].candidate_id)

    def test_llm_extractor_falls_back_when_endpoint_unreachable(self) -> None:
        client = OpenAICompatibleClient(
            OpenAICompatibleConfig(base_url="http://127.0.0.1:1/v1", model="mitko", timeout_seconds=0.1)
        )
        extractor = LLMExtractor(client)
        profiles = [RawProfile("x1", ["python cuda transformer"])]
        extractor.fit(profiles)
        out = extractor.extract(profiles[0])
        self.assertEqual(out.profile_id, "x1")
        self.assertTrue(len(out.tags) > 0)

    def test_llm_reasoner_falls_back_when_endpoint_unreachable(self) -> None:
        client = OpenAICompatibleClient(
            OpenAICompatibleConfig(base_url="http://127.0.0.1:1/v1", model="mitko", timeout_seconds=0.1)
        )
        reasoner = LLMReasoner(client, abstain_threshold=0.5)
        query = ExtractedProfile(profile_id="q", summary="gpu", tags=("gpu",), fingerprint="gpu cuda")
        cands = {
            "c1": ExtractedProfile(profile_id="c1", summary="gpu cuda", tags=("gpu", "cuda"), fingerprint="gpu cuda")
        }
        hit = SearchHit(candidate_id="c1", score=0.9)
        out = reasoner.choose(query, [hit], cands)
        self.assertEqual(out.candidate_id, "c1")


if __name__ == "__main__":
    unittest.main()
