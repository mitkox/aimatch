from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable

from .extract import HeuristicExtractor
from .models import ExtractedProfile, RawProfile, ReasonedMatch, SearchHit
from .reason import HeuristicReasoner
from .text import join_texts, normalize_tokens, tokenize


class LLMClientError(RuntimeError):
    pass


@dataclass(frozen=True)
class OpenAICompatibleConfig:
    base_url: str = "http://localhost:8000/v1"
    model: str = "mitko"
    api_key: str | None = None
    timeout_seconds: float = 30.0
    temperature: float = 0.0
    max_tokens: int = 400


class OpenAICompatibleClient:
    def __init__(self, config: OpenAICompatibleConfig) -> None:
        self.config = config

    def chat_json(self, *, system_prompt: str, user_prompt: str) -> dict:
        url = self.config.base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        raw = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url=url,
            data=raw,
            method="POST",
            headers=self._headers(),
        )
        try:
            with urllib.request.urlopen(req, timeout=self.config.timeout_seconds) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise LLMClientError(f"LLM HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise LLMClientError(f"LLM connection error: {exc}") from exc

        try:
            decoded = json.loads(body)
            content = decoded["choices"][0]["message"]["content"]
        except Exception as exc:  # noqa: BLE001
            raise LLMClientError(f"Invalid LLM response envelope: {body[:200]}") from exc

        return _extract_json_object(content)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers


class LLMExtractor:
    def __init__(
        self,
        client: OpenAICompatibleClient,
        *,
        max_tags: int = 12,
        max_concurrency: int = 8,
        fallback: HeuristicExtractor | None = None,
    ) -> None:
        self.client = client
        self.max_tags = max_tags
        self.max_concurrency = max(1, max_concurrency)
        self.fallback = fallback if fallback is not None else HeuristicExtractor(max_tags=max_tags)

    def fit(self, profiles: list[RawProfile]) -> None:
        self.fallback.fit(profiles)

    def batch_extract(
        self,
        profiles: list[RawProfile],
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> dict[str, ExtractedProfile]:
        if self.max_concurrency <= 1 or len(profiles) <= 1:
            out: dict[str, ExtractedProfile] = {}
            total = len(profiles)
            for idx, profile in enumerate(profiles, 1):
                out[profile.profile_id] = self.extract(profile)
                if progress_callback is not None:
                    progress_callback(idx, total)
            return out

        total = len(profiles)
        done = 0
        out: dict[str, ExtractedProfile] = {}
        with ThreadPoolExecutor(max_workers=self.max_concurrency) as pool:
            futures = {pool.submit(self.extract, profile): profile.profile_id for profile in profiles}
            for future in as_completed(futures):
                profile_id = futures[future]
                out[profile_id] = future.result()
                done += 1
                if progress_callback is not None:
                    progress_callback(done, total)
        return out

    def extract(self, profile: RawProfile) -> ExtractedProfile:
        text = join_texts(profile.texts)
        if not text.strip():
            return ExtractedProfile(profile_id=profile.profile_id, summary="", tags=(), fingerprint="")

        system = (
            "You extract identity-style descriptors from social/profile text. "
            "Respond with compact JSON only."
        )
        user = (
            "Given the profile text, return JSON with keys: summary (string), tags (array of short strings), "
            "fingerprint (space-separated keywords). Keep tags focused on stable interests/activities.\n\n"
            f"Profile ID: {profile.profile_id}\n"
            f"Text:\n{text}\n"
        )

        try:
            parsed = self.client.chat_json(system_prompt=system, user_prompt=user)
            return self._normalize(profile.profile_id, parsed)
        except Exception:  # noqa: BLE001
            return self.fallback.extract(profile)

    def _normalize(self, profile_id: str, item: dict) -> ExtractedProfile:
        summary = str(item.get("summary", "")).strip()
        raw_tags = item.get("tags", [])
        tags: list[str] = []
        if isinstance(raw_tags, list):
            for x in raw_tags:
                if isinstance(x, str):
                    token = " ".join(normalize_tokens(tokenize(x)))
                    if token:
                        tags.append(token)
        tags = tags[: self.max_tags]

        fingerprint_src = str(item.get("fingerprint", "")).strip()
        if not fingerprint_src:
            fingerprint_src = " ".join(tags)
        fp_tokens = normalize_tokens(tokenize(fingerprint_src))
        fingerprint = " ".join(fp_tokens[: max(32, self.max_tags * 4)])
        if not summary:
            summary = ", ".join(tags[:8])
        return ExtractedProfile(
            profile_id=profile_id,
            summary=summary,
            tags=tuple(tags),
            fingerprint=fingerprint,
        )


class LLMReasoner:
    def __init__(
        self,
        client: OpenAICompatibleClient,
        *,
        abstain_threshold: float = 0.55,
        fallback: HeuristicReasoner | None = None,
    ) -> None:
        self.client = client
        self.abstain_threshold = abstain_threshold
        self.fallback = fallback if fallback is not None else HeuristicReasoner(abstain_threshold=abstain_threshold)

    def choose(
        self,
        query: ExtractedProfile,
        hits: list[SearchHit],
        candidate_index: dict[str, ExtractedProfile],
    ) -> ReasonedMatch:
        if not hits:
            return ReasonedMatch(query_id=query.profile_id, candidate_id=None, confidence=0.0)

        shortlist: list[dict] = []
        for hit in hits:
            cand = candidate_index[hit.candidate_id]
            shortlist.append(
                {
                    "candidate_id": cand.profile_id,
                    "search_score": round(hit.score, 6),
                    "summary": cand.summary,
                    "tags": list(cand.tags[:12]),
                }
            )

        system = (
            "You compare a query profile to candidate profiles and choose best match. "
            "Respond with JSON only."
        )
        user = (
            "Return JSON: {candidate_id: string|null, confidence: number 0..1, rationale: string}. "
            "Choose null if evidence is weak.\n\n"
            f"Query profile:\n"
            f"- id: {query.profile_id}\n"
            f"- summary: {query.summary}\n"
            f"- tags: {list(query.tags)}\n\n"
            f"Candidates:\n{json.dumps(shortlist, ensure_ascii=True)}\n"
        )

        try:
            parsed = self.client.chat_json(system_prompt=system, user_prompt=user)
            return self._normalize(query.profile_id, parsed, hits)
        except Exception:  # noqa: BLE001
            return self.fallback.choose(query, hits, candidate_index)

    def _normalize(self, query_id: str, item: dict, hits: list[SearchHit]) -> ReasonedMatch:
        valid_ids = {h.candidate_id for h in hits}
        candidate_id = item.get("candidate_id")
        if candidate_id is not None:
            candidate_id = str(candidate_id)
        if candidate_id not in valid_ids:
            candidate_id = None

        confidence_raw = item.get("confidence", 0.0)
        try:
            confidence = float(confidence_raw)
        except Exception:  # noqa: BLE001
            confidence = 0.0
        confidence = max(0.0, min(1.0, confidence))
        rationale = str(item.get("rationale", "")).strip()

        if candidate_id is None or confidence < self.abstain_threshold:
            return ReasonedMatch(
                query_id=query_id,
                candidate_id=None,
                confidence=confidence,
                evidence={"best_candidate": candidate_id, "llm_rationale": rationale[:240]},
            )
        return ReasonedMatch(
            query_id=query_id,
            candidate_id=candidate_id,
            confidence=confidence,
            evidence={"llm_rationale": rationale[:240]},
        )


def _extract_json_object(text: str) -> dict:
    # vLLM models sometimes include extra prose around JSON. We parse first object.
    start = text.find("{")
    if start < 0:
        raise LLMClientError("LLM output did not contain JSON object.")
    depth = 0
    end = -1
    for i, ch in enumerate(text[start:], start=start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i
                break
    if end < 0:
        raise LLMClientError("LLM output contained incomplete JSON object.")
    block = text[start : end + 1]
    try:
        value = json.loads(block)
    except json.JSONDecodeError as exc:
        raise LLMClientError(f"Failed to parse JSON object from LLM output: {block[:200]}") from exc
    if not isinstance(value, dict):
        raise LLMClientError("Expected JSON object from LLM output.")
    return value
