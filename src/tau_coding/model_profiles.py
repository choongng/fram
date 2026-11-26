"""Where Tau keeps measured per-model profiles, and how callers read them.

The measuring itself is :mod:`tau_ai.model_profile`; this module stores the
profiles as one JSON file under ``TAU_HOME`` (``model-profiles.json``), written
atomically, and offers :func:`read_model_profiles` for in-process callers. The
same JSON is what ``tau profile show --json`` prints for other programs.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeGuard

from tau_agent.messages import AssistantMessage, current_timestamp_ms
from tau_ai.model_profile import (
    DECODE_BUCKETS,
    AveragedValue,
    ModelProfile,
    ProfileKey,
    PromptCacheCounts,
    decode_bucket,
)
from tau_coding.catalog_loader import _atomic_write_text
from tau_coding.context_window import CHARS_PER_TOKEN
from tau_coding.paths import TauPaths

#: Version of the stored file and of ``tau profile show --json``.
MODEL_PROFILES_VERSION = 1
#: Tokens of evidence a chars-per-token ratio needs before it replaces the
#: default in an estimate: about a dozen ordinary replies, or one long thinking
#: turn. A heuristic; a few short replies can sit far from the model's real ratio.
MIN_TRUSTED_RATIO_WEIGHT = 4000


class ModelProfileStore:
    """The profiles file: load, update one profile, save atomically.

    Two processes updating the same file at once can lose one update (the
    later write wins); a profile is an estimate, so that costs one sample.
    """

    def __init__(self, path: Path) -> None:
        self.path = path

    @classmethod
    def at(cls, paths: TauPaths | None = None) -> ModelProfileStore:
        return cls((paths or TauPaths()).model_profiles_path)

    def load(self) -> dict[ProfileKey, ModelProfile]:
        """Every stored profile; an absent or unreadable file holds none."""
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        profiles: dict[ProfileKey, ModelProfile] = {}
        for item in data.get("profiles", []) if isinstance(data, dict) else []:
            try:
                profile = ModelProfile.from_json(item)
            except (KeyError, TypeError, ValueError):
                continue
            profiles[profile.key] = profile
        return profiles

    def get(self, key: ProfileKey) -> ModelProfile:
        """The stored profile for ``key``, or an empty one."""
        return self.load().get(key) or ModelProfile(key=key)

    def save(self, profiles: Iterable[ModelProfile]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(self.path, json.dumps(profiles_json(profiles), indent=2) + "\n")

    def put(self, profile: ModelProfile) -> None:
        """Store ``profile``, replacing the one with its key."""
        profiles = self.load()
        profiles[profile.key] = profile
        self.save(profiles.values())

    def record_response(self, key: ProfileKey, message: AssistantMessage) -> ModelProfile | None:
        """Fold one finished response into ``key``'s profile; None if it gave no samples."""
        profiles = self.load()
        current = profiles.get(key) or ModelProfile(key=key)
        updated = current.with_message(message, current_timestamp_ms())
        if updated is current:
            return None
        profiles[key] = updated
        self.save(profiles.values())
        return updated


def profiles_json(profiles: Iterable[ModelProfile]) -> dict[str, Any]:
    """The documented JSON document: ``{"version": 1, "profiles": [...]}``."""
    ordered = sorted(profiles, key=lambda p: (p.key.provider, p.key.model, p.key.endpoint))
    return {
        "version": MODEL_PROFILES_VERSION,
        "profiles": [profile.to_json() for profile in ordered],
    }


def read_model_profiles(
    *,
    provider: str | None = None,
    model: str | None = None,
    paths: TauPaths | None = None,
) -> list[ModelProfile]:
    """Stored profiles, optionally only one provider's and/or one model's."""
    return [
        profile
        for profile in ModelProfileStore.at(paths).load().values()
        if (provider is None or profile.key.provider == provider)
        and (model is None or profile.key.model == model)
    ]


@dataclass(frozen=True, slots=True)
class ModelSpeed:
    """How fast a model was measured to read and write, in tokens per second.

    Each is None until a measurement rests on `MIN_TRUSTED_RATIO_WEIGHT` tokens.
    """

    decode_tokens_per_second: float | None = None
    prefill_tokens_per_second: float | None = None


def measured_speed(
    model: str,
    *,
    provider: str | None = None,
    context_tokens: int = 0,
    paths: TauPaths | None = None,
) -> ModelSpeed:
    """The stored speeds of `model` (on `provider`, or any when None).

    Decode is the rate at `context_tokens` prompt tokens, else in the nearest
    bucket measured; among several endpoints or providers, the one with the
    most evidence wins. An absent or unreadable profiles file gives no speeds.
    """
    profiles = read_model_profiles(provider=provider, model=model, paths=paths)
    names = [name for name, _lower in DECODE_BUCKETS]
    want = names.index(decode_bucket(max(context_tokens, 0)))
    decodes = [
        (abs(names.index(bucket) - want), -value.weight, value.value)
        for profile in profiles
        for bucket, value in profile.decode_tokens_per_second.items()
        if bucket in names and trusted_ratio(value)
    ]
    prefills = [
        (-value.weight, value.value)
        for profile in profiles
        if trusted_ratio(value := profile.prefill_tokens_per_second)
    ]
    return ModelSpeed(
        decode_tokens_per_second=min(decodes)[2] if decodes else None,
        prefill_tokens_per_second=min(prefills)[1] if prefills else None,
    )


def trusted_ratio(value: AveragedValue | None) -> TypeGuard[AveragedValue]:
    """Whether a measured ratio rests on `MIN_TRUSTED_RATIO_WEIGHT` tokens."""
    return value is not None and value.value > 0 and value.weight >= MIN_TRUSTED_RATIO_WEIGHT


def context_chars_per_token(profile: ModelProfile | None) -> float:
    """Characters a token for context estimates: the measured combined ratio, once trusted."""
    value = profile.combined_chars_per_token if profile is not None else None
    return value.value if trusted_ratio(value) else CHARS_PER_TOKEN


def _stat(value: AveragedValue | None, unit: str) -> str:
    if value is None:
        return "-"
    return f"{value.value:.1f}{unit} (n={value.samples})"


def _cache(counts: PromptCacheCounts) -> str:
    total = counts.cached_tokens + counts.uncached_tokens
    if total == 0:
        return "-"
    if counts.cached_tokens == 0:
        # Many servers report no cache reads at all; 0% would read as a miss.
        return f"no cache reads reported (n={counts.requests})"
    return (
        f"{counts.cached_tokens * 100 / total:.0f}% of {total} prompt tokens cached "
        f"(n={counts.requests}, {counts.cold_requests} cold)"
    )


def format_profile(profile: ModelProfile) -> str:
    """A few human-readable lines for one profile."""
    key = profile.key
    decode = ", ".join(
        f"{bucket} {_stat(profile.decode_tokens_per_second.get(bucket), ' tok/s')}"
        for bucket, _lower in DECODE_BUCKETS
    )
    honoured = profile.max_tokens_honoured
    return "\n".join(
        [
            f"{key.provider}/{key.model} @ {key.endpoint or '(no endpoint)'}",
            f"  decode: {decode}",
            f"  prefill (uncached): {_stat(profile.prefill_tokens_per_second, ' tok/s')}",
            f"  prompt cache: {_cache(profile.prompt_cache)}",
            "  chars/token: "
            f"thinking {_stat(profile.thinking_chars_per_token, '')}, "
            f"output {_stat(profile.output_chars_per_token, '')}, "
            f"combined {_stat(profile.combined_chars_per_token, '')}",
            f"  limits: context {profile.context_window or '-'}, "
            f"max output {profile.max_output_tokens or '-'}, "
            f"largest output seen {profile.largest_output_tokens or '-'}",
            "  max_tokens honoured: "
            + ("unknown" if honoured is None else "yes" if honoured else "no"),
        ]
    )
