"""Frozen full-model registry shared by inference and scoring pipelines."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

try:
    from .inference_runtime import parse_model_identity
except ImportError:
    from inference_runtime import parse_model_identity


REGISTRY_PATH = Path(__file__).with_name("full_model_registry.csv")
DOMAINS = ("law", "medical", "wiki")
MODEL_SCOPES = ("primary", "sensitivity", "all")
EXPECTED_SCENARIOS = {
    "B0-BASE",
    "L0-QG",
    "S1-P100-3DOCS",
    "S2-PMIX-P80-3DOCS",
    "S3-PMIX-P60-3DOCS",
    "S4-PMIX-P40-3DOCS",
    "S5-P100-5DOCS",
    "S6-PMIX-P80-5DOCS",
    "S7-PMIX-P80-5DOCS-A",
}


@dataclass(frozen=True)
class RegisteredModel:
    domain: str
    scenario_id: str
    checkpoint_role: str
    model_key: str
    model_id: str
    model_revision: str


def load_registry(path: Path = REGISTRY_PATH) -> tuple[RegisteredModel, ...]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = tuple(RegisteredModel(**row) for row in csv.DictReader(handle))
    validate_registry(rows)
    return rows


def validate_registry(rows: Iterable[RegisteredModel]) -> None:
    rows = tuple(rows)
    if len(rows) != 48:
        raise ValueError(f"Full registry phải có 48 rows, nhận {len(rows)}.")
    unique_ids = {(row.domain, row.model_id, row.model_revision) for row in rows}
    if len(unique_ids) != len(rows):
        raise ValueError("Registry lặp domain/model/revision.")
    for domain in DOMAINS:
        domain_rows = [row for row in rows if row.domain == domain]
        if len(domain_rows) != 16:
            raise ValueError(f"{domain}: cần 16 candidate, nhận {len(domain_rows)}.")
        scenarios = {row.scenario_id for row in domain_rows}
        if scenarios != EXPECTED_SCENARIOS:
            raise ValueError(f"{domain}: scenario membership sai: {scenarios}.")
        for row in domain_rows:
            if not re.fullmatch(r"[0-9a-f]{40}", row.model_revision):
                raise ValueError(f"Revision không exact SHA: {row.model_id}.")
            identity = parse_model_identity(row.model_id, expected_domain=domain)
            actual = (
                identity.scenario_id,
                identity.checkpoint_role,
                f"{identity.scenario_slug}:{identity.checkpoint_slug}",
            )
            expected = (row.scenario_id, row.checkpoint_role, row.model_key)
            if actual != expected:
                raise ValueError(
                    f"Registry identity drift: {row.model_id}; "
                    f"expected={expected}, actual={actual}."
                )


def models_for_scope(domain: str, scope: str = "all") -> tuple[RegisteredModel, ...]:
    if domain not in DOMAINS:
        raise ValueError(f"Domain không hỗ trợ: {domain}.")
    if scope not in MODEL_SCOPES:
        raise ValueError(f"Model scope không hỗ trợ: {scope}.")
    rows = [row for row in load_registry() if row.domain == domain]
    if scope == "primary":
        rows = [
            row
            for row in rows
            if row.checkpoint_role in {"base-model", "legacy-final", "last-full-epoch"}
        ]
    elif scope == "sensitivity":
        rows = [row for row in rows if row.checkpoint_role == "best-eval-loss"]
    expected = {"primary": 9, "sensitivity": 7, "all": 16}[scope]
    if len(rows) != expected:
        raise AssertionError(
            f"{domain}/{scope}: expected {expected} models, got {len(rows)}."
        )
    return tuple(rows)


def registry_index(domain: str, scope: str = "all") -> dict[str, RegisteredModel]:
    return {row.model_key: row for row in models_for_scope(domain, scope)}
