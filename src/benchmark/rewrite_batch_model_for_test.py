"""Tạo bản sao OpenAI Batch JSONL với model khác để test đường ống E5.2.

Utility này chỉ thay ``body.model`` trên từng request. File nguồn không bị sửa,
``custom_id``, prompt, input và strict response schema được giữ nguyên. Output
chỉ dành cho transport/parser smoke test, không được dùng làm judge score chính
thức của luận văn.

Ví dụ::

    uv run --frozen python src/benchmark/rewrite_batch_model_for_test.py \
      benchmark_artifacts/llm_judge/tests/e5_2_law_calibration_test24_v1/openai_batch_requests.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


DEFAULT_SOURCE_MODEL = "gpt-4o-2024-11-20"
DEFAULT_TARGET_MODEL = "gpt-4o-mini"
DEFAULT_ENDPOINT = "/v1/chat/completions"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_jsonl", help="Batch JSONL gốc đã qua preflight E5.1.")
    parser.add_argument(
        "--output-jsonl",
        default=None,
        help="Mặc định: <input_stem>_gpt4o_mini_tmp.jsonl trong cùng thư mục.",
    )
    parser.add_argument("--source-model", default=DEFAULT_SOURCE_MODEL)
    parser.add_argument("--target-model", default=DEFAULT_TARGET_MODEL)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Cho phép ghi đè output tạm đã tồn tại; không bao giờ ghi đè input.",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def default_output_path(input_path: Path) -> Path:
    return input_path.with_name(f"{input_path.stem}_gpt4o_mini_tmp.jsonl")


def _atomic_write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            for line in lines:
                handle.write(line)
                handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary_path.replace(path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def rewrite_batch_model(
    input_path: Path,
    output_path: Path,
    *,
    source_model: str = DEFAULT_SOURCE_MODEL,
    target_model: str = DEFAULT_TARGET_MODEL,
    overwrite: bool = False,
) -> dict[str, Any]:
    input_path = input_path.resolve()
    output_path = output_path.resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy input JSONL: {input_path}")
    if input_path == output_path:
        raise ValueError("Output phải khác input; utility không được sửa file gốc.")
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output đã tồn tại: {output_path}. Dùng tên khác hoặc --overwrite."
        )
    if not source_model or not target_model:
        raise ValueError("Source/target model không được rỗng.")
    if source_model == target_model:
        raise ValueError("Source model và target model phải khác nhau.")

    output_lines: list[str] = []
    custom_ids: set[str] = set()
    for line_number, raw_line in enumerate(
        input_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not raw_line.strip():
            raise ValueError(f"Dòng {line_number} rỗng.")
        try:
            request = json.loads(raw_line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Dòng {line_number} không phải JSON hợp lệ: {error}") from error
        if not isinstance(request, dict) or not isinstance(request.get("body"), dict):
            raise ValueError(f"Dòng {line_number} thiếu object body.")
        if request.get("method") != "POST" or request.get("url") != DEFAULT_ENDPOINT:
            raise ValueError(
                f"Dòng {line_number} không dùng POST {DEFAULT_ENDPOINT}."
            )
        identifier = request.get("custom_id")
        if not isinstance(identifier, str) or not identifier:
            raise ValueError(f"Dòng {line_number} thiếu custom_id.")
        if identifier in custom_ids:
            raise ValueError(f"custom_id bị lặp tại dòng {line_number}: {identifier}")
        custom_ids.add(identifier)

        current_model = request["body"].get("model")
        if current_model != source_model:
            raise ValueError(
                f"Dòng {line_number} có model={current_model!r}, "
                f"không khớp source model={source_model!r}."
            )
        request["body"]["model"] = target_model
        output_lines.append(
            json.dumps(
                request,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        )

    if not output_lines:
        raise ValueError("Input JSONL không có request nào.")

    _atomic_write_lines(output_path, output_lines)
    audit = {
        "artifact_role": "temporary_transport_and_parser_test_only",
        "eligible_for_official_benchmark": False,
        "changed_field": "body.model",
        "source_model": source_model,
        "target_model": target_model,
        "request_count": len(output_lines),
        "unique_custom_ids": len(custom_ids),
        "input_jsonl": str(input_path),
        "input_sha256": sha256_file(input_path),
        "output_jsonl": str(output_path),
        "output_sha256": sha256_file(output_path),
    }
    audit_path = output_path.with_suffix(".audit.json")
    audit_path.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    audit["audit_path"] = str(audit_path)
    return audit


def main() -> None:
    args = parse_args()
    input_path = Path(args.input_jsonl)
    output_path = (
        Path(args.output_jsonl)
        if args.output_jsonl is not None
        else default_output_path(input_path)
    )
    audit = rewrite_batch_model(
        input_path,
        output_path,
        source_model=args.source_model,
        target_model=args.target_model,
        overwrite=args.overwrite,
    )
    print(
        "Temporary Batch model rewrite: PASS; "
        f"requests={audit['request_count']}; "
        f"{audit['source_model']} -> {audit['target_model']}; "
        f"official_benchmark={audit['eligible_for_official_benchmark']}."
    )
    print(f"Output JSONL: {audit['output_jsonl']}")
    print(f"Audit: {audit['audit_path']}")
    print(f"Output SHA256: {audit['output_sha256']}")


if __name__ == "__main__":
    main()
