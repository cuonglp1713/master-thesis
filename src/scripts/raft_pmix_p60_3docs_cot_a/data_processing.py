"""Tạo RAFT PMIX P60: 60% G+D1+D2 và 40% D1+D2+D3 -> CoT+Answer.

Nhánh no-gold vẫn giữ nguyên CoT và Answer theo RAFT; script không chèn câu từ
chối và không đưa ``has_gold`` vào prompt. Mỗi domain bắt buộc kế thừa exact
P80 no-gold cohort và bốn trường D3; chỉ 20% cohort bổ sung được retrieve mới.
Vì vậy output mới không cần chạy ``repair_from_p80.py`` như LAW P60 cũ.

Smoke test (đổi domain thành law/medical/wiki):
    python src/scripts/raft_pmix_p60_3docs_cot_a/data_processing.py \
        --domain law --amount 10 --corpus-amount 64 --device cpu \
        --index-type flat --output-parquet /tmp/law_p60_smoke.parquet

Full run và push Hub:
    HF_TOKEN=... CUDA_VISIBLE_DEVICES=0 python \
        src/scripts/raft_pmix_p60_3docs_cot_a/data_processing.py \
        --domain law --device cuda --push-to-hub

Output mặc định:
    strongpear/{domain}_raft_pmix_p60_3docs_cot_a_bge_m3
"""

try:
    from ..data_processing_raft_pmix_3docs_common import *  # noqa: F403
    from ..data_processing_raft_pmix_3docs_common import main as _common_main
except ImportError:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from data_processing_raft_pmix_3docs_common import *  # noqa: F403
    from data_processing_raft_pmix_3docs_common import main as _common_main


GOLD_PERCENT = 60
SCENARIO = build_scenario_name(GOLD_PERCENT)  # noqa: F405


def main(argv=None):
    return _common_main(
        default_gold_percent=GOLD_PERCENT,
        expected_gold_percent=GOLD_PERCENT,
        argv=argv,
    )


if __name__ == "__main__":
    main()
