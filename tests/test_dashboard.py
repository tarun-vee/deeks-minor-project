"""Verification tests for the upgraded TerrainMatch Streamlit dashboard (Phases 1–6)."""

from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

from dashboard.utils.data_loader import (
    get_checkpoint_info,
    get_dataset_npz,
    get_phase6_results,
    get_training_history,
)
from dashboard.utils.formatters import ALL_ALGOS
from dashboard.utils.metrics import run_single_query_match
from src.evaluate_cnn import encode_profiles, load_cnn_encoder, retrieve_cosine_topk


def test_data_loaders_and_cnn_retrieval_parity() -> None:
    cls_info = get_checkpoint_info("cnn_cls")
    con_info = get_checkpoint_info("cnn_con")
    assert cls_info["total_params"] == 414357
    assert con_info["total_params"] == 117632
    assert int(cls_info["metadata"]["best_epoch"]) == 15
    assert int(con_info["metadata"]["best_epoch"]) == 3

    assert len(get_training_history("cls")) == 15
    assert len(get_training_history("con")) == 15
    assert len(get_phase6_results("comparison_test")) == 108
    assert len(get_phase6_results("summary_metrics")) == 12

    # Direct Phase 6 vs Dashboard CNN Matching Demo parity check
    d = get_dataset_npz()
    res_con = run_single_query_match(split="val", condition="sigma5", query_idx=0, algorithm="cnn_con", k=5)
    enc, _ = load_cnn_encoder("cnn_con")
    q_emb = encode_profiles(enc, res_con["query_profile"][None, :], batch_size=1)
    db_emb = encode_profiles(enc, np.array(d["val_db_X"], dtype=np.float32, copy=False), batch_size=2048)
    idx, scores = retrieve_cosine_topk(q_emb, db_emb, k=5, q_chunk=1)

    assert [c["db_index"] for c in res_con["candidates"]] == idx[0].tolist()
    assert np.allclose([c["score"] for c in res_con["candidates"]], scores[0], atol=1e-6)

    # Smoke check every supported algorithm in Matching Demo helper
    for algo in ALL_ALGOS:
        out = run_single_query_match(split="test", condition="clean", query_idx=0, algorithm=algo, k=5)
        assert len(out["candidates"]) == 5
        assert np.isfinite(out["top1_error_m"])

    print("PASS 1: Data loaders, checkpoint metadata, CNN retrieval parity, and all 6 Matching Demo algos")


def test_all_eight_dashboard_pages_apptest() -> None:
    app_path = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app_path, default_timeout=60)
    at.run()
    assert not at.exception, f"Default Overview raised exception: {at.exception}"

    expected_pages = [
        "1. Overview",
        "2. Terrain Dataset Explorer",
        "3. Elevation Profile Explorer",
        "4. Noise Analysis",
        "5. Baseline Performance",
        "6. CNN Models",
        "7. Model Evaluation",
        "8. Matching Demo",
    ]
    radio = at.sidebar.radio[0]
    assert list(radio.options) == expected_pages

    for page_name in expected_pages[1:]:
        radio.set_value(page_name).run()
        assert not at.exception, f"Page '{page_name}' raised exception: {at.exception}"

    # Switch Matching Demo algorithm selector to Contrastive CNN and re-run
    algo_boxes = [sb for sb in at.selectbox if sb.label == "Matching Algorithm"]
    assert len(algo_boxes) == 1
    algo_boxes[0].set_value("cnn_con").run()
    assert not at.exception, f"Matching Demo with cnn_con raised exception: {at.exception}"

    print("PASS 2: Streamlit AppTest rendered all 8 pages + CNN Matching Demo cleanly without exceptions")


def main() -> None:
    test_data_loaders_and_cnn_retrieval_parity()
    test_all_eight_dashboard_pages_apptest()
    print("ALL DASHBOARD PHASE 6 INTEGRATION TESTS PASSED")


if __name__ == "__main__":
    main()
