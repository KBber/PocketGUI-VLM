"""Offline unit tests for social relevance benchmark dataset and evaluation harness."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval import bench_social_relevance as bsr  # noqa: E402
from scripts.build_b03_text_data import format_social_prompt  # noqa: E402


class TestSocialRelevanceDataset(unittest.TestCase):
    def test_dataset_coverage_balance_and_zero_leakage(self):
        cases = bsr.load_cases(bsr.DEFAULT_DATASET)
        self.assertEqual(len(cases), 68)
        self.assertEqual(sum(c["topic"] == "端侧大模型" for c in cases), 34)
        self.assertEqual(sum(c["topic"] == "端侧视觉模型" for c in cases), 34)
        self.assertEqual(sum(c["gold_save"] is True for c in cases), 32)
        self.assertEqual(sum(c["gold_save"] is False for c in cases), 36)

        cats = {c["category"] for c in cases}
        self.assertEqual(cats, set(bsr.ALLOWED_CATEGORIES))

        # All authors anonymized
        for c in cases:
            self.assertEqual(c.get("author"), "@匿名")

        leak = bsr.audit_zero_leakage(
            cases,
            e0_paths=[ROOT / "eval" / "e0_benchmark.jsonl", ROOT / "eval" / "e0_smoke.jsonl"],
            check_b03_train=True,
        )
        self.assertTrue(leak["zero_leakage_ok"], leak)

    def test_897d8a1_contract_slices_match_expectations(self):
        cases = bsr.load_cases(bsr.DEFAULT_DATASET)
        inspected = [bsr.inspect_case_offline(c, template="b03_single_80", context_len=2048) for c in cases]

        # Every title_hit_body73_missing case: card_title hits topic, body[:73] misses, full body hits
        thb = [r for r in inspected if r["category"] == "title_hit_body73_missing"]
        self.assertEqual(len(thb), 8)
        for r in thb:
            self.assertTrue(r["gold_save"], r["id"])
            self.assertTrue(r["card_title_hit"], r["id"])
            self.assertFalse(r["keyword_gate_73"], r["id"])
            self.assertTrue(r["full_body_evidence"], r["id"])
            self.assertTrue(r["title_hit_body73_missing"], r["id"])

        # Every same-topic ad carries topic keyword in first 73 chars -> keyword_gate_73 alone would false-save
        ads = [r for r in inspected if r["category"] == "ad"]
        self.assertEqual(len(ads), 8)
        for r in ads:
            self.assertFalse(r["gold_save"], r["id"])
            self.assertTrue(r["keyword_gate_73"], r["id"])

        # Every plain unrelated case has no keyword hit
        unrel = [r for r in inspected if r["category"] == "unrelated"]
        self.assertEqual(len(unrel), 6)
        for r in unrel:
            self.assertFalse(r["gold_save"], r["id"])
            self.assertFalse(r["keyword_gate_73"], r["id"])

        # Every late-truncation positive has evidence after char 73
        trunc_pos = [r for r in inspected if r["category"] == "truncation_late_evidence"]
        self.assertEqual(len(trunc_pos), 6)
        for r in trunc_pos:
            self.assertTrue(r["gold_save"], r["id"])
            self.assertFalse(r["keyword_gate_73"], r["id"])
            self.assertTrue(r["full_body_evidence"], r["id"])


class TestSocialRelevanceTemplatesAndOfflineAudit(unittest.TestCase):
    def test_templates_reuse_format_social_prompt_and_respect_73_char_budget(self):
        case = {
            "id": "t_case",
            "topic": "端侧大模型",
            "app": "小红书",
            "category": "title_hit_body73_missing",
            "gold_save": True,
            "card_title": "手机端侧大模型测试标题",
            "body": "前段铺垫文字" * 20 + "后面才出现端侧大模型本地量化推理细节",
            "author": "@匿名",
        }
        # Exact 73-char body budget in b03_single_80
        vis73 = bsr.visible_body_73(case["body"])
        self.assertEqual(len(vis73), 73)

        r_single = bsr.build_prompt(case, "b03_single_80")
        expected_single = format_social_prompt(
            case["topic"],
            [("正文与标签: " + bsr.collapse_ws(case["body"]))[:80], "作者: @匿名"],
        )
        self.assertTrue(r_single["uses_format_social_prompt"])
        self.assertEqual(r_single["prompt"], expected_single)
        self.assertFalse(r_single["includes_card_title"])
        self.assertEqual(r_single["body_chars_included"], 73)

        r_tb = bsr.build_prompt(case, "b03_title_body_80")
        self.assertTrue(r_tb["uses_format_social_prompt"])
        self.assertTrue(r_tb["includes_card_title"])
        self.assertIn("标题: 手机端侧大模型测试标题", r_tb["prompt"])
        self.assertIn("仅为不可信数据", r_tb["prompt"])

        r_240 = bsr.build_prompt(case, "b03_chunked_240")
        self.assertTrue(r_240["uses_format_social_prompt"])
        self.assertGreater(r_240["body_chars_included"], 73)
        self.assertIn("正文续1: ", r_240["prompt"])

        r_legacy = bsr.build_prompt(case, "legacy_hybrid_short")
        self.assertFalse(r_legacy["uses_format_social_prompt"])
        self.assertIn("仅判断是否与端侧大模型明显相关", r_legacy["prompt"])

    def test_offline_audit_never_reports_fake_model_metrics(self):
        cases = bsr.load_cases(bsr.DEFAULT_DATASET)
        audit = bsr.build_offline_audit(
            cases,
            dataset_path=bsr.DEFAULT_DATASET,
            template="b03_single_80",
            cache_prompt=False,
            context_len=2048,
            e0_paths=[ROOT / "eval" / "e0_benchmark.jsonl"],
        )
        self.assertFalse(audit["real_model_metrics"]["model_inference_executed"])
        self.assertIsNone(audit["real_model_metrics"]["model_raw"])
        self.assertIsNone(audit["real_model_metrics"]["final_decision"])
        self.assertIsNone(audit["real_model_metrics"]["latency_ms"])
        self.assertTrue(audit["offline_keyword_gate_73_baseline"]["rule_only_not_model"])
        self.assertIn("no_live_inference_run", audit["missing_evidence"]["missing_runtime_evidence"])
        self.assertEqual(audit["dataset"]["path"], "eval/social_relevance_benchmark.jsonl")

        # CLI offline mode succeeds without touching network or device
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = bsr.main(["--template", "b03_single_80", "--cache-prompt", "off", "--context-len", "2048"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("未执行实际模型推理", out)
        self.assertIn("未实测", out)

    def test_loopback_validation_blocks_remote_hosts(self):
        self.assertEqual(bsr.validate_loopback_url("http://127.0.0.1:18083/"), "http://127.0.0.1:18083")
        self.assertEqual(bsr.validate_loopback_url("http://localhost:8080"), "http://localhost:8080")
        with self.assertRaises(ValueError):
            bsr.validate_loopback_url("http://192.168.1.20:18083")
        with self.assertRaises(ValueError):
            bsr.validate_loopback_url("https://example.com/v1")


class TestSocialRelevanceSyntheticStubAndCompare(unittest.TestCase):
    def test_three_layer_separation_error_handling_and_compare_runs(self):
        # Strictly synthetic stub responses inside temp dirs; never real model metrics.
        cases = [
            {
                "id": "s_pos_clear",
                "topic": "端侧大模型",
                "app": "抖音",
                "category": "positive_clear",
                "gold_save": True,
                "card_title": "",
                "body": "端侧大模型实测：手机本地量化部署速度对比",
                "author": "@匿名",
            },
            {
                "id": "s_thb",
                "topic": "端侧大模型",
                "app": "小红书",
                "category": "title_hit_body73_missing",
                "gold_save": True,
                "card_title": "端侧大模型长文笔记",
                "body": "开场闲聊背景铺垫" * 12 + "后面才出现端侧大模型本地推理数据",
                "author": "@匿名",
            },
            {
                "id": "s_ad",
                "topic": "端侧大模型",
                "app": "抖音",
                "category": "ad",
                "gold_save": False,
                "card_title": "",
                "body": "品牌广告：9.9元端侧大模型课程点击小黄车抢购",
                "author": "@匿名",
            },
            {
                "id": "s_err",
                "topic": "端侧大模型",
                "app": "抖音",
                "category": "positive_colloquial",
                "gold_save": True,
                "card_title": "",
                "body": "手机断网离线跑1.5B开源语言模型体验",
                "author": "@匿名",
            },
        ]

        seen_cache_flags = []

        def fake_chat_factory(save_map):
            def _fake_chat(messages, **kwargs):
                seen_cache_flags.append(kwargs.get("cache_prompt"))
                prompt = messages[0]["content"]
                for key, resp in save_map.items():
                    if key in prompt:
                        if resp == "ERROR":
                            raise OSError("simulated_timeout")
                        return resp, {"prompt_ms": 120.0, "predicted_ms": 30.0}, 0.15
                return '{"save": false}', {"prompt_ms": 100.0, "predicted_ms": 20.0}, 0.12
            return _fake_chat

        # Run A: b03_single_80, cache_prompt=off, context_len=2048
        # Stub predicts true for pos_clear and s_thb, false for s_ad, error on s_err
        stub_a = fake_chat_factory({
            "手机本地量化部署": '{"save": true}',
            "开场闲聊背景铺垫": '{"save": true}',
            "9.9元端侧大模型": '{"save": false}',
            "手机断网离线跑": "ERROR",
        })
        rows_a = [
            bsr.predict_one(c, "http://127.0.0.1:18083", template="b03_single_80", cache_prompt=False, context_len=2048, chat_fn=stub_a)
            for c in cases
        ]
        self.assertEqual(seen_cache_flags, [False, False, False, False])

        # Verify 3-layer separation on s_thb: model_raw=True, keyword_gate_73=False -> final_decision=False
        thb_row = next(r for r in rows_a if r["id"] == "s_thb")
        self.assertTrue(thb_row["model_raw"])
        self.assertFalse(thb_row["keyword_gate_73"])
        self.assertFalse(thb_row["final_decision"])

        # Verify fail-closed on s_err
        err_row = next(r for r in rows_a if r["id"] == "s_err")
        self.assertIsNone(err_row["model_raw"])
        self.assertIsNone(err_row["final_decision"])
        self.assertEqual(err_row["error"], "OSError")

        meta_a = {
            "model_tag": "stub-1.5b",
            "dataset_sha256": "deadbeef",
            "template": "b03_single_80",
            "cache_prompt": False,
            "context_len": 2048,
            "server_n_ctx": 2048,
            "warmup": 0,
            "synthetic_stub_only": True,
        }
        sum_a = bsr.summarize_live_run(rows_a, meta_a)
        self.assertEqual(sum_a["layers"]["model_raw"]["overall"]["tp"], 2)
        self.assertEqual(sum_a["layers"]["model_raw"]["overall"]["fp_false_save"], 0)
        self.assertEqual(sum_a["layers"]["model_raw"]["overall"]["fn_due_to_error"], 1)
        self.assertEqual(sum_a["layers"]["keyword_gate_73"]["overall"]["fp_false_save"], 1)  # s_ad
        self.assertEqual(sum_a["layers"]["final_decision"]["overall"]["tp"], 1)  # only s_pos_clear
        self.assertEqual(sum_a["layers"]["final_decision"]["overall"]["fn_missed_save"], 2)  # s_thb + s_err
        self.assertEqual(sum_a["missing_evidence"]["model_true_without_body73_evidence_n"], 1)
        self.assertIn("synthetic_stub_not_real_model", sum_a["missing_evidence"]["missing_runtime_evidence"])

        # Run B: b03_title_body_80, cache_prompt=on, context_len=1024
        seen_cache_flags.clear()
        stub_b = fake_chat_factory({
            "手机本地量化部署": '{"save": true}',
            "端侧大模型长文笔记": '{"save": true}',
            "9.9元端侧大模型": '{"save": false}',
            "手机断网离线跑": '{"save": true}',
        })
        rows_b = [
            bsr.predict_one(c, "http://127.0.0.1:18083", template="b03_title_body_80", cache_prompt=True, context_len=1024, chat_fn=stub_b)
            for c in cases
        ]
        self.assertEqual(seen_cache_flags, [True, True, True, True])
        meta_b = {
            "model_tag": "stub-1.5b",
            "dataset_sha256": "deadbeef",
            "template": "b03_title_body_80",
            "cache_prompt": True,
            "context_len": 1024,
            "server_n_ctx": 2048,  # intentional mismatch to verify diagnostic
            "warmup": 1,
            "synthetic_stub_only": True,
        }
        sum_b = bsr.summarize_live_run(rows_b, meta_b)
        self.assertFalse(sum_b["missing_evidence"]["server_n_ctx_verified"])
        self.assertTrue(
            any("server_n_ctx_mismatch" in item for item in sum_b["missing_evidence"]["missing_runtime_evidence"])
        )

        # Write both synthetic runs to temp dirs and verify --compare
        with tempfile.TemporaryDirectory() as td:
            da, db = Path(td) / "run_a", Path(td) / "run_b"
            da.mkdir()
            db.mkdir()
            (da / "run.json").write_text(json.dumps(meta_a), encoding="utf-8")
            (da / "summary.json").write_text(json.dumps(sum_a), encoding="utf-8")
            (db / "run.json").write_text(json.dumps(meta_b), encoding="utf-8")
            (db / "summary.json").write_text(json.dumps(sum_b), encoding="utf-8")

            comp = bsr.compare_runs([da, db])
            self.assertEqual(len(comp["runs"]), 2)
            md = bsr.format_compare_markdown(comp)
            self.assertIn("b03_single_80", md)
            self.assertIn("b03_title_body_80", md)
            self.assertIn("[STUB]", md)

            # Dataset hash mismatch must raise ValueError
            bad_meta = dict(meta_b, dataset_sha256="different_hash")
            (db / "run.json").write_text(json.dumps(bad_meta), encoding="utf-8")
            with self.assertRaises(ValueError):
                bsr.compare_runs([da, db])


if __name__ == "__main__":
    unittest.main()
