"""W7：可调用 DACE-G evaluator 的单元测试。

验证固定搜索空间、数据切分清单（每站留出一次）、evaluate 产出各阶段结果的 schema 完整、
以及 manifest 记录了搜索空间/切分/门控配置（可复现性表面）。
"""
import unittest

import numpy as np
import pandas as pd

from fusion_project.evaluator import DACEGEvaluator, EvaluatorConfig
from fusion_project.gating import GatingConfig


def _canonical(seed=0):
    rng = np.random.default_rng(seed)
    sites = [("A", 2000), ("B", 2300), ("C", 2600), ("D", 1900)]
    rows, sf = [], []
    t = pd.date_range("2022-07-02 00:00", periods=48, freq="1h")
    for s, th in sites:
        for tt in t:
            obs = 15 - 0.005 * (th - 2000) + rng.normal(0, 1)
            wrf = obs + 1.2 + rng.normal(0, 1)
            rows += [dict(time_bjt=tt, site_id=s, source="obs_disaster", variable="temperature",
                          value=obs, qc_flag=0, qc_score=1.0),
                     dict(time_bjt=tt, site_id=s, source="wrf_les", variable="temperature",
                          value=wrf, qc_flag=0, qc_score=1.0)]
        sf.append(dict(site_id=s, lat=35.5 + th / 1e5, lon=106.1 + th / 2e5, terrain_height=float(th)))
    return pd.DataFrame(rows), pd.DataFrame(sf), [s for s, _ in sites]


class EvaluatorSurfaceTest(unittest.TestCase):
    def test_search_space_is_fixed_and_labelled(self):
        ev = DACEGEvaluator(EvaluatorConfig(model_types=("random_forest", "mean", "passthrough")))
        ss = ev.search_space()
        # RF 有 full/minimal 两个特征集；mean/passthrough 各一个 → 共 4 个候选。
        self.assertEqual(len(ss), 4)
        self.assertIn("random_forest[full]", set(ss["label"]))
        self.assertIn("random_forest[minimal]", set(ss["label"]))

    def test_data_split_manifest_holds_out_each_station_once(self):
        ev = DACEGEvaluator()
        manifest = ev.data_split_manifest(["C", "A", "B"])
        self.assertEqual(sorted(manifest["held_out_site"]), ["A", "B", "C"])
        row = manifest[manifest["held_out_site"] == "A"].iloc[0]
        self.assertEqual(row["train_sites"], "B|C")
        self.assertEqual(int(row["n_train_sites"]), 2)

    def test_rejects_unknown_deployment_target(self):
        with self.assertRaises(ValueError):
            EvaluatorConfig(deployment_target="new_planet")


class EvaluatorEndToEndTest(unittest.TestCase):
    def test_evaluate_returns_all_stages_with_schema(self):
        canon, sf, sites = _canonical()
        cfg = EvaluatorConfig(
            model_types=("mean", "passthrough"),   # 免 RF，保持测试快
            snap_minutes=None, n_boot=120, block_sensitivity_n_boot=80,
            gating=GatingConfig(delta=0.0, alpha=0.05, method="BY", n_boot=120),
            phases=({"name": "day", "start_hour": 8, "end_hour": 20},
                    {"name": "night", "start_hour": 20, "end_hour": 8}),
            min_phase_samples=20,
        )
        result = DACEGEvaluator(cfg).evaluate(
            canon, target_variables=["temperature"], sites=sites, station_features=sf
        )
        # 各阶段结果都在且非空。
        self.assertFalse(result.feature_contract.empty)
        self.assertFalse(result.nested_summary.empty)
        self.assertFalse(result.per_station.empty)
        self.assertFalse(result.ablation.empty)
        self.assertFalse(result.gating_decisions.empty)
        # W1：契约含部署可得性与理由。
        self.assertIn("selected_for_paper", result.feature_contract.columns)
        # W2：主指标是配对绝对 RMSE 差 G_cond。
        self.assertIn("rmse_diff_cond", result.nested_summary.columns)
        # W3：门控给出启用决策 + p 值。
        for col in ("enabled", "p_value", "rmse_diff_cond", "delta", "method"):
            self.assertIn(col, result.gating_decisions.columns)
        # W5：昼/夜阶段子集来自冻结定义。
        self.assertEqual(set(result.phase_subsets["phase"]), {"day", "night"})
        # manifest 记录可复现性表面。
        m = result.manifest
        self.assertIn("search_space", m)
        self.assertIn("data_splits", m)
        self.assertEqual(len(m["data_splits"]), 4)
        self.assertEqual(m["gating"]["method"], "BY")
        self.assertIn("enable_summary", m)


if __name__ == "__main__":
    unittest.main()
