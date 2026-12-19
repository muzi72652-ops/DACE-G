"""W3/C3 风险感知门控的确定性单元测试。

只查确定性逻辑：BH/BY 算法正确性、单侧 p 随 δ 单调、门控决策逻辑、θ 统计量、margin 门。
经验 FDR 与 p 值校准（复合零假设下 p 超均匀）属随机性验收，放 W4 的 MC，不在此断言。
"""
import unittest

import numpy as np
import pandas as pd

from fusion_project.gating import (
    GatingConfig,
    adjust_and_reject,
    basic_bootstrap_inference,
    benjamini_hochberg,
    benjamini_yekutieli,
    block_bootstrap_theta,
    enable_summary,
    margin_gate,
    one_sided_gate_pvalue,
    paired_rmse_diff,
    risk_based_gate,
    station_noninferiority_summary,
)


class StatisticTest(unittest.TestCase):
    def test_paired_rmse_diff_sign(self):
        # 融合误差更小 → θ>0；融合更差 → θ<0。
        we = np.array([2.0, -2.0, 2.0, -2.0])
        fe = np.array([1.0, -1.0, 1.0, -1.0])
        self.assertGreater(paired_rmse_diff(we, fe), 0)
        self.assertLess(paired_rmse_diff(fe, we), 0)

    def test_theta_hat_matches_pooled_diff(self):
        stations = [(np.array([2.0, 2.0, 2.0]), np.array([1.0, 1.0, 1.0]))]
        theta, star, block = block_bootstrap_theta(stations, n_boot=50, random_state=0)
        self.assertAlmostEqual(theta, 2.0 - 1.0, places=9)
        self.assertEqual(len(star), 50)
        self.assertGreaterEqual(block, 1)


class BHBYTest(unittest.TestCase):
    """经典 Benjamini-Hochberg 教科书算例。"""

    def test_bh_stepup_rejection_set(self):
        # p 排序 0.005,0.009,0.02,0.04,0.06；m=5,α=0.05 → 阈值 0.01,0.02,0.03,0.04,0.05
        # 最大满足 p_(k)≤kα/m 的是 k=4(0.04≤0.04) → 拒绝前 4 个。
        p = [0.009, 0.06, 0.005, 0.04, 0.02]
        rej = benjamini_hochberg(p, alpha=0.05)
        self.assertEqual(rej.tolist(), [True, False, True, True, True])
        self.assertEqual(int(rej.sum()), 4)

    def test_bh_rejects_none_when_all_large(self):
        rej = benjamini_hochberg([0.2, 0.5, 0.9], alpha=0.05)
        self.assertFalse(rej.any())

    def test_by_is_bh_at_alpha_over_harmonic(self):
        p = [0.001, 0.008, 0.02, 0.15]
        m = len(p)
        c_m = sum(1.0 / i for i in range(1, m + 1))
        np.testing.assert_array_equal(
            benjamini_yekutieli(p, 0.05), benjamini_hochberg(p, 0.05 / c_m)
        )

    def test_by_is_more_conservative_than_bh(self):
        p = [0.01, 0.02, 0.03, 0.04]
        self.assertLessEqual(int(benjamini_yekutieli(p, 0.05).sum()),
                             int(benjamini_hochberg(p, 0.05).sum()))

    def test_adjust_and_reject_dispatch(self):
        p = [0.001, 0.5]
        np.testing.assert_array_equal(adjust_and_reject(p, method="BH"), benjamini_hochberg(p, 0.05))
        np.testing.assert_array_equal(adjust_and_reject(p, method="BY"), benjamini_yekutieli(p, 0.05))
        np.testing.assert_array_equal(adjust_and_reject(p, method="none"), np.array([True, False]))
        with self.assertRaises(ValueError):
            adjust_and_reject(p, method="bogus")

    def test_empty_inputs(self):
        self.assertEqual(benjamini_hochberg([]).tolist(), [])
        self.assertEqual(benjamini_yekutieli([]).tolist(), [])


class PValueMonotonicityTest(unittest.TestCase):
    def _stations(self, seed=0):
        rng = np.random.default_rng(seed)
        stations = []
        for _ in range(4):
            we = rng.normal(2.0, 1.0, 120)     # WRF 偏差大
            fe = rng.normal(0.0, 1.0, 120)     # 融合近无偏 → θ>0
            stations.append((we, fe))
        return stations

    def test_pvalue_monotone_nondecreasing_in_delta(self):
        stations = self._stations()
        deltas = [-1.0, 0.0, 0.5, 1.0, 2.0, 5.0]
        ps = [one_sided_gate_pvalue(stations, delta=d, n_boot=400, random_state=1)["p_value"]
              for d in deltas]
        for earlier, later in zip(ps, ps[1:]):
            self.assertLessEqual(earlier, later + 1e-12, f"p 应随 δ 单调不减: {ps}")

    def test_strong_gain_small_p_at_zero_delta(self):
        p = one_sided_gate_pvalue(self._stations(), delta=0.0, n_boot=400, random_state=1)["p_value"]
        self.assertLess(p, 0.05, "确有改善时 δ=0 处单侧 p 应小")

    def test_no_gain_large_p_at_zero_delta(self):
        rng = np.random.default_rng(3)
        # 融合与 WRF 同分布,无系统改善 → θ≈0 → p 不显著。
        stations = [(rng.normal(0.0, 1.5, 120), rng.normal(0.0, 1.5, 120)) for _ in range(4)]
        p = one_sided_gate_pvalue(stations, delta=0.0, n_boot=400, random_state=1)["p_value"]
        self.assertGreater(p, 0.05, "无改善时不得虚报显著")

    def test_tail_is_null_centred_not_percentile_count(self):
        # Replicates are centred around theta_hat=2.  A percentile count below delta=0
        # would be exactly zero regardless of sampling spread; the null-centred test
        # instead compares the sampling error with the observed distance to the null.
        star = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        stat = basic_bootstrap_inference(2.0, star, delta=0.0, confidence=0.8)
        self.assertAlmostEqual(stat["p_value"], 2.0 / 6.0)
        self.assertGreater(stat["lo"], -1e-12)


class MarginGateTest(unittest.TestCase):
    def test_margin_gate_threshold(self):
        out = margin_gate([0.2, 0.10, 0.09, np.nan, -0.5], 0.10)
        self.assertEqual(out.tolist(), [True, True, False, False, False])


class RiskBasedGateTest(unittest.TestCase):
    def _predictions(self, variables):
        rng = np.random.default_rng(0)
        rows = []
        for variable, (wrf_bias, fus_noise) in variables.items():
            for site in ["A", "B", "C", "D"]:
                t = pd.date_range("2022-07-02", periods=120, freq="6min")
                obs = rng.normal(15, 3, 120)
                wrf = obs + rng.normal(wrf_bias, 1.0, 120)
                fus = obs + rng.normal(0.0, fus_noise, 120)
                for i in range(120):
                    rows.append(dict(target_variable=variable, held_out_site=site, time_bjt=t[i],
                                     obs_value=obs[i], wrf_value=wrf[i], fusion_value=fus[i]))
        return pd.DataFrame(rows)

    def test_enables_real_gain_disables_none(self):
        preds = self._predictions({
            "temperature": (2.0, 0.8),   # 明显改善 → 应启用
            "pressure": (0.0, 1.6),      # 无改善(甚至更差) → 不应启用
        })
        cfg = GatingConfig(delta=0.0, alpha=0.05, method="BY", n_boot=400, random_state=1)
        dec = risk_based_gate(preds, config=cfg).set_index("target_variable")
        self.assertTrue(bool(dec.loc["temperature", "enabled"]))
        self.assertFalse(bool(dec.loc["pressure", "enabled"]))
        # 主指标是配对绝对 RMSE 差,且带 CI 与 δ、p、方法。
        for col in ("rmse_diff_cond", "rmse_diff_cond_lo", "rmse_diff_cond_hi",
                    "delta", "p_value", "method", "alpha", "enabled"):
            self.assertIn(col, dec.columns)
        self.assertGreater(dec.loc["temperature", "rmse_diff_cond"], 0)
        self.assertIn("pooled_enabled", dec.columns)
        self.assertIn("station_noninferiority_pass", dec.columns)

    def test_positive_pooled_gain_is_not_enough_when_one_station_degrades(self):
        preds = self._predictions({"temperature": (2.0, 0.8)})
        bad_site = preds["held_out_site"] == "D"
        preds.loc[bad_site, "fusion_value"] = (
            preds.loc[bad_site, "obs_value"] + 5.0
        )
        cfg = GatingConfig(delta=0.0, alpha=0.2, method="none", n_boot=300, random_state=4)
        row = risk_based_gate(preds, config=cfg).iloc[0]
        self.assertFalse(bool(row["station_noninferiority_pass"]))
        self.assertFalse(bool(row["enabled"]))
        self.assertEqual(str(row["station_worst_site"]), "D")

    def test_station_guard_uses_one_sided_uncertainty_not_point_sign_only(self):
        rng = np.random.default_rng(12)
        rows = []
        # Tiny positive point gain with large sampling variability: the lower bound
        # should fail the strict zero-deterioration safeguard.
        for site in ["A", "B"]:
            obs = np.zeros(80)
            we = rng.normal(0.0, 1.0, 80)
            fe = we * 0.99 + rng.normal(0.0, 0.25, 80)
            for i, time in enumerate(pd.date_range("2022-01-01", periods=80, freq="6min")):
                rows.append({"held_out_site": site, "time_bjt": time, "obs_value": obs[i],
                             "wrf_value": we[i], "fusion_value": fe[i]})
        summary = station_noninferiority_summary(
            pd.DataFrame(rows), margin_fraction=0.0, n_boot=400, random_state=5
        )
        self.assertFalse(summary["passed"])

    def test_frozen_delta_from_config_not_data(self):
        # δ 从 config 取(可 per-variable),不由数据选。抬高 δ 到很大 → 即便有改善也不启用。
        preds = self._predictions({"temperature": (2.0, 0.8)})
        cfg = GatingConfig(delta={"temperature": 99.0, "default": 0.0}, n_boot=300, random_state=1)
        dec = risk_based_gate(preds, config=cfg).iloc[0]
        self.assertEqual(dec["delta"], 99.0)
        self.assertFalse(bool(dec["enabled"]), "δ 极大时不应启用")

    def test_empty_predictions_returns_declared_columns(self):
        dec = risk_based_gate(pd.DataFrame(), config=GatingConfig())
        self.assertIn("enabled", dec.columns)
        self.assertIn("rmse_diff_cond", dec.columns)

    def test_enable_summary(self):
        dec = pd.DataFrame({"enabled": [True, False, True]})
        s = enable_summary(dec)
        self.assertEqual(s["n_decisions"], 3)
        self.assertEqual(s["n_enabled"], 2)


if __name__ == "__main__":
    unittest.main()
