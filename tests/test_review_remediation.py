"""独立审查整改的回归测试。

每个测试锁定一个已修复的问题，防止回退。对应 docs/审查整改记录.md。
"""
import warnings
import unittest

import numpy as np
import pandas as pd

from fusion_project.station_fusion import (
    DEPLOYABLE_FEATURES,
    audit_features,
    classify_feature,
    feature_columns,
    feature_contract,
)
from fusion_project.features import build_station_residual_table


class FeatureWhitelistTest(unittest.TestCase):
    """I4：feature_columns 必须是显式部署白名单，绝不吞入泄漏/不可部署列。"""

    LEAKY = [
        "elev",                       # §三.2 站/格海拔错配
        "time_index",                 # 身份/时间索引泄漏
        "qc_weight",                  # 观测 QC，格点不可得
        "obs_disaster_temperature",   # 同站其他观测(泄漏)
        "obs_disaster_relative_humidity",
        "flux_sensible_heat_flux",    # 通量塔，单站
        "microwave_rain_flag",        # 辐射计，单站
        "south_north", "west_east",   # 格点索引=位置身份
        "grid_match_distance_km",     # 配对伪特征
        "station_minus_grid_elev_m",  # 配对伪特征(格点上为0)
        "station_lat", "grid_lat",    # 重复坐标
        "sensible_heat_flux", "wind_shear_0_100m",  # 动态BL(§三.3未对齐前不纳入)
    ]

    def test_leaky_columns_never_selected(self):
        cols = list(self.LEAKY) + ["lat", "lon", "terrain_height", "vegetation_fraction",
                                    "wrf_les_relative_humidity"]
        df = pd.DataFrame({c: [1.0, 2.0] for c in cols})
        selected = set(feature_columns(df))
        leaked = set(self.LEAKY) & selected
        self.assertFalse(leaked, f"泄漏/不可部署列进入了特征集: {sorted(leaked)}")

    def test_whitelist_has_no_leaky_names(self):
        for name in self.LEAKY:
            self.assertNotIn(name, DEPLOYABLE_FEATURES, f"{name} 不应在部署白名单里")

    def test_deployable_columns_selected(self):
        df = pd.DataFrame({c: [1.0, 2.0] for c in
                           ["lat", "lon", "terrain_height", "slope_degree",
                            "vegetation_fraction", "wrf_les_station_pressure"]})
        self.assertEqual(set(feature_columns(df)),
                         {"lat", "lon", "terrain_height", "slope_degree",
                          "vegetation_fraction", "wrf_les_station_pressure"})


class DeploymentContractTest(unittest.TestCase):
    """W1/C1：部署契约规则化——按 τ∈{new_grid,new_station,new_time} 判定可得性。"""

    def test_rejects_unknown_deployment_target(self):
        with self.assertRaises(ValueError):
            feature_contract("new_planet")
        with self.assertRaises(ValueError):
            audit_features(["lat"], "new_planet")

    def test_leaky_columns_unavailable_under_new_grid(self):
        # 泄漏/单站/配对/身份列在 new_grid 下必判不可得（论文 τ）。
        leaky = ["elev", "time_index", "qc_weight", "obs_disaster_temperature",
                 "flux_sensible_heat_flux", "microwave_rain_flag", "south_north",
                 "west_east", "grid_match_distance_km", "station_minus_grid_elev_m",
                 "station_lat", "grid_lat", "sensible_heat_flux", "wind_shear_0_100m",
                 "wind_speed_100m"]
        verdicts = {v.feature: v for v in audit_features(leaky, "new_grid")}
        for name in leaky:
            self.assertFalse(verdicts[name].available, f"{name} 在 new_grid 下不应可得")
            self.assertTrue(verdicts[name].reason, f"{name} 应带判定理由")

    def test_new_station_matches_new_grid_available_set(self):
        # 新站点没有任何自身历史观测 → 可得集合与 new_grid 完全一致。
        cols = ["lat", "lon", "terrain_height", "vegetation_fraction",
                "wrf_les_temperature", "elev", "obs_disaster_temperature", "qc_weight",
                "sensible_heat_flux", "south_north"]
        grid = {v.feature for v in audit_features(cols, "new_grid") if v.available}
        station = {v.feature for v in audit_features(cols, "new_station") if v.available}
        self.assertEqual(grid, station)
        self.assertEqual(grid, {"lat", "lon", "terrain_height", "vegetation_fraction",
                                "wrf_les_temperature"})

    def test_new_time_unlocks_same_station_history_and_elevation(self):
        # new_time（同站未来时刻）下：同站历史观测与站点实测海拔可得（非泄漏），
        # 但单站仪器/QC/配对/身份仍不可得。
        contract = feature_contract("new_time")
        self.assertTrue(contract["station_observation"])
        self.assertTrue(contract["station_elevation"])
        self.assertFalse(contract["single_station_instrument"])
        self.assertFalse(contract["qc"])
        self.assertFalse(contract["station_grid_pairing"])
        self.assertFalse(contract["grid_identity"])
        # 且 new_grid/new_station 下这两类仍不可得。
        self.assertFalse(feature_contract("new_grid")["station_observation"])
        self.assertFalse(feature_contract("new_station")["station_elevation"])

    def test_classification_of_representative_columns(self):
        cases = {
            "lat": "grid_coordinate", "lon": "grid_coordinate",
            "terrain_height": "static_terrain", "slope_degree": "static_terrain",
            "vegetation_fraction": "static_surface",
            "wrf_les_temperature": "wrf_grid",
            "obs_disaster_temperature": "station_observation",
            "flux_sensible_heat_flux": "single_station_instrument",
            "microwave_rain_flag": "single_station_instrument",
            "qc_weight": "qc",
            "grid_match_distance_km": "station_grid_pairing",
            "station_minus_grid_elev_m": "station_grid_pairing",
            "south_north": "grid_identity", "time_index": "grid_identity",
            "elev": "station_elevation",
            "wind_shear_0_1000m": "dynamic_bl_wrf", "wind_speed_100m": "dynamic_bl_wrf",
            "some_new_unknown_col": "unknown",
        }
        for name, expected in cases.items():
            self.assertEqual(classify_feature(name), expected, f"{name} 归类应为 {expected}")

    def test_wrf_wind_speed_10min_avg_is_grid_not_dynamic_bl(self):
        # wrf_les_wind_speed_10min_avg 是格点地面风速(可得)，不能被误判为高度层动态风(不可得)。
        self.assertEqual(classify_feature("wrf_les_wind_speed_10min_avg"), "wrf_grid")
        v = {x.feature: x for x in audit_features(["wrf_les_wind_speed_10min_avg"], "new_grid")}
        self.assertTrue(v["wrf_les_wind_speed_10min_avg"].available)


class StationFeatureTimeAlignmentTest(unittest.TestCase):
    """§三.3：按 site_id 合并 station_features 时，随时间变化的列必须被丢弃(而非冻结为首时次)。"""

    def _canonical(self):
        times = pd.date_range("2022-07-02", periods=6, freq="6min")
        rows = []
        rng = np.random.default_rng(0)
        for site in ["A", "B"]:
            for t in times:
                rows.append(dict(time_bjt=t, site_id=site, source="obs_disaster",
                                 variable="temperature", value=15 + rng.random(), qc_flag=0, qc_score=1.0))
                rows.append(dict(time_bjt=t, site_id=site, source="wrf_les",
                                 variable="temperature", value=16 + rng.random(), qc_flag=0, qc_score=1.0))
        return pd.DataFrame(rows), times

    def test_time_varying_station_feature_is_dropped(self):
        canon, times = self._canonical()
        sf = pd.DataFrame([
            dict(site_id=site, terrain_height=th, sensible_heat_flux=float(i))
            for site, th in [("A", 2010.0), ("B", 2490.0)] for i, _ in enumerate(times)
        ])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            tbl = build_station_residual_table(canon, "temperature", station_features=sf, snap_minutes=6)
        self.assertIn("terrain_height", tbl.columns, "静态特征应保留")
        self.assertNotIn("sensible_heat_flux", tbl.columns, "随时间变化的特征应被丢弃,不能冻结为首时次")
        self.assertTrue(any("随时间变化" in str(x.message) for x in w), "应发出丢弃警告")


class TrainMedianImputationTest(unittest.TestCase):
    """§三.5/N4：缺失值填补必须用训练集中位数(fit 时保存),预测绝不用测试集自身统计量。"""

    def test_predict_uses_training_median(self):
        from fusion_project.fusion import ResidualFusionModel
        rng = np.random.default_rng(0)
        Xtr = pd.DataFrame({"f": rng.normal(0, 1, 200), "g": rng.normal(0, 1, 200)})
        obs = pd.Series(rng.normal(0, 1, 200)); wrf = pd.Series(rng.normal(0, 1, 200))
        m = ResidualFusionModel("temperature", "random_forest").fit(Xtr, obs, wrf)
        self.assertIsNotNone(m.feature_medians_, "训练中位数必须被保存")
        # 测试集 f 全 NaN(自身无中位数);用训练中位数则预测稳定、无 NaN
        Xte = pd.DataFrame({"f": [np.nan, np.nan], "g": [100.0, 100.0]})
        out = m.predict(Xte, pd.Series([16.0, 16.0]))
        self.assertFalse(out["fusion_value"].isna().any(), "预测不应产生 NaN(应回退到训练中位数)")


class PairedSkillBootstrapTest(unittest.TestCase):
    """I2/§四.3-5：显著性依据是配对技巧差(直接比 WRF vs 融合)，时间与站点不确定性分开报告。"""

    def _predictions(self, wrf_bias, fusion_noise, seed=0):
        rng = np.random.default_rng(seed)
        rows = []
        for site in ["A", "B", "C"]:
            t = pd.date_range("2022-07-02", periods=100, freq="6min")
            obs = rng.normal(15, 3, 100)
            wrf = obs + rng.normal(wrf_bias, 1.5, 100)
            fus = obs + rng.normal(0.0, fusion_noise, 100)
            for i in range(100):
                rows.append(dict(target_variable="temperature", held_out_site=site, time_bjt=t[i],
                                 obs_value=obs[i], wrf_value=wrf[i], fusion_value=fus[i], selected_model="rf"))
        return pd.DataFrame(rows)

    def test_real_improvement_lower_bound_positive(self):
        from fusion_project.cross_validation import summarise_nested_loso
        s = summarise_nested_loso(self._predictions(wrf_bias=1.0, fusion_noise=0.9), n_boot=300).iloc[0]
        # W2: G_cond 主指标(配对绝对 RMSE 差)与其时间维 CI、以及描述性 station_resampling 分列。
        for col in ("rmse_diff_cond", "rmse_diff_cond_lo", "rmse_diff_cond_hi",
                    "gain_cond_pct", "gain_temporal_lo", "gain_temporal_hi",
                    "station_resampling_lo", "station_resampling_hi", "block_size"):
            self.assertIn(col, s.index)
        self.assertGreater(s["gain_temporal_lo"], 0.0, "确有改善时配对差时间维下界应>0")
        self.assertGreater(s["rmse_diff_cond_lo"], 0.0, "确有改善时 G_cond 配对 RMSE 差下界应>0")

    def test_no_improvement_ci_includes_zero(self):
        from fusion_project.cross_validation import summarise_nested_loso
        # 融合=直通(fusion 误差与 WRF 同分布,无系统改善) → 配对增益 CI 必须包含 0,不得虚报显著
        s = summarise_nested_loso(self._predictions(wrf_bias=0.0, fusion_noise=1.5), n_boot=400).iloc[0]
        self.assertLessEqual(s["gain_temporal_lo"], 0.0,
                             "无改善时配对增益下界应≤0(不得虚报显著改善)")


class OrthogonalAblationTest(unittest.TestCase):
    """I1/§四.2：消融必须是 2×2 正交(空间×选择)，分解空间/选择/交互，不得把全部差异当空间泄漏。"""

    def _canon(self):
        rng = np.random.default_rng(0)
        sites = [("A", 2000), ("B", 2300), ("C", 2600), ("D", 1900)]
        rows, sf = [], []
        t = pd.date_range("2022-07-02", periods=60, freq="6min")
        for s, th in sites:
            for tt in t:
                obs = 15 - 0.005 * (th - 2000) + rng.normal(0, 1)
                wrf = obs + 1.2 + rng.normal(0, 1)
                rows += [dict(time_bjt=tt, site_id=s, source="obs_disaster", variable="temperature", value=obs, qc_flag=0, qc_score=1.0),
                         dict(time_bjt=tt, site_id=s, source="wrf_les", variable="temperature", value=wrf, qc_flag=0, qc_score=1.0)]
            sf.append(dict(site_id=s, lat=35.5 + th / 1e5, lon=106.1 + th / 2e5, terrain_height=float(th)))
        return pd.DataFrame(rows), pd.DataFrame(sf), [s for s, _ in sites]

    def test_2x2_cells_and_decomposition_identity(self):
        from fusion_project.cross_validation import build_cv_ablation
        canon, sf, sites = self._canon()
        ab = build_cv_ablation(canon, target_variables=["temperature"], sites=sites,
                               station_features=sf, snap_minutes=6)
        self.assertEqual(len(ab), 1)
        r = ab.iloc[0]
        # A3: selection 命名统一为 nested/non_nested（不再叫 testfold）。
        for c in ("loso_nested_improvement_pct", "loso_non_nested_improvement_pct",
                  "kfold_nested_improvement_pct", "kfold_non_nested_improvement_pct",
                  "split_design_diff_pp", "selection_design_diff_pp", "interaction_pp", "total_optimism_pp"):
            self.assertIn(c, ab.columns)
        self.assertNotIn("loso_testfold_improvement_pct", ab.columns, "旧 testfold 命名应已移除")
        # 正交分解恒等式：总乐观度 = 空间效应 + 选择效应 + 交互效应
        self.assertAlmostEqual(
            r["total_optimism_pp"],
            r["split_design_diff_pp"] + r["selection_design_diff_pp"] + r["interaction_pp"],
            places=6, msg="2×2 分解恒等式必须成立")

    def test_a2_records_design_differences(self):
        # A2: 记录训练行数/站点数、测试站是否在训练中、地形支持范围（不隔离空间泄漏，只记录）。
        from fusion_project.cross_validation import build_cv_ablation
        canon, sf, sites = self._canon()
        r = build_cv_ablation(canon, target_variables=["temperature"], sites=sites,
                              station_features=sf, snap_minutes=6).iloc[0]
        for c in ("train_rows_loso_mean", "train_rows_kfold_matched",
                  "train_sites_loso", "train_sites_kfold",
                  "test_site_in_train_loso", "test_site_in_train_kfold",
                  "terrain_support_min", "terrain_support_max"):
            self.assertIn(c, r.index)
        # LOSO 训练站数 = 全站-1；k折训练含全部站；测试站 LOSO 不在训练、k折在训练。
        self.assertEqual(int(r["train_sites_loso"]), len(sites) - 1)
        self.assertEqual(int(r["train_sites_kfold"]), len(sites))
        self.assertFalse(bool(r["test_site_in_train_loso"]))
        self.assertTrue(bool(r["test_site_in_train_kfold"]))
        # k折匹配后的名义训练行数不超过 LOSO 均值（做了子采样）。
        self.assertLessEqual(int(r["train_rows_kfold_matched"]), int(r["train_rows_loso_mean"]))

    def test_a6_identifiability_flag(self):
        from fusion_project.cross_validation import build_cv_ablation
        canon, sf, sites = self._canon()
        r = build_cv_ablation(canon, target_variables=["temperature"], sites=sites,
                              station_features=sf, snap_minutes=6).iloc[0]
        self.assertIn("identifiable", r.index)
        self.assertIn("n_identified_cells", r.index)
        self.assertTrue(bool(r["identifiable"]))
        self.assertEqual(int(r["n_identified_cells"]), 4)

    def test_a6_unidentified_station_marked_not_zero(self):
        # 某站无预测样本时，per-station 表把它标 unidentified（NaN 指标），绝不当 0% 改善。
        from fusion_project.cross_validation import nested_loso_predictions, per_station_nested_metrics
        canon, sf, sites = self._canon()
        preds = nested_loso_predictions(canon, target_variables=["temperature"], sites=sites,
                                        station_features=sf, snap_minutes=6)
        expected = sites + ["GHOST"]  # GHOST 站无任何样本
        table = per_station_nested_metrics(preds, expected_sites={"temperature": expected})
        ghost = table[table["held_out_site"] == "GHOST"].iloc[0]
        self.assertEqual(ghost["identifiability"], "unidentified")
        self.assertTrue(pd.isna(ghost["rmse_improvement_pct"]), "不可识别站的改善应为 NaN 而非 0")
        self.assertTrue((table[table["held_out_site"].isin(sites)]["identifiability"] == "identified").all())


class OuterFoldIsolationSentinelTest(unittest.TestCase):
    """A8：所有 data-dependent transformer 走 fit(train)/transform(test)。把测试折分布改成极端值，
    训练折统计量、对训练/其他点的预测、以及模型/特征选择都不得反向变化。"""

    def test_extreme_test_fold_does_not_move_training_median_or_predictions(self):
        # 填补中位数来自训练，predict 无状态：见过极端测试点后，对参考点的预测必须逐位一致。
        from fusion_project.fusion import ResidualFusionModel
        rng = np.random.default_rng(0)
        Xtr = pd.DataFrame({"f": rng.normal(0, 1, 200), "g": rng.normal(0, 1, 200)})
        obs = pd.Series(rng.normal(15, 2, 200)); wrf = obs + pd.Series(rng.normal(1, 0.5, 200))
        m = ResidualFusionModel("temperature", "random_forest").fit(Xtr, obs, wrf)
        med_before = m.feature_medians_.copy()
        ref = pd.DataFrame({"f": [0.1, -0.2, 0.3], "g": [0.0, 0.1, -0.1]})
        base = pd.Series([16.0, 16.0, 16.0])
        pred1 = m.predict(ref, base)["fusion_value"].to_numpy()
        # 灌入极端测试折
        m.predict(pd.DataFrame({"f": [1e6, -1e6], "g": [-1e6, 1e6]}), pd.Series([16.0, 16.0]))
        pred2 = m.predict(ref, base)["fusion_value"].to_numpy()
        # predict 无状态：对参考点的预测不因见过极端测试点而变（n_jobs 并行归约有~1e-16 抖动,
        # 非泄漏,故用紧容差而非逐位相等）。
        np.testing.assert_allclose(pred1, pred2, rtol=0, atol=1e-9)
        pd.testing.assert_series_equal(m.feature_medians_, med_before)

    def _canon_with(self, obs_extreme_site=None):
        rng = np.random.default_rng(1)
        sites = [("A", 2000), ("B", 2300), ("C", 2600), ("D", 1900)]
        rows, sf = [], []
        t = pd.date_range("2022-07-02", periods=60, freq="6min")
        for s, th in sites:
            for tt in t:
                obs = 15 - 0.005 * (th - 2000) + rng.normal(0, 1)
                if obs_extreme_site == s:
                    obs += 1e4                          # 把该站观测折推到极端（只动它自己）
                wrf = 15 - 0.005 * (th - 2000) + 1.2 + rng.normal(0, 1)
                rows += [dict(time_bjt=tt, site_id=s, source="obs_disaster", variable="temperature", value=obs, qc_flag=0, qc_score=1.0),
                         dict(time_bjt=tt, site_id=s, source="wrf_les", variable="temperature", value=wrf, qc_flag=0, qc_score=1.0)]
            sf.append(dict(site_id=s, lat=35.5 + th / 1e5, lon=106.1 + th / 2e5, terrain_height=float(th)))
        return pd.DataFrame(rows), pd.DataFrame(sf), [s for s, _ in sites]

    def test_own_extremes_do_not_change_a_stations_own_fold_selection(self):
        # 把 A 站自身观测推到极端，A 折的嵌套模型/特征选择不得变——该折只在 B/C/D 上选，
        # A 自身取值绝不参与自己的选择（外层折隔离）。
        from fusion_project.cross_validation import nested_loso_predictions
        canon, sf, sites = self._canon_with()
        base = nested_loso_predictions(canon, target_variables=["temperature"], sites=sites,
                                       station_features=sf, snap_minutes=6, rf_n_jobs=1)
        base_sel = dict(zip(base["held_out_site"], base["selected_model"]))
        perturbed_canon, sf2, _ = self._canon_with(obs_extreme_site="A")
        pert = nested_loso_predictions(perturbed_canon, target_variables=["temperature"], sites=sites,
                                       station_features=sf2, snap_minutes=6, rf_n_jobs=1)
        pert_sel = dict(zip(pert["held_out_site"], pert["selected_model"]))
        self.assertEqual(base_sel.get("A"), pert_sel.get("A"),
                         "A 折的模型选择不应因 A 自身被推极端而改变（选择只用 B/C/D）")


if __name__ == "__main__":
    unittest.main()
