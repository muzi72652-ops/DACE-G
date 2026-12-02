from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


class PhysicsInformedMLPRegressor:
    """Optional thermodynamic-consistency residual pilot.

    This is deliberately narrower than a full WRF-PDE PINN.  It predicts the signed
    observation-minus-WRF residual for relative humidity and adds a differentiable
    constraint that the corrected RH agrees with the Magnus relation evaluated from
    the WRF surface temperature, pressure, and water-vapor mixing ratio.  The state variables
    and units are explicit so the pilot cannot silently claim a PDE residual when the
    residual table does not contain the required 3-D state.
    """

    REQUIRED_CONTEXT = (
        "wrf_les_temperature",
        "wrf_les_station_pressure",
        "wrf_les_specific_humidity",
    )

    def __init__(
        self,
        target_variable: str,
        *,
        lambda_phys: float = 0.1,
        hidden_sizes: tuple[int, ...] = (32, 32),
        epochs: int = 200,
        learning_rate: float = 0.01,
        random_state: int = 42,
    ):
        self.target_variable = target_variable
        self.lambda_phys = float(lambda_phys)
        self.hidden_sizes = tuple(int(x) for x in hidden_sizes)
        self.epochs = int(epochs)
        self.learning_rate = float(learning_rate)
        self.random_state = int(random_state)
        self.model_ = None
        self.feature_names_: list[str] = []
        self.feature_medians_ = None
        self.feature_mean_ = None
        self.feature_scale_ = None
        self.loss_history_: list[dict[str, float]] = []
        self.physics_loss_kind_ = "surface_thermodynamic_consistency"

    def _require_torch(self):
        try:
            import torch
            from torch import nn
        except ImportError as exc:  # pragma: no cover - depends on optional environment
            raise ImportError(
                "physics_informed_mlp requires the optional 'torch' dependency; "
                "install torch or use the frozen random_forest/mean candidates"
            ) from exc
        return torch, nn

    @staticmethod
    def _rh_from_qtp_numpy(temperature_c, pressure_hpa, water_vapor_mixing_ratio):
        temp = np.clip(np.asarray(temperature_c, dtype=float), -80.0, 60.0)
        pressure = np.clip(np.asarray(pressure_hpa, dtype=float), 400.0, 1100.0)
        mixing_ratio = np.clip(np.asarray(water_vapor_mixing_ratio, dtype=float), 1e-12, 0.5)
        saturation = 6.112 * np.exp(17.67 * temp / (temp + 243.5))
        vapor_pressure = (mixing_ratio * pressure) / np.maximum(mixing_ratio + 0.622, 1e-9)
        return np.clip((vapor_pressure / saturation) * 100.0, 0.0, 100.0)

    def _fit_numpy(self, x_np, y_np, base_np, temp_np, pressure_np, q_np):
        """Dependency-free fallback for the pilot's small fully-batch MLP.

        The fallback implements the same scalar objective as the optional PyTorch path.
        It exists so the physics experiment remains runnable in minimal environments; it
        is deliberately not exposed as a claim of a full PDE PINN.
        """
        rng = np.random.default_rng(self.random_state)
        widths = [x_np.shape[1], *self.hidden_sizes, 1]
        weights = [rng.normal(0.0, np.sqrt(2.0 / (a + b)), size=(a, b))
                   for a, b in zip(widths[:-1], widths[1:])]
        biases = [np.zeros(b, dtype=float) for b in widths[1:]]
        implied_rh = self._rh_from_qtp_numpy(temp_np, pressure_np, q_np)
        y_scale = max(float(np.nanstd(y_np)), 1.0)
        n = float(len(y_np))
        for _ in range(self.epochs):
            activations = [x_np]
            preacts = []
            hidden = x_np
            for weight, bias in zip(weights[:-1], biases[:-1]):
                z = hidden @ weight + bias
                preacts.append(z)
                hidden = np.tanh(z)
                activations.append(hidden)
            pred = (hidden @ weights[-1] + biases[-1]).ravel()
            corrected = np.clip(base_np + pred, 0.0, 100.0)
            # The observation term is defined on the un-clipped residual prediction,
            # whereas only the consistency term passes through the RH clamp.  Keep
            # this derivative identical to the PyTorch autograd objective.
            d_obs = 2.0 * (pred - y_np) / (n * y_scale**2)
            clip_mask = ((base_np + pred >= 0.0) & (base_np + pred <= 100.0)).astype(float)
            d_phys = (
                self.lambda_phys
                * 2.0
                * (corrected - implied_rh)
                / (n * 100.0**2)
                * clip_mask
            )
            d_pred = d_obs + d_phys
            grad_w = [None] * len(weights)
            grad_b = [None] * len(biases)
            grad_w[-1] = activations[-1].T @ d_pred[:, None]
            grad_b[-1] = np.sum(d_pred[:, None], axis=0)
            grad = d_pred[:, None] @ weights[-1].T
            for index in range(len(weights) - 2, -1, -1):
                grad *= (1.0 - np.tanh(preacts[index]) ** 2)
                grad_w[index] = activations[index].T @ grad
                grad_b[index] = np.sum(grad, axis=0)
                if index:
                    grad = grad @ weights[index].T
            for index in range(len(weights)):
                weights[index] -= self.learning_rate * grad_w[index]
                biases[index] -= self.learning_rate * grad_b[index]
        self._numpy_weights = weights
        self._numpy_biases = biases
        self._backend_ = "numpy"
        self.optimizer_name_ = "full_batch_gradient_descent"
        pred = self._predict_numpy_array(x_np)
        corrected = np.clip(base_np + pred, 0.0, 100.0)
        observation_loss = float(np.mean(((pred - y_np) / y_scale) ** 2))
        physical_loss = float(np.mean(((corrected - implied_rh) / 100.0) ** 2))
        self.loss_history_ = [{
            "observation_loss": observation_loss,
            "physical_loss": physical_loss,
            "total_loss": observation_loss + self.lambda_phys * physical_loss,
        }]

    def _predict_numpy_array(self, x_np):
        hidden = x_np
        for weight, bias in zip(self._numpy_weights[:-1], self._numpy_biases[:-1]):
            hidden = np.tanh(hidden @ weight + bias)
        return (hidden @ self._numpy_weights[-1] + self._numpy_biases[-1]).ravel()

    @staticmethod
    def _rh_from_qtp(torch, temperature_c, pressure_hpa, water_vapor_mixing_ratio):
        temp = torch.clamp(temperature_c, -80.0, 60.0)
        pressure = torch.clamp(pressure_hpa, 400.0, 1100.0)
        mixing_ratio = torch.clamp(water_vapor_mixing_ratio, min=1e-12, max=0.5)
        saturation = 6.112 * torch.exp(17.67 * temp / (temp + 243.5))
        vapor_pressure = (mixing_ratio * pressure) / torch.clamp(mixing_ratio + 0.622, min=1e-9)
        return torch.clamp((vapor_pressure / saturation) * 100.0, 0.0, 100.0)

    def fit(self, X: pd.DataFrame, residual, wrf_base):
        if self.target_variable != "relative_humidity":
            raise ValueError(
                "physics_informed_mlp pilot currently supports only relative_humidity; "
                "a target-specific physical state audit is required for other variables"
            )
        missing = [name for name in self.REQUIRED_CONTEXT if name not in X.columns]
        if missing:
            raise ValueError(f"Missing physical context columns: {missing}")
        context = X[list(self.REQUIRED_CONTEXT)].apply(pd.to_numeric, errors="coerce")
        if not np.isfinite(context.to_numpy(dtype=float)).all():
            raise ValueError(
                "physics_informed_mlp requires finite T/P/q context values; "
                "do not impute the physical state with a test-fold statistic"
            )
        frame = X.copy()
        self.feature_names_ = list(frame.columns)
        self.feature_medians_ = frame.median(numeric_only=True)
        frame = frame.fillna(self.feature_medians_).fillna(0.0)
        x_np = frame.to_numpy(dtype=np.float32)
        self.feature_mean_ = x_np.mean(axis=0)
        self.feature_scale_ = x_np.std(axis=0)
        self.feature_scale_[self.feature_scale_ < 1e-6] = 1.0
        x_np = (x_np - self.feature_mean_) / self.feature_scale_
        y_np = np.asarray(residual, dtype=np.float32)
        base_np = np.asarray(wrf_base, dtype=np.float32)
        temp_np = frame["wrf_les_temperature"].to_numpy(dtype=np.float32)
        pressure_np = frame["wrf_les_station_pressure"].to_numpy(dtype=np.float32)
        q_np = frame["wrf_les_specific_humidity"].to_numpy(dtype=np.float32)

        try:
            torch, nn = self._require_torch()
        except ImportError:
            self._fit_numpy(
                x_np.astype(float), y_np.astype(float), base_np.astype(float),
                temp_np.astype(float), pressure_np.astype(float), q_np.astype(float),
            )
            return self
        torch.manual_seed(self.random_state)

        layers: list[nn.Module] = []
        in_features = x_np.shape[1]
        for width in self.hidden_sizes:
            layers.extend([nn.Linear(in_features, width), nn.Tanh()])
            in_features = width
        layers.append(nn.Linear(in_features, 1))
        self.model_ = nn.Sequential(*layers)
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.learning_rate)
        x_tensor = torch.from_numpy(x_np)
        y_tensor = torch.from_numpy(y_np)
        base_tensor = torch.from_numpy(base_np)
        temp_tensor = torch.from_numpy(temp_np)
        pressure_tensor = torch.from_numpy(pressure_np)
        q_tensor = torch.from_numpy(q_np)
        implied_rh = self._rh_from_qtp(torch, temp_tensor, pressure_tensor, q_tensor)
        y_scale = max(float(np.nanstd(y_np)), 1.0)
        self.loss_history_ = []

        self.model_.train()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            pred_residual = self.model_(x_tensor).squeeze(1)
            observation_loss = torch.mean(((pred_residual - y_tensor) / y_scale) ** 2)
            corrected_rh = torch.clamp(base_tensor + pred_residual, 0.0, 100.0)
            physical_loss = torch.mean(((corrected_rh - implied_rh) / 100.0) ** 2)
            loss = observation_loss + self.lambda_phys * physical_loss
            loss.backward()
            optimizer.step()
        self.model_.eval()
        with torch.no_grad():
            pred_residual = self.model_(x_tensor).squeeze(1)
            observation_loss = torch.mean(((pred_residual - y_tensor) / y_scale) ** 2)
            corrected_rh = torch.clamp(base_tensor + pred_residual, 0.0, 100.0)
            physical_loss = torch.mean(((corrected_rh - implied_rh) / 100.0) ** 2)
        self.loss_history_.append({
            "observation_loss": float(observation_loss.item()),
            "physical_loss": float(physical_loss.item()),
            "total_loss": float((observation_loss + self.lambda_phys * physical_loss).item()),
        })
        self._backend_ = "torch"
        self.optimizer_name_ = "adam"
        return self

    def predict(self, X: pd.DataFrame):
        if self.model_ is None and getattr(self, "_backend_", None) != "numpy":
            raise RuntimeError("physics_informed_mlp must be fitted before predict")
        frame = X[self.feature_names_].copy()
        frame = frame.fillna(self.feature_medians_).fillna(0.0)
        x_np = frame.to_numpy(dtype=np.float32)
        x_np = (x_np - self.feature_mean_) / self.feature_scale_
        if getattr(self, "_backend_", None) == "numpy":
            return self._predict_numpy_array(x_np.astype(float))
        torch, _ = self._require_torch()
        self.model_.eval()
        with torch.no_grad():
            return self.model_(torch.from_numpy(x_np)).squeeze(1).cpu().numpy()


def apply_physical_constraints(variable: str, values, base=None) -> np.ndarray:
    constrained = np.asarray(values, dtype=float).copy()
    if variable in {"relative_humidity", "humidity"}:
        return np.clip(constrained, 0.0, 100.0)
    if variable in {"wind_speed", "wind_speed_10min_avg", "wind_speed_2min_avg"}:
        return np.clip(constrained, 0.0, None)
    if variable in {"temperature", "air_temperature"}:
        constrained = np.clip(constrained, -80.0, 60.0)
        if base is not None:
            base_values = np.asarray(base, dtype=float)
            constrained = base_values + np.clip(constrained - base_values, -10.0, 10.0)
    if variable in {"station_pressure", "pressure"}:
        return np.clip(constrained, 400.0, 1100.0)
    return constrained


@dataclass
class MeanResidualRegressor:
    residual_mean_: float = 0.0
    residual_std_: float = 0.0

    def fit(self, X, y=None, sample_weight=None):
        residuals = X if y is None else y
        residuals = np.asarray(residuals, dtype=float)
        if sample_weight is None:
            self.residual_mean_ = float(np.nanmean(residuals))
        else:
            weights = np.asarray(sample_weight, dtype=float)
            self.residual_mean_ = float(np.average(residuals, weights=weights))
        self.residual_std_ = float(np.nanstd(residuals))
        return self

    def predict(self, X):
        return np.full(len(X), self.residual_mean_, dtype=float)


class ScaledRidgeRegressor:
    """Ridge with standardisation, used only as a comparison-table baseline (Codex #7).

    Not an sklearn ``Pipeline``: ``Pipeline.fit`` rejects a bare ``sample_weight`` (it wants
    ``ridge__sample_weight``) and raises ValueError, which ``ResidualFusionModel.fit`` does
    not treat as "weights unsupported" -- so a pipeline would abort the run instead of
    degrading gracefully. Standardisation belongs inside the model because the features mix
    metres, degrees and hPa, and ridge is scale-sensitive.
    """

    def __init__(self, alpha: float = 1.0):
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler

        self.scaler = StandardScaler()
        self.ridge = Ridge(alpha=alpha)

    def fit(self, X, y, sample_weight=None):
        self.ridge.fit(self.scaler.fit_transform(np.asarray(X, dtype=float)),
                       np.asarray(y, dtype=float), sample_weight=sample_weight)
        return self

    def predict(self, X):
        return self.ridge.predict(self.scaler.transform(np.asarray(X, dtype=float)))


class ResidualFusionModel:
    """Learn observation-minus-WRF residuals, then add them back to WRF fields."""

    def __init__(self, target_variable: str, model_type: str = "random_forest", random_state: int = 42,
                 n_jobs: int = -1, physics_lambda: float = 0.1, physics_epochs: int = 200):
        self.target_variable = target_variable
        self.model_type = model_type
        self.random_state = random_state
        # Explicit random-forest parallelism. Defaults to -1 (all cores) so the real pipeline is
        # unchanged, but W4 constructs the model with n_jobs=1 so that OUTER Monte-Carlo
        # parallelism does not oversubscribe the machine via inner tree parallelism. This is a
        # real model parameter, not a thread-pool shim (W4 hard constraint 6).
        self.n_jobs = int(n_jobs)
        self.physics_lambda = float(physics_lambda)
        self.physics_epochs = int(physics_epochs)
        self.feature_names_: list[str] = []
        self.model = self._build_model(model_type)
        self.residual_std_ = 0.0
        self.feature_medians_ = None  # 训练集中位数(§三.5),fit 时填充

    def _build_model(self, model_type: str):
        if model_type == "passthrough":
            return None
        if model_type == "mean":
            return MeanResidualRegressor()
        if model_type == "random_forest":
            try:
                from sklearn.ensemble import RandomForestRegressor

                return RandomForestRegressor(
                    n_estimators=200,
                    max_depth=12,
                    min_samples_leaf=2,
                    n_jobs=self.n_jobs,
                    random_state=self.random_state,
                )
            except Exception:
                return MeanResidualRegressor()
        # Stronger ML baselines for the comparison table only (Codex #7). They are NOT in
        # DEFAULT_MODEL_TYPES, so the frozen nested-LOSO candidate pool and every published
        # number are untouched; tools/baseline_comparison.py drives them explicitly.
        if model_type == "gradient_boosting":
            try:
                from sklearn.ensemble import GradientBoostingRegressor

                return GradientBoostingRegressor(
                    n_estimators=200,
                    max_depth=3,
                    learning_rate=0.05,
                    subsample=0.9,
                    random_state=self.random_state,
                )
            except Exception:
                return MeanResidualRegressor()
        if model_type == "ridge":
            try:
                return ScaledRidgeRegressor(alpha=1.0)
            except Exception:
                return MeanResidualRegressor()
        if model_type in {"physics_informed_mlp", "physics_informed_mlp_obs_only"}:
            return PhysicsInformedMLPRegressor(
                self.target_variable,
                lambda_phys=0.0 if model_type.endswith("_obs_only") else self.physics_lambda,
                epochs=self.physics_epochs,
                random_state=self.random_state,
            )
        raise ValueError(f"Unsupported model_type: {model_type}")

    def fit(self, X: pd.DataFrame, obs: pd.Series, wrf_base: pd.Series, sample_weight=None):
        if self.model_type == "passthrough":
            self.feature_names_ = X.columns.tolist()
            self.residual_std_ = 0.0
            return self
        clean = pd.concat(
            [X.reset_index(drop=True), obs.rename("obs").reset_index(drop=True), wrf_base.rename("wrf").reset_index(drop=True)],
            axis=1,
        ).dropna(subset=["obs", "wrf"])
        self.feature_names_ = X.columns.tolist()
        residual = clean["obs"] - clean["wrf"]
        # §三.5/N4：填补参数只在训练集拟合并保存,预测时复用(不得用测试集自身中位数,否则测试分布
        # 信息进入预测流程,且部署到单个格点时根本没有"中位数")。
        self.feature_medians_ = clean[self.feature_names_].median(numeric_only=True)
        X_clean = clean[self.feature_names_].fillna(self.feature_medians_)
        if self.model_type.startswith("physics_informed_mlp"):
            # The pilot has its own differentiable joint objective.  QC weights are
            # intentionally not threaded through this first feasibility experiment;
            # doing so requires a pre-registered weighted loss and a fresh comparison.
            self.model.fit(X_clean, residual, wrf_base=clean["wrf"])
        elif sample_weight is not None:
            weights = pd.Series(sample_weight).iloc[clean.index].fillna(1.0)
            try:
                self.model.fit(X_clean, residual, sample_weight=weights)
            except TypeError:
                self.model.fit(X_clean, residual)
        else:
            self.model.fit(X_clean, residual)
        self.residual_std_ = float(np.nanstd(residual))
        return self

    def predict(self, X: pd.DataFrame, wrf_base: pd.Series | np.ndarray) -> pd.DataFrame:
        X_ordered = X[self.feature_names_] if self.feature_names_ else X
        # 用训练集保存的中位数填补(见 fit);兜底用 0,绝不用测试集自身统计量。
        medians = getattr(self, "feature_medians_", None)
        X_ordered = X_ordered.fillna(medians if medians is not None else 0.0).fillna(0.0)
        wrf_values = np.asarray(wrf_base, dtype=float)
        if self.model_type == "passthrough":
            residual = np.zeros(len(wrf_values), dtype=float)
            uncertainty = np.zeros(len(wrf_values), dtype=float)
            fusion = apply_physical_constraints(self.target_variable, wrf_values, base=wrf_values)
            return pd.DataFrame(
                {
                    "wrf_value": wrf_values,
                    "residual_pred": residual,
                    "fusion_value": fusion,
                    "uncertainty": uncertainty,
                }
            )
        residual = np.asarray(self.model.predict(X_ordered), dtype=float)
        fusion = apply_physical_constraints(self.target_variable, wrf_values + residual, base=wrf_values)
        uncertainty = self._estimate_uncertainty(X_ordered, residual)
        return pd.DataFrame(
            {
                "wrf_value": wrf_values,
                "residual_pred": residual,
                "fusion_value": fusion,
                "uncertainty": uncertainty,
            }
        )

    @property
    def feature_importances_(self) -> dict[str, float] | None:
        """Return feature importance dict for tree-based models, or None."""
        if self.model_type != "random_forest" or self.model is None:
            return None
        importances = getattr(self.model, "feature_importances_", None)
        if importances is None or not self.feature_names_:
            return None
        return dict(zip(self.feature_names_, importances))

    def _estimate_uncertainty(self, X: pd.DataFrame, residual: np.ndarray) -> np.ndarray:
        # Spread across members is only meaningful for the bagged forest, where every tree is
        # an independent estimate of the same quantity. Gate on the model type rather than on
        # the presence of ``estimators_``: gradient boosting also exposes that attribute, but
        # as a 2-D ndarray of sequentially fitted trees -- ``if estimators:`` then raised
        # "truth value of an array is ambiguous", and averaging boosting stages would be
        # meaningless anyway. Behaviour for random_forest/mean/passthrough is unchanged.
        if self.model_type == "random_forest":
            estimators = getattr(self.model, "estimators_", None)
            if estimators is not None and len(estimators):
                tree_preds = np.vstack([tree.predict(X.to_numpy()) for tree in estimators])
                return np.nanstd(tree_preds, axis=0)
        return np.full(len(residual), self.residual_std_, dtype=float)
