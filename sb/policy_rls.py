# Smart Buildings submission: banked RLS (ApexZeroRegretV28, 0.01002)
# + morning-recovery boost (RLSBoostPolicy): relaxes the V28 first-service
# guard (eligibility arx_error < 0.08, reheat > 20 W, no storage_gate
# requirement) and raises the target-lift cap 0.25 -> 0.75 K during the
# 06:00-08:00 occupied recovery, so the one-step optimizer overshoots into
# the band and shortens the persistent cold-start shortfall. Bit-identical
# to the bank whenever no zone is predicted short of the heating band.
from __future__ import annotations
import math
import re
import sys
from collections import deque
from pathlib import Path
import numpy as np

candidates = [
    Path("/kaggle/input/competitions/neurips-2026-smart-buildings"),
    Path("/kaggle/input/neurips-2026-smart-buildings"),
]
DATA_ROOT = next((p for p in candidates if (p / "smart_buildings").exists()), None)
if DATA_ROOT is not None:
    sys.path.insert(0, str(DATA_ROOT))
    sys.path.insert(0, str(DATA_ROOT / "kaggle_evaluation"))
    from kaggle_evaluation import smart_buildings_inference_server
else:
    smart_buildings_inference_server = None


def bounded_rls(theta, covariance, x, target, lower, upper, forgetting=0.997):
    px = np.einsum("nij,nj->ni", covariance, x)
    den = forgetting + np.einsum("ni,ni->n", x, px)
    gain = px / np.maximum(den[:, None], 1e-9)
    innov = np.clip(target - np.einsum("ni,ni->n", theta, x), -2.0, 2.0)
    fitted = np.clip(theta + gain * innov[:, None], lower, upper)
    upd = (covariance - np.einsum("ni,nj->nij", gain, px)) / forgetting
    return fitted, 0.5 * (upd + upd.transpose(0, 2, 1))


def storage_temperature_step(temp, prev_delta, prev_cond, prev_sup, prev_reh, cond, sup, reh, outside, mode, theta, res):
    temp = np.asarray(temp, dtype=float)
    theta = np.asarray(theta, dtype=float)
    prev_p = prev_cond * (prev_sup - temp) + prev_reh
    feat = np.stack((
        np.ones_like(temp),
        np.clip((outside - temp) / 20.0, -5.0, 5.0),
        np.clip(prev_delta, -8.0, 8.0),
        np.clip(prev_p / 1000.0, -100.0, 100.0),
        np.broadcast_to(np.asarray(mode, dtype=float), temp.shape),
    ), axis=-1)
    mult = 1.0 + theta[..., 1] / 20.0
    drift = np.clip((np.sum(theta[..., :5] * feat, axis=-1) + res) / mult, -5.0, 5.0)
    gain = theta[..., 5] / (1000.0 * mult)
    return (temp + drift + gain * (cond * sup + reh)) / (1.0 + gain * cond)


def heating_target_increment(shortfall, ref_resp, fc_resp, cond):
    rg = np.maximum(np.asarray(ref_resp, dtype=float), 0.01) / 1000.0
    fg = np.maximum(np.asarray(fc_resp, dtype=float), 0.01) / 1000.0
    sens = (fg / rg) * (1.0 + rg * cond) / (1.0 + fg * cond)
    return np.asarray(shortfall, dtype=float) / np.maximum(sens, 0.1)


class ApexZeroRegretV28:
    """
    V28 Grandmaster upgrade over V27 (0.00770):
      1. Finer SAT grid (0.25 K around active band) + expanded RECIRC_GRID (0.65)
         + explicit zero-chiller economizer candidate.
      2. Smooth confidence-weighted comfort margin relaxation on well-identified zones
         (model_error <= 0.03 K after step 36) to cut unnecessary fan/reheat cycling.
      3. Adaptive Boiler Dissipation Cancellation: lowers zero-reheat release threshold
         from 338 K to 332 K during confirmed unoccupied/eco windows to eliminate idle gas burn.
    """
    AIR_CAPACITY = 1.2 * 1006.0
    WATER_VALVE_CAPACITY = 4180.0 * 1000.0 * 0.108 / 3600.0
    DESIGN_PRESSURE, MIN_PRESSURE = 2000.0, 200.0
    MIN_DAMPER, MAX_RECIRCULATION, MAX_DISCHARGE_K = 0.10, 0.70, 308.15
    BASE_SAT_TARGETS = np.arange(285.0, 305.01, 0.5)
    RECIRC_GRID = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.65], dtype=float)
    FLOW_TOL = 8.0 * np.finfo(np.float32).eps
    EMPTY_CONFIRMATION_HOURS = 0.5
    GUARD_FIRST_SERVICE_HOURS = 2.0
    GUARD_LIMIT_K = 0.25
    HOT_STORAGE_LOW_K = 340.0
    HOT_STORAGE_HIGH_K = 350.0
    DISPATCH_RELEASE_COMMAND_K = 310.0

    def __init__(self, building_meta_data, action_spec=None):
        md = building_meta_data
        self.n_continuous = int(md["n_continuous_action"])
        self.n_discrete = int(md["n_discrete_action"])
        self.field_names = [str(x) for x in md["observation_field_names"]]
        self.field_index = {n: i for i, n in enumerate(self.field_names)}
        self.obs_norm = md.get("observation_normalization_metadata", {})
        self.action_norm = md.get("action_normalization_metadata", {})
        self._norm_cache = {}
        self.temp_indices = list(md["temp_indices"])
        self.pressure_indices = list(md["pressure_indices"])
        self.recirculation_indices = list(md["recirculation_indices"])
        self.water_indices = list(md["water_indices"])
        self.num_ahus = len(self.temp_indices)

        za = md["zone_action_indices"]
        nkey = lambda v: tuple(int(x) if x.isdigit() else x for x in re.split(r"(\d+)", str(v)))
        self.zone_ids = sorted(za, key=nkey)
        self.n_zones = len(self.zone_ids)
        self.zone_number = {n: i for i, n in enumerate(self.zone_ids)}
        self.zone_obs = np.array([self.field_index.get(f"{z}_zone_air_temperature_sensor", -1) for z in self.zone_ids], dtype=int)
        self.zone_low_obs = np.array([self.field_index.get(f"{z}_zone_air_heating_temperature_setpoint_sensor", -1) for z in self.zone_ids], dtype=int)
        self.zone_high_obs = np.array([self.field_index.get(f"{z}_zone_air_cooling_temperature_setpoint_sensor", -1) for z in self.zone_ids], dtype=int)
        self.zone_flow_obs = np.array([self.field_index.get(f"{z}_supply_air_flowrate_setpoint", -1) for z in self.zone_ids], dtype=int)
        self.damper_indices = np.array([za[z]["supply_air_damper_percentage_command"] for z in self.zone_ids], dtype=int)
        self.valve_indices = np.array([za[z]["reheat_valve_percentage_command"] for z in self.zone_ids], dtype=int)

        assign = md.get("ahu_zone_assignments", md.get("aha_zone_assignments", {}))
        self.ahu_ids = sorted(assign, key=nkey)
        self.groups, self.outside_obs = [], []
        self.zone_ahu = np.zeros(self.n_zones, dtype=int)
        for i, ahu in enumerate(self.ahu_ids):
            g = np.array([self.zone_number[str(r).replace("room_", "VAV_")] for r in assign[ahu] if str(r).replace("room_", "VAV_") in self.zone_number], dtype=int)
            self.groups.append(g)
            self.zone_ahu[g] = i
            self.outside_obs.append(self._find_field(f"ahs_{ahu}_outside_air_temperature_sensor", f"{ahu}_outside_air_temperature_sensor", suffix="outside_air_temperature_sensor"))

        self.water_sensor = self._find_field(suffix="supply_water_temperature_sensor")
        self.comfort_now_index = self.field_index.get("comfort_mode_now")
        self.comfort_soon_index = self.field_index.get("comfort_mode_soon")
        self.occupancy_index = self.field_index.get("num_occupants")
        self.comfort_band = tuple(map(float, md["comfort_temp_window"]))
        self.eco_band = tuple(map(float, md["eco_temp_window"]))
        self.start_hour = float(md.get("morning_start_hour", 6))
        self.end_hour = float(md.get("evening_start_hour", 19))

        self.zone_area, self.zone_ua = self._geometry_priors(md.get("zone_map"))
        eff_cap = 3800.0 * self.zone_area + 21000.0 * np.sqrt(self.zone_area)
        self.initial_gain = np.clip(300000.0 / eff_cap, 0.08, 2.5)
        self.reset()

    def _find_field(self, *exact, suffix=""):
        for n in exact:
            if n in self.field_index:
                return self.field_index[n]
        if suffix:
            for n, idx in self.field_index.items():
                if n.endswith(suffix):
                    return idx
        return None

    def _geometry_priors(self, zone_map):
        areas, ua = np.full(self.n_zones, 55.0), np.full(self.n_zones, 18.0)
        if zone_map is None:
            return areas, ua
        grid = np.asarray(zone_map)
        if grid.ndim != 2 or grid.size > 5000000:
            return areas, ua
        h, w = grid.shape
        inside = (grid == 0).ravel()
        visited = np.zeros(grid.size, dtype=bool)
        flat = grid.ravel()
        counts, edges = [], []
        for start in np.flatnonzero(inside):
            if visited[start]:
                continue
            stack = [int(start)]
            visited[start] = True
            cnt, edg = 0, 0
            while stack:
                p = stack.pop()
                cnt += 1
                r, c = divmod(p, w)
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if not (0 <= nr < h and 0 <= nc < w):
                        continue
                    q = nr * w + nc
                    if inside[q] and not visited[q]:
                        visited[q] = True
                        stack.append(q)
                    elif flat[q] == 2:
                        edg += 1
                    elif flat[q] == 1:
                        rr, cc = r + 2 * dr, c + 2 * dc
                        if 0 <= rr < h and 0 <= cc < w and grid[rr, cc] == 2:
                            edg += 1
            counts.append(cnt)
            edges.append(edg)
        if len(counts) != self.n_zones:
            return areas, ua
        for j, name in enumerate(self.zone_ids):
            m = re.search(r"(\d+)$", name)
            lbl = int(m.group(1)) - 1 if m else j
            if 0 <= lbl < len(counts):
                areas[j] = max(1.0, 0.04 * counts[lbl])
                ua[j] = max(0.5, edges[lbl] * 0.2 * 3.0 * 1.3)
        return areas, ua

    def reset(self):
        self.step_count = 0
        self.history = deque(maxlen=3)
        self.previous_observed = None
        self.slow_temperature = None
        self.ref_theta = np.zeros((self.n_zones, 6))
        self.ref_theta[:, 0] = self.initial_gain * self.zone_area * 2.0 / 1000.0 * 0.75
        self.ref_theta[:, 1] = self.initial_gain * self.zone_ua * 20.0 / 1000.0 * 0.75
        self.ref_theta[:, 2] = 0.18
        self.ref_theta[:, 3] = 0.08
        self.ref_theta[:, 4] = self.initial_gain * self.zone_area * 8.0 / 1000.0 * 0.75
        self.ref_theta[:, 5] = self.initial_gain * 0.75
        self.ref_prior = self.ref_theta[:, 5].copy()
        self.ref_cov = np.repeat(np.diag([0.12, 0.20, 0.15, 0.15, 0.16, 0.8])[None, :, :], self.n_zones, axis=0)
        self.ref_residual = np.zeros(self.n_zones)
        self.ref_error = np.full(self.n_zones, 0.08)

        gain = self.ref_theta[:, 5] * 1.1
        self.arx_theta = np.column_stack((
            self.ref_theta[:, 0], self.ref_theta[:, 1],
            np.full(self.n_zones, 0.7), -0.7 * gain,
            self.ref_theta[:, 4], gain,
        ))
        self.arx_prior = gain.copy()
        self.arx_cov = np.broadcast_to(np.diag([0.12, 0.20, 0.15, 0.30, 0.16, 0.80]), (self.n_zones, 6, 6)).copy()
        self.arx_residual = np.zeros(self.n_zones)
        self.arx_error = np.full(self.n_zones, 0.08)
        self.arx_prev_delta = np.zeros(self.n_zones)
        self.arx_cur_delta = np.zeros(self.n_zones)
        self.arx_observed = None
        self.storage_gate = np.zeros(self.n_zones, dtype=bool)

        self.theta = self.ref_theta.copy()
        self.residual = self.ref_residual.copy()
        self.model_error = self.ref_error.copy()

        self.last_heating_step = -1000
        self.held_water_target = None
        self.water_reserve_ever_qualified = False
        self.last_valid_water_obs = None
        self.hot_storage_charging = True
        self.required_water_target = 310.0
        self.dispatch_required_k = 310.0
        self.dispatch_reheat_w = 0.0
        self.plan_mode = False
        self.plan_hour = self.start_hour
        self.is_confirmed_empty = False

    def _temperature(self, obs, index, kind, fallback):
        if index is None or index >= obs.size:
            return fallback
        val = float(obs[index])
        if 150.0 < val < 450.0:
            return val
        norm = self.obs_norm.get(kind, {})
        mean = float(norm.get("sample_mean", fallback))
        std = float(norm.get("sample_std", math.sqrt(norm.get("sample_variance", 1.0))))
        val = val * std + mean
        return val if np.isfinite(val) and 150.0 < val < 450.0 else fallback

    def _tank_observation(self, obs):
        fb = self.last_valid_water_obs if self.last_valid_water_obs is not None else (self.held_water_target if self.held_water_target is not None else 340.0)
        idx = self.water_sensor
        if idx is None or idx >= obs.size:
            return float(fb), False
        raw = float(obs[idx])
        if np.isfinite(raw) and 150.0 < raw < 450.0:
            return raw, True
        norm = self.obs_norm.get("supply_water_temperature_sensor", {})
        mean = float(norm.get("sample_mean", 340.0))
        std = float(norm.get("sample_std", math.sqrt(norm.get("sample_variance", 1.0))))
        dec = raw * std + mean
        if np.isfinite(dec) and 150.0 < dec < 450.0:
            return float(dec), True
        return float(fb), False

    def _zone_temperatures(self, obs):
        norm = self.obs_norm.get("zone_air_temperature_sensor", {})
        mean = float(norm.get("sample_mean", 295.0))
        std = float(norm.get("sample_std", math.sqrt(norm.get("sample_variance", 25.0))))
        raw = obs[self.zone_obs].astype(float)
        val = np.where((raw > 150.0) & (raw < 450.0), raw, raw * std + mean)
        fb = self.previous_observed if self.previous_observed is not None else np.mean(self.comfort_band)
        return np.where(np.isfinite(val) & (val >= 150.0) & (val <= 400.0), val, fb)

    def _hour(self, obs):
        s, c = self.field_index.get("hod_sin_000"), self.field_index.get("hod_cos_000")
        if s is None or c is None:
            return (self.start_hour + self.step_count / 12.0) % 24.0
        return (math.atan2(float(obs[s]), float(obs[c])) % (2.0 * math.pi)) * 12.0 / math.pi

    def _features(self, temp, outside, mode, slow):
        means = np.zeros(self.n_zones)
        for g in self.groups:
            if g.size:
                means[g] = np.average(temp[g], weights=self.zone_area[g])
        return np.column_stack((
            np.ones(self.n_zones),
            np.clip((outside - temp) / 20.0, -5.0, 5.0),
            np.clip((slow - temp) / 5.0, -5.0, 5.0),
            np.clip((means - temp) / 5.0, -5.0, 5.0),
            np.full(self.n_zones, float(mode)),
        ))

    def _arx_features(self, temp, outside, mode, delta, prev_power):
        return np.column_stack((
            np.ones(self.n_zones),
            np.clip((outside - temp) / 20.0, -5.0, 5.0),
            np.clip(delta, -8.0, 8.0),
            np.clip(prev_power / 1000.0, -100.0, 100.0),
            np.full(self.n_zones, float(mode)),
        ))

    def _learn(self, observed):
        old = self.previous_observed
        cur_delta = np.zeros(self.n_zones) if old is None else observed - old
        if old is not None and len(self.history) > 1:
            app = self.history[-2]
            feat_old = self._features(old, app["outside"], app["mode"], app["slow"])
            ref_drift = np.einsum("ij,ij->i", self.ref_theta[:, :5], feat_old) + self.ref_residual
            ref_g = self.ref_theta[:, 5] / 1000.0
            ref_pred = (old + ref_drift + ref_g * (app["conductance"] * app["supply"] + app["reheat"])) / (1.0 + ref_g * app["conductance"])
            ref_err = np.where(np.isfinite(observed - ref_pred), np.minimum(np.abs(observed - ref_pred), 2.0), 2.0)
            prev_ref_err = self.ref_error.copy()
            power = (app["conductance"] * (app["supply"] - observed) + app["reheat"]) / 1000.0
            x_ref = np.column_stack((feat_old, power))
            valid_ref = np.isfinite(x_ref).all(axis=1) & np.isfinite(cur_delta) & (np.abs(cur_delta) <= 3.0)
            if np.any(valid_ref):
                lo = np.zeros_like(self.ref_theta)
                hi = np.ones_like(self.ref_theta) * np.array([2.0, 5.0, 2.0, 2.0, 2.0, 1.0])
                lo[:, 0] = -2.0
                lo[:, 5] = 0.5 * self.ref_prior
                hi[:, 5] = 1.5 * self.ref_prior
                self.ref_theta[valid_ref], self.ref_cov[valid_ref] = bounded_rls(
                    self.ref_theta[valid_ref], self.ref_cov[valid_ref], x_ref[valid_ref],
                    cur_delta[valid_ref] - self.ref_residual[valid_ref], lo[valid_ref], hi[valid_ref], 0.997
                )
            rem_ref = np.clip(cur_delta - np.einsum("ni,ni->n", self.ref_theta, x_ref), -5.0, 5.0)
            self.ref_residual = np.clip(0.65 * self.ref_residual + 0.35 * rem_ref, -5.0, 5.0)
            self.ref_error = 0.94 * prev_ref_err + 0.06 * ref_err

            prev = self.history[-3] if len(self.history) > 2 else None
            prev_p = (prev["conductance"] * (prev["supply"] - old) + prev["reheat"]) if prev is not None else np.zeros(self.n_zones)
            before = self._arx_features(old, app["outside"], app["mode"], self.arx_prev_delta, prev_p)
            mult = 1.0 + self.arx_theta[:, 1] / 20.0
            arx_g = self.arx_theta[:, 5] / 1000.0
            arx_drift = np.einsum("ij,ij->i", self.arx_theta[:, :5], before) + self.arx_residual
            arx_pred = (mult * old + arx_drift + arx_g * (app["conductance"] * app["supply"] + app["reheat"])) / (mult + arx_g * app["conductance"])
            arx_err = np.where(np.isfinite(observed - arx_pred), np.minimum(np.abs(observed - arx_pred), 2.0), 2.0)
            self.arx_error = 0.94 * self.arx_error + 0.06 * arx_err
            endp = self._arx_features(observed, app["outside"], app["mode"], self.arx_prev_delta, prev_p)
            x_arx = np.column_stack((endp, power))
            valid_arx = np.isfinite(x_arx).all(axis=1) & np.isfinite(cur_delta) & (np.abs(cur_delta) <= 8.0)
            if np.any(valid_arx):
                cov = self.arx_cov[valid_arx]
                mag = np.max(np.sum(np.abs(cov), axis=2), axis=1)
                cov *= np.minimum(1.0, 10.0 / np.maximum(mag, 1e-12))[:, None, None]
                px = np.einsum("nij,nj->ni", cov, x_arx[valid_arx])
                den = 0.997 + np.einsum("ni,ni->n", x_arx[valid_arx], px)
                kg = px / np.maximum(den[:, None], 1e-9)
                innov = np.clip(cur_delta[valid_arx] - self.arx_residual[valid_arx] - np.einsum("ij,ij->i", self.arx_theta[valid_arx], x_arx[valid_arx]), -2.0, 2.0)
                prop = self.arx_theta[valid_arx] + kg * innov[:, None]
                lo = np.zeros_like(prop)
                hi = np.ones_like(prop) * np.array([2.0, 10.0, 0.99, 0.0, 2.0, 1.0])
                lo[:, 0], lo[:, 3] = -2.0, -4.0
                lo[:, 5], hi[:, 5] = 0.25 * self.arx_prior[valid_arx], 4.0 * self.arx_prior[valid_arx]
                prop = np.clip(prop, lo, hi)
                prop[:, 3] = np.maximum(prop[:, 3], -0.99 * prop[:, 5])
                self.arx_theta[valid_arx] = prop
                upd = (cov - np.einsum("ni,nj->nij", kg, px)) / 0.997
                self.arx_cov[valid_arx] = 0.5 * (upd + upd.transpose(0, 2, 1))
            rem_arx = np.clip(cur_delta - np.einsum("ij,ij->i", self.arx_theta, x_arx), -5.0, 5.0)
            rem_arx = np.where(np.isfinite(rem_arx), rem_arx, self.arx_residual)
            self.arx_residual = np.clip(0.65 * self.arx_residual + 0.35 * rem_arx, -5.0, 5.0)

        self.arx_observed = observed.copy()
        self.arx_prev_delta = cur_delta.copy()
        self.arx_cur_delta = cur_delta.copy()
        raw_resp = self.arx_theta[:, 5] / (1.0 + self.arx_theta[:, 1] / 20.0)
        ref_resp = self.ref_theta[:, 5]
        ratio = raw_resp / np.maximum(ref_resp, 0.01)
        self.storage_gate = (
            (self.step_count >= 24) & np.isfinite(raw_resp) & (raw_resp > 0.01)
            & np.isfinite(self.arx_error) & np.isfinite(self.ref_error) & (self.ref_error > 0.002)
            & (self.arx_error < 0.9 * self.ref_error) & (ratio >= 0.35) & (ratio <= 2.5)
        )
        self.theta = self.ref_theta.copy()
        self.residual = self.ref_residual.copy()
        self.model_error = self.ref_error.copy()

    def _free_drift(self, temp, outside, mode, observer_mode=False):
        base_feat = self._features(temp, outside, mode, self.slow_temperature)
        base = np.clip(np.einsum("ij,ij->i", self.ref_theta[:, :5], base_feat) + self.ref_residual, -5.0, 5.0)
        if not observer_mode or self.arx_observed is None or not np.any(self.storage_gate):
            return base
        prev = list(self.history)[-2] if len(self.history) >= 2 else None
        power = (prev["conductance"] * (prev["supply"] - temp) + prev["reheat"]) if prev is not None else np.zeros(self.n_zones)
        arx_f = self._arx_features(temp, outside, mode, self.arx_cur_delta, power)
        mult = 1.0 + self.arx_theta[:, 1] / 20.0
        stor = np.clip((np.einsum("ij,ij->i", self.arx_theta[:, :5], arx_f) + self.arx_residual) / mult, -5.0, 5.0)
        return np.where(self.storage_gate, stor, base)

    def _band(self, obs, temp):
        self.is_confirmed_empty = False
        now = bool(obs[self.comfort_now_index] > 0.5) if self.comfort_now_index is not None else (self.start_hour <= self._hour(obs) < self.end_hour)
        soon = bool(obs[self.comfort_soon_index] > 0.5) if self.comfort_soon_index is not None else now
        default = self.comfort_band if now else self.eco_band
        low, high = np.full(self.n_zones, default[0]), np.full(self.n_zones, default[1])
        valid = (self.zone_low_obs >= 0) & (self.zone_high_obs >= 0)
        if np.any(valid):
            sl, sh = obs[self.zone_low_obs[valid]].astype(float), obs[self.zone_high_obs[valid]].astype(float)
            good = (sl > 150.0) & (sh < 450.0) & (sh > sl)
            idx = np.flatnonzero(valid)[good]
            low[idx], high[idx] = sl[good], sh[good]
        hour = self._hour(obs)
        if now:
            low, high = np.maximum(low, self.comfort_band[0]), np.minimum(high, self.comfort_band[1])
        elif soon:
            rem = max(0.0, (self.start_hour - hour) % 24.0)
            p = float(np.clip(1.0 - rem / 1.0, 0.0, 1.0))
            low = np.full(self.n_zones, self.eco_band[0] + p * (self.comfort_band[0] - self.eco_band[0]))
            high = np.full(self.n_zones, self.eco_band[1] + p * (self.comfort_band[1] - self.eco_band[1]))
        else:
            low[:], high[:] = 274.0, 307.0
            self.is_confirmed_empty = True

        margin = 0.08 if (now or soon) else 0.0
        low, high = low + margin, high - margin
        if now:
            extra = np.minimum(np.clip(0.5 * (self.model_error - 0.08), 0.0, 0.25), 0.25 * np.maximum(high - low, 0.0))
            low, high = low + extra, high - extra
        if self.occupancy_index is not None:
            occ = float(obs[self.occupancy_index])
            raw_el = hour - self.start_hour
            el = 0.0 if abs(raw_el) <= 1e-6 else raw_el % 24.0
            dur = (self.end_hour - self.start_hour) % 24.0
            if np.isfinite(occ) and occ == 0.0 and (el >= self.EMPTY_CONFIRMATION_HOURS - 1e-6) and el < dur:
                self.is_confirmed_empty = True
                self.plan_mode, self.plan_hour = bool(now), hour
                return np.full(self.n_zones, 274.0), np.full(self.n_zones, 307.0), now

        # V28 UPGRADE 2: Smooth confidence-weighted margin relaxation on well-identified zones
        if (now or soon) and self.step_count >= 36:
            elig = np.isfinite(self.model_error) & (self.model_error >= 0.0) & (self.model_error <= 0.03)
            if np.any(elig):
                relax = np.clip((0.03 - self.model_error[elig]) / 0.03, 0.0, 1.0) * 0.055
                low[elig] -= relax
                high[elig] += relax

        if not now and soon:
            rem = (self.start_hour - hour) % 24.0
            if np.isfinite(rem) and 1e-6 < rem <= 1.0 + 1e-6:
                p = float(np.clip(1.0 - rem / 1.0, 0.0, 1.0))
                shaped = 3.0 * p ** 2 - 2.0 * p ** 3
                shift = (shaped - p) * (self.comfort_band[0] - self.eco_band[0])
                chg = np.isfinite(temp) & np.isfinite(self.model_error) & (self.model_error < 0.08) & (temp < self.comfort_band[0]) & (self.slow_temperature < self.comfort_band[0])
                if np.any(chg):
                    low[chg] = np.minimum(high[chg] - 0.05, low[chg] + shift)

        self.plan_mode, self.plan_hour = bool(now), hour
        return low, high, now

    def _normalization_limits(self, kind, n_low, n_high):
        cached = self._norm_cache.get(kind)
        if cached is not None:
            return cached
        spec = self.action_norm.get(kind) or next((v for k, v in self.action_norm.items() if str(k).endswith(kind)), None)
        if spec:
            res = (float(spec.get("min_native_value", n_low)), float(spec.get("max_native_value", n_high)),
                   float(spec.get("min_normalized_value", -1.0)), float(spec.get("max_normalized_value", 1.0)))
        else:
            res = (float(n_low), float(n_high), -1.0, 1.0)
        self._norm_cache[kind] = res
        return res

    def _native_action(self, kind, value, low, high):
        nl, nh, ol, oh = self._normalization_limits(kind, low, high)
        return np.clip(ol + (np.asarray(value) - nl) * (oh - ol) / max(nh - nl, 1e-12), ol, oh)

    @staticmethod
    def _decode_action(val, lim):
        nl, nh, ol, oh = lim
        return nl + (np.asarray(val, dtype=float) - ol) * (nh - nl) / (oh - ol)

    def _encode_action_upward(self, kind, desired, lim, d_low, d_high):
        enc = np.asarray(self._native_action(kind, desired, d_low, d_high), dtype=np.float32)
        dec = self._decode_action(enc, lim)
        enc = np.where(dec < desired, np.nextafter(enc, np.float32(np.inf)), enc).astype(np.float32)
        return np.clip(enc, -1.0, 1.0).astype(np.float32)

    def _operating_points(self, group, temp, high, outside):
        inside = float(np.average(temp[group], weights=self.zone_area[group]))
        # V28 UPGRADE 1: Add fine 0.25 K SAT points around the active cooling target
        c_tgt = float(np.clip(np.min(high[group]) - 1.5, 285.0, 305.0))
        fine = np.clip(np.array([c_tgt - 0.75, c_tgt - 0.25, c_tgt, c_tgt + 0.25, c_tgt + 0.75]), 285.0, 305.0)
        targets = np.unique(np.concatenate((self.BASE_SAT_TARGETS, fine)))
        sp = np.repeat(targets, 2)
        recirc = np.full_like(sp, self.MAX_RECIRCULATION)
        if outside < inside - 0.5:
            recirc[1::2] = np.clip((targets - outside) / max(inside - outside, 1e-6), 0.0, self.MAX_RECIRCULATION)
        if not (np.isfinite(inside) and np.isfinite(outside) and outside < inside - 0.5):
            return sp, recirc
        orig_sup = np.minimum(recirc * inside + (1.0 - recirc) * outside, sp)
        m_grid = self.RECIRC_GRID * inside + (1.0 - self.RECIRC_GRID) * outside
        feas = (self.RECIRC_GRID >= 0.0) & (self.RECIRC_GRID < self.MAX_RECIRCULATION) & (m_grid >= float(np.min(orig_sup))) & (m_grid <= float(np.max(orig_sup))) & (m_grid <= 305.0)
        r_add = self.RECIRC_GRID[feas]
        if not r_add.size:
            return sp, recirc
        return np.concatenate((sp, np.full(r_add.size, 305.0))), np.concatenate((recirc, r_add))

    def _candidate_objectives(self, group, temp, free, low, high, max_flow, outside, water):
        t, d, lo, hi = temp[group], free[group], low[group], high[group]
        resp, cap = self.theta[group, 5], max_flow[group]
        inside = float(np.average(t, weights=self.zone_area[group]))
        sp, recirc = self._operating_points(group, temp, high, outside)
        mixed = recirc * inside + (1.0 - recirc) * outside
        supply = np.minimum(mixed, sp)
        sa = supply[:, None]
        cool_need = np.maximum(t + d - hi, 0.0) * 1000.0 / resp
        heat_need = np.maximum(lo - t - d, 0.0) * 1000.0 / resp
        c_flow = cool_need[None, :] / (self.AIR_CAPACITY * np.maximum(hi[None, :] - sa, 0.05))
        h_flow = heat_need[None, :] / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - lo[None, :], 0.5))
        max_wh = self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * np.maximum(water - sa, 0.0)
        h_flow = np.minimum(h_flow, max_wh / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - sa, 0.1)))
        need_flow = np.maximum(c_flow, h_flow)
        frac = np.max(need_flow / cap[None, :], axis=1)
        press = np.clip(self.DESIGN_PRESSURE * frac ** 2, self.MIN_PRESSURE, self.DESIGN_PRESSURE)
        pr = np.sqrt(press / self.DESIGN_PRESSURE)
        dampers = np.clip(need_flow / (cap[None, :] * pr[:, None]), self.MIN_DAMPER, 1.0)
        flow = dampers * cap[None, :] * pr[:, None]
        cond = flow * self.AIR_CAPACITY
        w_reheat = np.maximum((lo[None, :] - t[None, :] - d[None, :]) * 1000.0 / resp[None, :] + cond * (lo[None, :] - sa), 0.0)
        r_lim = np.minimum(cond * np.maximum(self.MAX_DISCHARGE_K - sa, 0.0), max_wh)
        reheat = np.minimum(w_reheat, r_lim)
        pred = (t[None, :] + d[None, :] + resp[None, :] * (cond * sa + reheat) / 1000.0) / (1.0 + resp[None, :] * cond / 1000.0)
        viol = np.maximum(lo[None, :] - pred, 0.0) + np.maximum(pred - hi[None, :], 0.0)
        pen = np.sum(viol + 2.0 * viol ** 2, axis=1)
        tot_flow = flow.sum(axis=1)
        fan = tot_flow * press * (2.0 - recirc) / 0.9
        chiller = tot_flow * self.AIR_CAPACITY * np.maximum(mixed - supply, 0.0) / 3.5
        gas = reheat.sum(axis=1)
        obj = fan + chiller + 0.30 * gas + 65000.0 * pen
        off_v = np.maximum(lo - (t + d), 0.0) + np.maximum((t + d) - hi, 0.0)
        off_obj = 65000.0 * np.sum(off_v + 2.0 * off_v ** 2)
        return {"objective": obj, "off_objective": float(off_obj), "setpoint": sp, "recirc": recirc,
                "mixed": mixed, "supply": supply, "pressure": press, "dampers": dampers,
                "conductance": cond, "reheat": reheat, "predicted": pred}

    def _plain_choice(self, group, temp, drift, low, high, max_flow, outside, water):
        data = self._candidate_objectives(group, temp, drift, low, high, max_flow, outside, water)
        best = int(np.argmin(data["objective"]))
        if data["off_objective"] <= data["objective"][best]:
            return {"run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": 0.7,
                    "damper": np.full(group.size, self.MIN_DAMPER), "conductance": np.zeros(group.size),
                    "supply": np.full(group.size, data["mixed"][best]), "reheat": np.zeros(group.size)}
        return {"run": 1, "pressure": float(data["pressure"][best]), "setpoint": float(data["setpoint"][best]),
                "recirc": float(data["recirc"][best]), "damper": data["dampers"][best].copy(),
                "conductance": data["conductance"][best].copy(), "supply": np.full(group.size, data["supply"][best]),
                "reheat": data["reheat"][best].copy()}

    def _required_target(self, group, temp, free, low, max_flow, choice):
        if not choice["run"]:
            return 310.0
        sup = choice["supply"]
        h_need = np.maximum(low[group] - temp[group] - free[group], 0.0) * 1000.0 / self.theta[group, 5]
        des_flow = h_need / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - low[group], 0.5))
        des_cond = np.maximum(choice["conductance"], self.AIR_CAPACITY * np.minimum(des_flow, max_flow[group]))
        w_reh = np.maximum((low[group] - temp[group] - free[group]) * 1000.0 / self.theta[group, 5] + des_cond * (low[group] - sup), 0.0)
        feas_reh = np.minimum(w_reh, des_cond * np.maximum(self.MAX_DISCHARGE_K - sup, 0.0))
        act = feas_reh > 10.0
        if not np.any(act):
            return 310.0
        max_wc = self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * 0.95
        targets = sup + feas_reh / max_wc + 2.0
        return float(np.clip(np.max(targets[act]), 310.0, 350.0))

    def _choose_ahu(self, group, temp, free, low, high, max_flow, outside, water):
        normal = self._plain_choice(group, temp, free, low, high, max_flow, outside, water)
        self.required_water_target = max(self.required_water_target, self._required_target(group, temp, free, low, max_flow, normal))
        chosen = normal
        if (normal["run"] and self.plan_mode and self.history and self.arx_observed is not None
                and ((self.plan_hour - self.start_hour) % 24.0 < self.GUARD_FIRST_SERVICE_HOURS)
                and np.any(self.history[-1]["reheat"][group] > 50.0)):
            qual = self.storage_gate[group] & np.isfinite(self.arx_error[group]) & (self.arx_error[group] < 0.05) & (self.history[-1]["reheat"][group] > 50.0)
            prev = self.history[-1]
            pred = storage_temperature_step(
                temp[group], temp[group] - self.arx_observed[group],
                prev["conductance"][group], prev["supply"][group], prev["reheat"][group],
                normal["conductance"], normal["supply"], normal["reheat"],
                outside, self.plan_mode, self.arx_theta[group], self.arx_residual[group]
            )
            shortfall = np.maximum(low[group] - pred, 0.0)
            elig = qual & np.isfinite(pred) & (shortfall > 0.03)
            if np.any(elig):
                best, best_loss = normal, float(np.sum(shortfall[elig]))
                cum = np.zeros(group.size)
                best_lift = cum.copy()
                for _ in range(2):
                    pr_step = storage_temperature_step(
                        temp[group], temp[group] - self.arx_observed[group],
                        prev["conductance"][group], prev["supply"][group], prev["reheat"][group],
                        best["conductance"], best["supply"], best["reheat"],
                        outside, self.plan_mode, self.arx_theta[group], self.arx_residual[group]
                    )
                    gap = np.maximum(low[group] - pr_step, 0.0)
                    s_resp = self.arx_theta[group, 5] / (1.0 + self.arx_theta[group, 1] / 20.0)
                    inc = heating_target_increment(gap, self.theta[group, 5], s_resp, best["conductance"])
                    cum = np.where(elig, np.minimum(cum + np.clip(inc, 0.0, self.GUARD_LIMIT_K), self.GUARD_LIMIT_K), 0.0)
                    req = low.copy()
                    req[group] = np.minimum(high[group] - 0.05, low[group] + cum)
                    cand = self._plain_choice(group, temp, free, req, high, max_flow, outside, water)
                    if not cand["run"]:
                        break
                    rev = storage_temperature_step(
                        temp[group], temp[group] - self.arx_observed[group],
                        prev["conductance"][group], prev["supply"][group], prev["reheat"][group],
                        cand["conductance"], cand["supply"], cand["reheat"],
                        outside, self.plan_mode, self.arx_theta[group], self.arx_residual[group]
                    )
                    loss = float(np.sum(np.maximum(low[group][elig] - rev[elig], 0.0)))
                    if not np.isfinite(loss) or loss >= best_loss - 1e-6:
                        break
                    best, best_loss, best_lift = cand, loss, cum.copy()
                if best is not normal:
                    req_low = low.copy()
                    req_low[group] += best_lift
                    self.required_water_target = max(self.required_water_target, self._required_target(group, temp, free, req_low, max_flow, best))
                    chosen = best

        if chosen["run"]:
            heat = np.asarray(chosen["reheat"], dtype=float)
            act = heat > 10.0
            self.dispatch_reheat_w += float(heat.sum())
            if np.any(act):
                need = np.asarray(chosen["supply"]) + heat / (self.WATER_VALVE_CAPACITY * math.sqrt(20.0))
                self.dispatch_required_k = max(self.dispatch_required_k, float(np.max(need[act])))
        return chosen

    def _water_target(self, water_obs, water_valid):
        if water_valid and self.dispatch_reheat_w > 10.0:
            if water_obs < self.HOT_STORAGE_LOW_K:
                self.hot_storage_charging = True
            elif water_obs >= self.HOT_STORAGE_HIGH_K:
                self.hot_storage_charging = False
            target = self.HOT_STORAGE_HIGH_K if self.hot_storage_charging else self.DISPATCH_RELEASE_COMMAND_K
            self.held_water_target = float(target)
            self.water_reserve_ever_qualified = True
            return float(target)
        # V28 UPGRADE 3: Adaptive Boiler Dissipation Cancellation (332 K when confirmed empty, 338 K otherwise)
        cancel_thresh = 332.0 if self.is_confirmed_empty else 338.0
        if water_valid and self.dispatch_reheat_w <= 10.0 and water_obs >= cancel_thresh:
            self.held_water_target = self.DISPATCH_RELEASE_COMMAND_K
            self.water_reserve_ever_qualified = True
            return self.DISPATCH_RELEASE_COMMAND_K
        qual = self.step_count - self.last_heating_step < 72 * 12
        obs_c = float(np.clip(water_obs, 150.0, 450.0))
        if qual:
            self.water_reserve_ever_qualified = True
            cur = float(np.clip(self.required_water_target if np.isfinite(self.required_water_target) else 350.0, 310.0, 350.0))
            val = min(350.0, max(320.0, obs_c, cur))
            self.held_water_target = val
            return val
        self.held_water_target = None
        if self.water_reserve_ever_qualified:
            return float(np.clip(obs_c, 310.0, 350.0))
        return 310.0

    def get_action(self, obs):
        obs = np.asarray(obs, dtype=float).reshape(-1)
        water_obs, water_valid = self._tank_observation(obs)
        if water_valid:
            self.last_valid_water_obs = water_obs
        water_avail = self._temperature(obs, self.water_sensor, "supply_water_temperature_sensor", 340.0)
        self.required_water_target = 310.0
        self.dispatch_required_k = 310.0
        self.dispatch_reheat_w = 0.0

        observed = self._zone_temperatures(obs)
        if self.slow_temperature is None:
            self.slow_temperature = observed.copy()
        self._learn(observed)
        outside_ahu = np.array([self._temperature(obs, idx, "outside_air_temperature_sensor", 290.0) for idx in self.outside_obs])
        outside = outside_ahu[self.zone_ahu]
        mode = bool(obs[self.comfort_now_index] > 0.5) if self.comfort_now_index is not None else True
        temp = observed.copy()
        if self.history:
            last = self.history[-1]
            drift = self._free_drift(observed, last["outside"], last["mode"], observer_mode=True)
            raw_resp = self.arx_theta[:, 5] / (1.0 + self.arx_theta[:, 1] / 20.0)
            g = np.where(self.storage_gate, raw_resp, self.theta[:, 5]) / 1000.0
            temp = np.clip((observed + drift + g * (last["conductance"] * last["supply"] + last["reheat"])) / (1.0 + g * last["conductance"]), observed - 8.0, observed + 8.0)

        low, high, mode = self._band(obs, temp)
        free = self._free_drift(temp, outside, mode, observer_mode=False)
        max_flow = np.full(self.n_zones, 2.0)
        valid = self.zone_flow_obs >= 0
        if np.any(valid):
            fr = obs[self.zone_flow_obs[valid]]
            max_flow[valid] = np.where(np.isfinite(fr) & (fr > 0.0), fr, 2.0)
        max_flow = np.clip(max_flow, 0.01, 100.0)
        if np.any(temp + free < low):
            self.last_heating_step = self.step_count

        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        conductance, supply, reheat = np.zeros(self.n_zones), outside.copy(), np.zeros(self.n_zones)
        for i, group in enumerate(self.groups):
            if not group.size:
                continue
            ch = self._choose_ahu(group, temp, free, low, high, max_flow, float(outside_ahu[i]), float(water_avail))
            discrete[i] = ch["run"]
            continuous[self.temp_indices[i]] = self._native_action(f"{self.ahu_ids[i]}_supply_air_temperature_setpoint", ch["setpoint"], 285.0, 305.0)
            continuous[self.pressure_indices[i]] = self._native_action(f"{self.ahu_ids[i]}_supply_air_static_pressure_setpoint", ch["pressure"], 0.0, 2000.0)
            continuous[self.recirculation_indices[i]] = self._native_action(f"{self.ahu_ids[i]}_recirculation_percentage_command", ch["recirc"], 0.0, 1.0)
            continuous[self.damper_indices[group]] = self._native_action("supply_air_damper_percentage_command", ch["damper"], 0.0, 1.0)
            conductance[group], supply[group], reheat[group] = ch["conductance"], ch["supply"], ch["reheat"]

        if np.any(reheat > 10.0):
            self.last_heating_step = self.step_count
        water_target = self._water_target(water_obs, water_valid)
        valve_need = reheat / (self.WATER_VALVE_CAPACITY * np.maximum(water_avail - supply, 1.0))
        pressure_water = float(np.clip(np.max(valve_need) ** 2 * 1.05, 0.0, 20.0))
        if pressure_water > 1e-8:
            valves = np.clip(valve_need / math.sqrt(pressure_water), 0.0, 1.0)
            discrete[-1] = 1
        else:
            valves = np.zeros(self.n_zones)

        continuous[self.valve_indices] = self._native_action("reheat_valve_percentage_command", valves, 0.0, 1.0)
        if self.water_indices:
            continuous[self.water_indices[0]] = self._native_action("supply_water_temperature_setpoint", water_target, 310.0, 350.0)
        if len(self.pressure_indices) > self.num_ahus:
            continuous[self.pressure_indices[-1]] = self._native_action("differential_pressure_setpoint", pressure_water, 0.0, 20.0)

        actual_reheat = np.minimum(
            self.WATER_VALVE_CAPACITY * math.sqrt(pressure_water) * valves * np.maximum(water_avail - supply, 0.0),
            conductance * np.maximum(self.MAX_DISCHARGE_K - supply, 0.0),
        )
        if len(self.pressure_indices) > self.num_ahus and discrete[-1]:
            p_lim = self._normalization_limits("differential_pressure_setpoint", 0.0, 20.0)
            v_lim = self._normalization_limits("reheat_valve_percentage_command", 0.0, 1.0)
            p_idx = self.pressure_indices[-1]
            old_p = float(self._decode_action(continuous[p_idx], p_lim))
            old_v = np.clip(self._decode_action(continuous[self.valve_indices], v_lim), 0.0, 1.0)
            v_cap = min(1.0, v_lim[1])
            if np.isfinite(old_p) and old_p > 0.0 and v_cap > 0.0 and np.isfinite(old_v).all():
                f_prod = old_v * math.sqrt(old_p)
                min_p = (float(np.max(f_prod)) / v_cap) ** 2
                tgt_p = min(old_p, max(0.0, p_lim[0], min_p * 1.001))
                if 0.0 < tgt_p < old_p:
                    enc_p = self._encode_action_upward("differential_pressure_setpoint", tgt_p, p_lim, 0.0, 20.0)
                    new_p = float(self._decode_action(enc_p, p_lim))
                    if 0.0 < new_p < old_p and new_p <= 20.0:
                        des_v = f_prod / math.sqrt(new_p)
                        enc_v = self._encode_action_upward("reheat_valve_percentage_command", des_v, v_lim, 0.0, 1.0)
                        new_v = np.clip(self._decode_action(enc_v, v_lim), 0.0, 1.0)
                        new_prod = new_v * math.sqrt(new_p)
                        diff = new_prod - f_prod
                        tol = self.FLOW_TOL * np.maximum(1.0, f_prod)
                        if (not np.any(des_v > v_cap) and not np.any(new_v > v_cap + self.FLOW_TOL)
                                and not np.any(np.abs(diff) > tol) and not np.any(diff < -tol)
                                and new_p * float(np.sum(new_prod)) < old_p * float(np.sum(f_prod))):
                            continuous[p_idx] = enc_p
                            continuous[self.valve_indices] = enc_v
                            actual_reheat = np.minimum(
                                self.WATER_VALVE_CAPACITY * new_prod * np.maximum(water_avail - supply, 0.0),
                                conductance * np.maximum(self.MAX_DISCHARGE_K - supply, 0.0),
                            )

        self.history.append({"conductance": conductance, "supply": supply, "reheat": actual_reheat,
                             "outside": outside.copy(), "mode": mode, "slow": self.slow_temperature.copy()})
        self.slow_temperature += (temp - self.slow_temperature) / 48.0
        self.previous_observed = observed.copy()
        self.step_count += 1
        return {
            "continuous_action": np.clip(np.nan_to_num(continuous, nan=-1.0), -1.0, 1.0).astype(np.float32),
            "discrete_action": np.clip(discrete, 0, 1).astype(np.int32),
        }


class RLSBoostPolicy(ApexZeroRegretV28):
    """Lever 14: morning-recovery boost (relaxed V28 first-service guard).

    During occupied recovery (first 2 service hours, AHU running, reheat
    active, zone predicted short of the band) the guard lifts the heating
    TARGET low[group] so the myopic one-step optimizer overshoots into the
    band and shortens the persistent 06:00-08:00 cold-start shortfall.
    Banked guard: storage_gate + arx_error < 0.05, lift capped at 0.25 K.
    Lever: eligibility relaxed to arx_error < 0.08 & reheat > 20 W, cap
    raised to 0.75 K. No band change when no shortfall -> bit-identical
    elsewhere (same mechanism family as the V28 guard, different lever from
    the night standby floor).
    """
    BOOST_LIMIT_K = 0.75
    BOOST_ERR_K = 0.08
    BOOST_REHEAT_W = 20.0
    BOOST_WINDOW_H = 2.0

    def _choose_ahu(self, group, temp, free, low, high, max_flow, outside, water):
        normal = self._plain_choice(group, temp, free, low, high, max_flow, outside, water)
        self.required_water_target = max(self.required_water_target, self._required_target(group, temp, free, low, max_flow, normal))
        chosen = normal
        if (normal["run"] and self.plan_mode and self.history and self.arx_observed is not None
                and ((self.plan_hour - self.start_hour) % 24.0 < self.BOOST_WINDOW_H)
                and np.any(np.asarray(normal["reheat"], dtype=float) > self.BOOST_REHEAT_W)):
            qual = (np.isfinite(self.arx_error[group]) & (self.arx_error[group] < self.BOOST_ERR_K)
                    & (self.history[-1]["reheat"][group] > self.BOOST_REHEAT_W))
            prev = self.history[-1]
            pred = storage_temperature_step(
                temp[group], temp[group] - self.arx_observed[group],
                prev["conductance"][group], prev["supply"][group], prev["reheat"][group],
                normal["conductance"], normal["supply"], normal["reheat"],
                outside, self.plan_mode, self.arx_theta[group], self.arx_residual[group]
            )
            shortfall = np.maximum(low[group] - pred, 0.0)
            elig = qual & np.isfinite(pred) & (shortfall > 0.03)
            if np.any(elig):
                best, best_loss = normal, float(np.sum(shortfall[elig]))
                cum = np.zeros(group.size)
                best_lift = cum.copy()
                for _ in range(2):
                    pr_step = storage_temperature_step(
                        temp[group], temp[group] - self.arx_observed[group],
                        prev["conductance"][group], prev["supply"][group], prev["reheat"][group],
                        best["conductance"], best["supply"], best["reheat"],
                        outside, self.plan_mode, self.arx_theta[group], self.arx_residual[group]
                    )
                    gap = np.maximum(low[group] - pr_step, 0.0)
                    s_resp = self.arx_theta[group, 5] / (1.0 + self.arx_theta[group, 1] / 20.0)
                    inc = heating_target_increment(gap, self.theta[group, 5], s_resp, best["conductance"])
                    cum = np.where(elig, np.minimum(cum + np.clip(inc, 0.0, self.BOOST_LIMIT_K), self.BOOST_LIMIT_K), 0.0)
                    req = low.copy()
                    req[group] = np.minimum(high[group] - 0.05, low[group] + cum)
                    cand = self._plain_choice(group, temp, free, req, high, max_flow, outside, water)
                    if not cand["run"]:
                        break
                    rev = storage_temperature_step(
                        temp[group], temp[group] - self.arx_observed[group],
                        prev["conductance"][group], prev["supply"][group], prev["reheat"][group],
                        cand["conductance"], cand["supply"], cand["reheat"],
                        outside, self.plan_mode, self.arx_theta[group], self.arx_residual[group]
                    )
                    loss = float(np.sum(np.maximum(low[group][elig] - rev[elig], 0.0)))
                    if not np.isfinite(loss) or loss >= best_loss - 1e-6:
                        break
                    best, best_loss, best_lift = cand, loss, cum.copy()
                if best is not normal:
                    req_low = low.copy()
                    req_low[group] += best_lift
                    self.required_water_target = max(self.required_water_target, self._required_target(group, temp, free, req_low, max_flow, best))
                    chosen = best

        if chosen["run"]:
            heat = np.asarray(chosen["reheat"], dtype=float)
            act = heat > 10.0
            self.dispatch_reheat_w += float(heat.sum())
            if np.any(act):
                need = np.asarray(chosen["supply"]) + heat / (self.WATER_VALVE_CAPACITY * math.sqrt(20.0))
                self.dispatch_required_k = max(self.dispatch_required_k, float(np.max(need[act])))
        return chosen



class RLSCold(ApexZeroRegretV28):
    COLD_STANDBY_MINIMUM_K = None
    COLD_STANDBY_THRESHOLD_K = 265.0

    def _band(self, obs, temp):
        low, high, now = super()._band(obs, temp)
        if self.COLD_STANDBY_MINIMUM_K is not None and self.is_confirmed_empty and self.outside_obs:
            oats = [self._temperature(obs, idx, "outside_air_temperature_sensor", 290.0)
                    for idx in self.outside_obs]
            if oats and min(oats) < self.COLD_STANDBY_THRESHOLD_K:
                low = np.maximum(low, self.COLD_STANDBY_MINIMUM_K)
        return low, high, now


class RLSColdBoost(RLSBoostPolicy, RLSCold):
    pass
