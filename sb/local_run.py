"""Локальный прогон одного сценария: local_run.py <building> <weather> <standby_K|none> <threshold_K> [steps]
Запускать из starter-kit (относительные пути config.gin). Печатает mean reward (score = -mean)."""
import sys, time, os
sys.path.insert(0, os.getcwd())
b, w, sk, tk = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
steps = int(sys.argv[5]) if len(sys.argv) > 5 else 8640
po = sys.argv[6] if len(sys.argv) > 6 else ""
kv = dict(x.split("=") for x in po.split(";") if x); pk = kv.pop("policy", "hot")
po_f = ";".join(f"{k}={v}" for k, v in kv.items())
fn, cls = {"hot": ("policy282.py", "SaturatedHotLoopPolicy"), "rls": ("policy_rls.py", "RLSCold"), "rlsb": ("policy_rls.py", "RLSColdBoost")}[pk]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), fn), encoding="utf-8").read()
g = {"__name__": fn[:-3]}
exec(compile(src, fn, "exec"), g)
Base = g[cls]
Pol = type("LocalVariant", (Base,), {"COLD_STANDBY_MINIMUM_K": None if sk == "none" else float(sk),
                                      "COLD_STANDBY_THRESHOLD_K": tk,
                                      **({"DEFAULTS": {**Base.DEFAULTS, **{k: float(v) for k, v in (x.split("=") for x in po_f.split(";") if x)}}} if hasattr(Base, "DEFAULTS") else {})})
from smart_buildings import evaluate as ev
SimulationTracker = ev.SimulationTracker
t0 = time.time()
d = ev.Path("smart_buildings/training_scenarios") / b / w
env = ev.load_hybrid_environment(d / "config.gin")
env.metrics_path = None
env._occupancy_normalization_constant = 125.0
meta = ev.create_building_meta_data(env, d)
pol = ev.initialize_policy(Pol, meta, env.action_spec())
tr = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
res = ev.run_policy(env, tr, pol, steps)
print(f"RESULT {b} {w} standby={sk} thr={tk} p={po or "-"} steps={res['num_steps']} mean={res['mean_reward']:.6f} score={-res['mean_reward']:.6f} sec={time.time()-t0:.0f}", flush=True)
