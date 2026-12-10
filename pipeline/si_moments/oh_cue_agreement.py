#!/usr/bin/env python3
"""Do OmniHead's labels agree with the cues that observers cite? (exploratory; no model run.)
For every core event with OmniHead predictions (make_oh_features.py: one prediction for every second frame between the first and the last
of the 16 time points, i.e. from 2 s before the annotated start to the annotated end), a signal is the MAXIMUM over these frames of a
probability that OmniHead outputs. The score of a cue is the AUC of its signal for events in which the observer cited the cue against
events in which the observer did not, per condition, with a bootstrap over components. A cue is reported for a condition if it is cited in
at least 40 events from at least 15 components (the rule of the frozen-model study). An uncited cue is not thereby absent, so the AUC
measures agreement with what observers cite, not detection accuracy. The mapping below was fixed before any result was computed:
  head_nod <- gesture Nod        head_shake <- gesture Shake      head_tilt <- gesture Tilt      head_turn_away <- gesture Turn
  brows_raise <- mean(AU1, AU2)  brows_frown <- AU4               mouth_smile <- AU12            mouth_laugh <- expression Happy
  mouth_mouth_open <- mean(AU25, AU26)   mouth_lip_press <- max(AU23, AU24)   eyes_close_or_blink <- blink   eyes_squint <- AU7
  eyes_look_away <- largest horizontal gaze component |gx|
 out: results/vl2/oh_cues.json
  oh_cue_agreement.py [--boot 2000]"""
from __future__ import annotations
import argparse, json
import numpy as np, pandas as pd
from analysis_common import R, auc_ci

ROOT = R.parent; AU = ["AU1", "AU2", "AU4", "AU6", "AU7", "AU10", "AU12", "AU15", "AU23", "AU24", "AU25", "AU26"]; G = ["None", "Nod", "Shake", "Tilt", "Turn", "Up_down"]; E = ["Neutral", "Anger", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Other"]
sm = lambda x: (lambda e: e / e.sum(-1, keepdims=True))(np.exp(x - x.max(-1, keepdims=True))); sg = lambda x: 1.0 / (1.0 + np.exp(-x))

def signals(z) -> dict:
    g, ex, au, bl = sm(z["d_head_gesture"]), sm(z["d_expression"]), sg(z["d_action_unit"]), sm(z["d_blink"])[:, 1]; gz = z["d_gaze"]; gz = gz / np.maximum(np.linalg.norm(gz, axis=-1, keepdims=True), 1e-6)
    a = lambda n: au[:, AU.index(n)]
    return {"head_nod": g[:, 1].max(), "head_shake": g[:, 2].max(), "head_tilt": g[:, 3].max(), "head_turn_away": g[:, 4].max(), "brows_raise": ((a("AU1") + a("AU2")) / 2).max(), "brows_frown": a("AU4").max(),
            "mouth_smile": a("AU12").max(), "mouth_laugh": ex[:, 4].max(), "mouth_mouth_open": ((a("AU25") + a("AU26")) / 2).max(), "mouth_lip_press": np.maximum(a("AU23"), a("AU24")).max(),
            "eyes_close_or_blink": bl.max(), "eyes_squint": a("AU7").max(), "eyes_look_away": np.abs(gz[:, 0]).max()}

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--boot", type=int, default=2000); a = ap.parse_args(); rng = np.random.default_rng(0)
    d = pd.read_parquet(R / "manifests/facedyn_data.parquet"); d = d[d.has_frames].set_index("event_id"); cues = pd.read_parquet(R / "manifests/cues_3pv.parquet").set_index("event_id"); rows = {}
    for e in d.index:
        f = ROOT / "data/facedyn/oh" / f"{e}.npz"
        if not f.exists(): continue
        z = np.load(f, allow_pickle=True)
        if "d_head_gesture" in z and len(z["dense_frame"]) > 0: rows[e] = signals(z)
    s = pd.DataFrame(rows).T; print(len(s), "of", len(d), "events with OmniHead predictions"); out = {"_n": int(len(s)), "rows": []}
    for cond in ("improvised", "naturalistic"):
        ev = [e for e in s.index if d.loc[e, "condition"] == cond]; comp = d.loc[ev, "component_id"].to_numpy()
        for cue in s.columns:
            y = cues.reindex(ev)[f"llm_{cue}"].fillna(False).to_numpy(bool)
            if y.sum() < 40 or len(np.unique(comp[y])) < 15: continue
            r = auc_ci(s.loc[ev, cue].to_numpy(float), y, comp, a.boot, rng); out["rows"].append({"cue": cue, "condition": cond, "n": len(ev), **r})
    t = pd.DataFrame(out["rows"]); pd.set_option("display.width", 200)
    print(t.assign(auc=t.auc.round(3), lo=t.lo.round(3), hi=t.hi.round(3)).to_string(index=False))
    (R / "results/vl2/oh_cues.json").write_text(json.dumps(out, indent=1)); print("written", R / "results/vl2/oh_cues.json"); return 0

if __name__ == "__main__":
    raise SystemExit(main())
