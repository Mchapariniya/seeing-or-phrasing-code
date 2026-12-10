#!/usr/bin/env python3
"""OmniHead as the facial-behaviour encoder of the describer (replaces the FaceXFormer encoder of make_fx_features.py).

OmniHead (Idiap; code and weights in <root>/omnihead, weights CC-BY-NC-4.0) is a video model: an Omnivore Swin-T video encoder and a decoder
with one learned query token per task (head gesture, blink, saccade, expression, action units, valence/arousal, gaze). It reads 16 frames at
about 15 frames per second (every second frame of a 30 fps video, about one second), cropped around ONE head box, and predicts per frame.
We use the released two-stage pipeline unchanged and import it; nothing of its code is copied here:
  stage 1  its head detector (YOLO11-m) and tracker (BoT-SORT) on the full-view target clip of the moment (data/omni_media/solo, 406x720, 30 fps);
           gaps interpolated, boxes smoothed over 5 frames, tracks with a mean box width below 40 px dropped (its defaults for small heads);
           the primary track is the one with the largest length x mean area (each clip shows one participant).
           The full-view clip is used because the detector finds the head in every sampled frame there, whereas our face close-ups cut the
           top of the head in most frames (repo/_work/oh_boxdiag.py: 100% detected, against a head box fully inside the close-up in 16%).
  stage 2  for an anchor frame, the model receives the 16-frame window around it (anchor at position 8 of 16), all frames cropped with the
           anchor's head box by OmniHead's own transform, and the outputs at the anchor position are kept.
Anchors per moment:
  (a) the 16 time points of the describer (times of data/facedyn/frames/<event>.npz): the 7 task tokens and the pooled feature map
      (8 x 256 per time point), the feature map pooled to 4 x 4 (16 x 256), and the raw predictions;
  (b) every second frame between the first and the last of these time points (15 per second): raw predictions only (for the comparison of
      OmniHead's labels with the cues that observers cite).
Frames are decoded once, sequentially, and handed to OmniHead's dataset from memory (no re-encoding, exact frame indices).

 out: data/facedyn/oh/<event>.npz ; with --collect: data/facedyn/oh_feat.npy float16 [events, 16, 8, 256], oh_smap.npy float16 [events, 16, 16, 256],
      oh_index.parquet (event_id, row, status, n_anchor_in_track), oh_status.csv
 run in the OmniHead environment (jobs/35_run_oh.sbatch):
  make_oh_features.py --shard 0 --n-shards 3 [--limit 8]      make_oh_features.py --collect"""
from __future__ import annotations
import argparse, glob, json, os, shutil, tempfile, time, traceback
from pathlib import Path
import numpy as np
from si_root import ROOT


R = ROOT; OUT = R / "data/facedyn/oh"; N_T, WIN = 16, 16
TASKS = ["head_gesture", "blink", "saccade", "expression", "action_unit", "valence_arousal", "gaze"]

class MemReader:
    """the frames of one clip in memory, with the indexing that OmniHead's dataset uses on its video reader (list of 0-based indices -> RGB frames)"""
    def __init__(self, frames_rgb): self.f = frames_rgb
    def __getitem__(self, idx): return [self.f[i] for i in idx] if isinstance(idx, (list, tuple, np.ndarray)) else self.f[idx]
    def __len__(self): return len(self.f)

def events(limit: int = 0):
    import pandas as pd
    d = pd.read_parquet(R / "pipeline/manifests/facedyn_data.parquet"); d = d[d.has_frames].sort_values("event_id").reset_index(drop=True)
    ce = pd.read_parquet(R / "pipeline/manifests/core_events.parquet").set_index("event_id"); tasks = pd.read_csv(R / "pipeline/manifests/crop_tasks.csv").set_index("crop_id")
    cm = pd.read_csv(R / "pipeline/manifests/crop_map.csv"); cm = cm[cm.role == "target"].set_index("event_id").crop_id
    rows = []
    for e in d.event_id:
        r = ce.loc[e]; end = float(r.canon_end); start = max(float(r.canon_start) - 5.0, end - 30.0, float(tasks.loc[cm[e], "w0"]))   # start of the target clip (make_face_track.py)
        rows.append((e, start))
    return rows[:limit] if limit else rows

def extract(a) -> int:
    import cv2, torch
    import omnihead.extraction_head_tracks as EHT
    import omnihead.extraction_omnihead as EOH
    from omnihead import extract_head_tracks
    from omnihead.extraction.dataset import AnnotationNPY, TransformBase, VideoDataset
    from omnihead.model import register_feature_hooks
    todo = [x for i, x in enumerate(events(a.limit)) if i % a.n_shards == a.shard]; OUT.mkdir(parents=True, exist_ok=True)
    if a.reverse: todo = todo[::-1]   # a second job on the same shard meets the first one in the middle (finished events are skipped)
    def save(dst, **kw):   # written under another name and renamed, so that a file is complete or absent
        tmpf = dst.with_name(dst.stem + f".part{os.getpid()}.npz"); np.savez_compressed(tmpf, **kw); os.replace(tmpf, dst)
    yolo = EHT.load_model(); model = EOH.load_model(None, device="cuda"); EHT.load_model = lambda: yolo           # models are loaded once and reused for every clip
    assert list(model.decoder.facedecoder.task_token_names) == TASKS, model.decoder.facedecoder.task_token_names
    col, _ = register_feature_hooks(model, window_size=WIN); smap = {}
    model.decoder.facedecoder.proj.register_forward_hook(lambda m, i, o: smap.__setitem__("x", torch.nn.functional.adaptive_avg_pool2d(o.detach().float(), 4).flatten(2).transpose(1, 2).reshape(-1, WIN, 16, o.shape[1])))
    mid = WIN // 2 - 1
    def reset_tracker():   # the tracker keeps its state between calls (persist=True): start every clip with a fresh one
        p = getattr(yolo, "predictor", None)
        for t in (getattr(p, "trackers", None) or []):
            try: t.reset()
            except Exception: pass
        try:
            from ultralytics.trackers.basetrack import BaseTrack; BaseTrack.reset_id()
        except Exception: pass
    def run(clip, track_npy, track, anchors, frames):
        key = lambda f: f"frame_{f:08d}"; ds = VideoDataset(image_keys=[key(f) for f in anchors], video_path=str(clip), window_size=WIN, transforms=EOH.DEFAULT_TRANSFORM,
                          additional_annotation=[AnnotationNPY(file_path=str(track_npy), transform=TransformBase(in_feature_key="head_bbox_xyxy", out_feature_key="head_bbox", invalide_value=np.array([0, 0, 0, 0], dtype=np.float32)))])
        ds.image_key_set = set(track.keys()); ds._get_vr = lambda path: MemReader(frames)      # window frames inside the track are valid (not only the anchors); frames come from memory
        ds.image_key_set = {k for k in ds.image_key_set if 1 <= int(k.split("_")[-1]) <= len(frames)}
        out = {}
        for s in range(0, len(ds), a.batch):
            items = [ds[i] for i in range(s, min(s + a.batch, len(ds)))]; x = torch.stack([it["images"] for it in items]).cuda()
            with torch.no_grad(): p = model(x)
            p = {**{k: v.float() for k, v in p.items()}, **{k: v.float() for k, v in col.items()}, "smap": smap["x"], "head_bbox": torch.stack([torch.as_tensor(np.asarray(it["head_bbox"])) for it in items]).float()}
            for k, v in p.items(): out.setdefault(k, []).append(v[:, mid].cpu().numpy())
        return {k: np.concatenate(v) for k, v in out.items()}
    t0 = time.time(); n_done = 0; stat = {}
    for eid, start in todo:
        dst = OUT / f"{eid}.npz"
        if dst.exists() and dst.stat().st_size > 0 and not a.overwrite: stat["cached"] = stat.get("cached", 0) + 1; continue
        tmp = tempfile.mkdtemp(prefix="oh_", dir=a.tmp); meta = {"event_id": eid, "status": "ok"}
        try:
            clip = R / "data/omni_media/solo" / f"{eid}.mp4"; times = np.load(R / "data/facedyn/frames" / f"{eid}.npz")["times"].astype(float)
            cap = cv2.VideoCapture(str(clip)); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0; frames = []
            while True:
                ok, fr = cap.read()
                if not ok: break
                frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            cap.release(); n = len(frames); meta.update(fps=float(fps), n_frames=n, clip_start=float(start)); assert n > 0, "no frames"
            reset_tracker(); work = Path(tmp) / f"{eid}.mp4"; os.symlink(clip, work)
            extract_head_tracks(clip_path=str(work), output_dir=tmp, conf_thr=0.5, iou=0.5, filter_head_size=a.min_head, interpolate=True, smooth=True, smooth_window_size=5)
            npys = sorted(glob.glob(str(Path(tmp) / eid / "tracks" / "track_head_*.npy"))); best, score = None, -1.0
            for f in npys:
                d = np.load(f, allow_pickle=True).item(); b = np.array([v["head_bbox_xyxy"][:4] for v in d.values()], float) if d else np.zeros((0, 4))
                sc = len(d) * float(((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])).mean()) if len(d) else 0.0
                if sc > score: best, score, track = f, sc, d
            meta["n_tracks"] = len(npys)
            want = np.clip(np.round((times - start) * fps).astype(int) + 1, 1, n)                 # 1-based frame number of each of the 16 time points
            if best is None:
                meta["status"] = "no_head"; save(dst, tok=np.zeros((N_T, 8, 256), np.float16), smap=np.zeros((N_T, 16, 256), np.float16), in_track=np.zeros(N_T, bool), want=want, meta=json.dumps(meta))
            else:
                tk = np.array(sorted(int(k.split("_")[-1]) for k in track if 1 <= int(k.split("_")[-1]) <= n)); use = np.array([tk[np.abs(tk - w).argmin()] for w in want]); in_track = np.isin(want, tk)
                dense = np.array([f for f in range(int(want[0]), int(want[-1]) + 1, 2) if f in set(tk.tolist())], int)
                A = run(work, best, track, sorted(set(use.tolist()) | set(dense.tolist())), frames); order = {f: i for i, f in enumerate(sorted(set(use.tolist()) | set(dense.tolist())))}
                ia = np.array([order[f] for f in use]); idn = np.array([order[f] for f in dense], int)
                tok = np.stack([A["feature_map"][ia]] + [A[f"token_{t}"][ia] for t in TASKS], 1)
                w_ = np.array([v["head_bbox_xyxy"][2] - v["head_bbox_xyxy"][0] for v in track.values()], float)
                meta.update(track_len=int(len(tk)), track_cover=float(len(tk) / n), head_width_mean=float(w_.mean()), n_anchor_in_track=int(in_track.sum()), n_dense=int(len(dense)))
                save(dst, tok=tok.astype(np.float16), smap=A["smap"][ia].astype(np.float16), in_track=in_track, want=want, used=use, bbox=A["head_bbox"][ia].astype(np.float32),
                                    dense_frame=dense, **{f"a_{t}": A[t][ia].astype(np.float32) for t in TASKS}, **{f"d_{t}": A[t][idn].astype(np.float32) for t in TASKS}, meta=json.dumps(meta))
        except Exception as e:  # noqa: BLE001
            meta["status"] = "failed"; meta["error"] = f"{type(e).__name__}: {e}"; (OUT / f"{eid}.failed.json").write_text(json.dumps({**meta, "trace": traceback.format_exc()})); torch.cuda.empty_cache()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        stat[meta["status"]] = stat.get(meta["status"], 0) + 1; n_done += 1
        if n_done % 50 == 0 or n_done <= 3: print(f"  {n_done}/{len(todo)} {stat} {time.time() - t0:.0f}s ({(time.time() - t0) / n_done:.2f} s/event) last: {json.dumps(meta)[:300]}", flush=True)
    print(f"DONE shard {a.shard}/{a.n_shards}: {len(todo)} events {stat} in {time.time() - t0:.0f}s", flush=True); return 0

def collect(a) -> int:
    import pandas as pd
    ev = [e for e, _ in events(a.limit)]; sfx = "_smoke" if a.limit else ""; base = R / "data/facedyn"
    feat = np.lib.format.open_memmap(base / f"oh_feat{sfx}.npy", mode="w+", dtype=np.float16, shape=(len(ev), N_T, 8, 256)); sm = np.lib.format.open_memmap(base / f"oh_smap{sfx}.npy", mode="w+", dtype=np.float16, shape=(len(ev), N_T, 16, 256)); rows = []
    for i, e in enumerate(ev):
        f = OUT / f"{e}.npz"
        if not f.exists(): rows.append({"event_id": e, "row": i, "status": "missing"}); feat[i] = 0; sm[i] = 0; continue
        z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); feat[i] = z["tok"]; sm[i] = z["smap"]
        rows.append({"event_id": e, "row": i, "status": m["status"], "n_anchor_in_track": int(z["in_track"].sum()), "n_tracks": m.get("n_tracks"), "track_cover": m.get("track_cover"), "head_width_mean": m.get("head_width_mean"), "n_dense": m.get("n_dense", 0), "n_frames": m.get("n_frames")})
    feat.flush(); sm.flush(); d = pd.DataFrame(rows); d.to_parquet(base / f"oh_index{sfx}.parquet", index=False); d.to_csv(base / f"oh_status{sfx}.csv", index=False)
    ok = d[d.status == "ok"]; print(len(d), "events;", d.status.value_counts().to_dict())
    if len(ok): print("ok events: all 16 time points inside the head track %.3f; mean time points inside %.2f; head width px median %.0f [%.0f, %.0f]; track covers %.3f of the clip frames (median); clips with more than one track %.3f; anchors with predictions per event (median) %d"
                      % ((ok.n_anchor_in_track == N_T).mean(), ok.n_anchor_in_track.mean(), ok.head_width_mean.median(), ok.head_width_mean.quantile(.1), ok.head_width_mean.quantile(.9), ok.track_cover.median(), (ok.n_tracks > 1).mean(), ok.n_dense.median()))
    bad = int((d.status != "ok").sum())
    print("token norm (mean over ok events): feature map %.2f, task tokens %.2f" % (float(np.linalg.norm(feat[ok.row.to_numpy()[:200], :, 0].astype(np.float32), axis=-1).mean()), float(np.linalg.norm(feat[ok.row.to_numpy()[:200], :, 1:].astype(np.float32), axis=-1).mean())) if len(ok) else "")
    if not a.limit and bad > 0.02 * len(d): print(f"STOP: {bad} of {len(d)} events without OmniHead features (more than 2%)"); return 1
    return 0

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--n-shards", type=int, default=1); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=24); ap.add_argument("--min-head", type=int, default=40, help="tracks with a mean box width below this many pixels are dropped (OmniHead's filter_head_size)")
    ap.add_argument("--tmp", default=os.environ.get("TMPDIR") or "/tmp"); ap.add_argument("--overwrite", action="store_true"); ap.add_argument("--reverse", action="store_true"); ap.add_argument("--collect", action="store_true"); a = ap.parse_args()
    return collect(a) if a.collect else extract(a)

if __name__ == "__main__":
    raise SystemExit(main())
