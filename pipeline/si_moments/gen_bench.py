#!/usr/bin/env python3
"""Zero-shot benchmark rows (after FEC-Bench, arXiv 2501.07978 Sect. 5.2): frozen open models answer the SAME instruction on the SAME test
events as the tuned models. Each model sees the muted target clip with its own preprocessing (2 frames per second, as in the frozen-model
study), the interval of interest, the transcript, the instruction and the answer form. No audio, no tuning, greedy decoding, 90 new tokens.
  --model omni   Qwen2.5-Omni-7B        (shared env)      --model vl   Qwen2.5-VL-7B-Instruct (shared env)
  --model ming   Ming-Lite-Omni         (env_ming; jobs/34_run_ming_py.sbatch)
  --model vl32   Qwen2.5-VL-32B-Instruct (shared env, 80 GB GPU)     --model vl3   VideoLLaMA3-7B (env_ming: transformers 4.45, decord, flash-attn)
  --model gemma  Google Gemma 4 31B-it (env_vllm, transformers 5; jobs/37_run_vllm_py.sbatch, 80 GB GPU)
  --model nemo   NVIDIA Nemotron 3.5 Super VL, 4-bit weights, served locally with vLLM (env_vllm; jobs/36_run_nemotron.sbatch, one H200)
  gen_bench.py --build-inputs            writes manifests/bench_inputs.parquet (event_id, prompt, clip, dur) for the test events (shared env)
Output: results/vl2/bench_<model>_eval/gen.csv with the columns of eval_vl2.py, so parse_gen_cues.py, judge_vl2.py, gap_closure_vl2.py and
score_vl2.py apply unchanged.     gen_bench.py --model omni [--limit 8]"""
from __future__ import annotations
import argparse, csv, os, sys, time
from pathlib import Path
import pandas as pd
from si_root import ROOT


R = ROOT; INP = R / "pipeline/manifests/bench_inputs.parquet"

def build_inputs() -> int:
    from omni_core import Events
    d = pd.read_parquet(R / "pipeline/manifests/facedyn_data.parquet").set_index("event_id"); sp = pd.read_parquet(R / "pipeline/manifests/facedyn_split.parquet")
    ev = Events(); rows = []
    for e in sorted(sp[sp.split == "test"].event_id):
        x = ev.info(e); r = d.loc[e]
        rows.append({"event_id": e, "prompt": x["header"] + "\n" + r.transcript + "\n\n" + r.instruction + "\n" + r.format, "clip": str(x["solo"]), "dur": float(x["dur"]), "exists": Path(x["solo"]).exists()})
    df = pd.DataFrame(rows); df.to_parquet(INP, index=False); print(len(df), "test events;", int(df.exists.sum()), "clips exist\n--- example prompt ---\n" + df.prompt.iloc[0]); return 0

def clean(model: str) -> int:
    """One rule for all untuned benchmark models: the answer ends after the first sentence of the State part (the form asks for one sentence;
    Qwen2.5-Omni otherwise continues with unrelated dialogue). The raw answer is kept in the column text_raw. Idempotent."""
    import re
    f = R / "pipeline/results/vl2" / f"bench_{model}_eval/gen.csv"; g = pd.read_csv(f)
    if "text_raw" not in g: g["text_raw"] = g.text
    def first(s):
        s = str(s) if isinstance(s, str) else ""; m = re.match(r"\s*(.+?[.!?])(\s|$)", s, re.S); return (m.group(1) if m else s).strip()
    beh = g.text_raw.fillna("").map(lambda t: t.partition("State:")[0].replace("Behaviour:", "").strip()); st = g.text_raw.fillna("").map(lambda t: first(t.partition("State:")[2]))
    changed = int((st != g.text_raw.fillna("").map(lambda t: t.partition("State:")[2].strip())).sum())
    g["behaviour"] = beh; g["state"] = st; g["text"] = [("Behaviour: " + b + " State: " + s).strip() if s else t for b, s, t in zip(beh, st, g.text_raw.fillna(""))]
    g.to_csv(f, index=False); print(f"{model}: {len(g)} answers, {changed} cut after the first state sentence; mean words behaviour {beh.str.split().str.len().mean():.1f}, state {st.str.split().str.len().mean():.1f}"); return 0

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--model", choices=["omni", "vl", "vl32", "vl3", "ming", "nemo", "gemma"]); ap.add_argument("--clean", action="store_true"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--build-inputs", action="store_true")
    ap.add_argument("--fps", type=float, default=2.0); ap.add_argument("--max-pixels", type=int, default=200704); ap.add_argument("--max-new", type=int, default=90)
    ap.add_argument("--port", type=int, default=8000, help="nemo: port of the local vLLM server started by jobs/36_run_nemotron.sbatch"); ap.add_argument("--think", action="store_true", help="nemo: reasoning mode on (off by default, as the other models answer directly)"); a = ap.parse_args()
    if a.build_inputs: return build_inputs()
    if a.clean: return clean(a.model)
    d = pd.read_parquet(INP); d = d[d.exists]; d = d.head(a.limit) if a.limit else d
    out = R / "pipeline/results/vl2" / f"bench_{a.model}_eval"; out.mkdir(parents=True, exist_ok=True); f = out / ("gen_smoke.csv" if a.limit else "gen.csv")
    done = set(pd.read_csv(f).event_id) if f.exists() and f.stat().st_size > 50 else set(); print(f"{a.model}: {len(d)} events, {len(done)} done", flush=True)
    import torch
    if a.model == "omni":
        from omni_core import Omni
        om = Omni(fps=a.fps, max_pixels=a.max_pixels)
        def gen(r): return om.generate([om.video(r.clip)], r.prompt, use_audio=False, max_new_tokens=a.max_new)
    elif a.model == "nemo":   # NVIDIA Nemotron 3.5 Super VL (120B total / 12B active, NVFP4 weights) behind a LOCAL vLLM server on the same node; nothing leaves the machine
        import base64
        from openai import OpenAI
        cli = OpenAI(base_url=f"http://127.0.0.1:{a.port}/v1", api_key="local", timeout=600)
        def gen(r):   # the clip is sampled by the server (2 frames per second, video pruning 0.5: the settings of the model card); greedy; no reasoning unless --think
            url = "data:video/mp4;base64," + base64.b64encode(Path(r.clip).read_bytes()).decode()
            o = cli.chat.completions.create(model="nemotron-3.5-super-vl", temperature=0.0, max_tokens=a.max_new if not a.think else a.max_new + 2000, extra_body={"chat_template_kwargs": {"enable_thinking": bool(a.think)}},
                                            messages=[{"role": "user", "content": [{"type": "video_url", "video_url": {"url": url}}, {"type": "text", "text": r.prompt}]}])
            return (o.choices[0].message.content or "").strip()
    elif a.model == "gemma":   # Google Gemma 4 31B (Apache 2.0), plain transformers; video = frames at 2 per second (at most 60), in the model's video mode (70 tokens per frame)
        import av
        from transformers import AutoProcessor, AutoModelForMultimodalLM
        from transformers.video_utils import VideoMetadata
        name = "google/gemma-4-31B-it"; proc = AutoProcessor.from_pretrained(name); model = AutoModelForMultimodalLM.from_pretrained(name, dtype=torch.bfloat16).to("cuda").eval()
        def frames(clip):
            with av.open(str(clip)) as cn:
                st = cn.streams.video[0]; src = float(st.average_rate); step = max(1, int(round(src / a.fps))); return [f.to_image() for i, f in enumerate(cn.decode(st)) if i % step == 0][:60], src / step
        @torch.inference_mode()
        def gen(r):
            fr, fps_eff = frames(r.clip); md = VideoMetadata(total_num_frames=len(fr), fps=fps_eff, duration=len(fr) / fps_eff, frames_indices=list(range(len(fr))))   # the real frame rate, so that the time stamps in the prompt agree with the interval named in the instruction (without it the processor assumes 24 fps; smoke 8838239)
            msg = [{"role": "user", "content": [{"type": "video", "video": fr}, {"type": "text", "text": str(r.prompt)}]}]
            inp = proc.apply_chat_template(msg, tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=True, enable_thinking=False, processor_kwargs={"do_sample_frames": False, "video_metadata": md}).to("cuda")
            for k, v in inp.items():
                if torch.is_tensor(v) and v.is_floating_point(): inp[k] = v.to(model.dtype)
            o = model.generate(**inp, max_new_tokens=a.max_new, do_sample=False)
            return proc.decode(o[0, inp["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
    elif a.model in ("vl", "vl32"):
        from qwen_omni_utils import process_mm_info
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        name = "Qwen/Qwen2.5-VL-32B-Instruct" if a.model == "vl32" else "Qwen/Qwen2.5-VL-7B-Instruct"; proc = AutoProcessor.from_pretrained(name); model = Qwen2_5_VLForConditionalGeneration.from_pretrained(name, dtype=torch.bfloat16).to("cuda").eval()
        @torch.inference_mode()
        def gen(r):
            conv = [{"role": "user", "content": [{"type": "video", "video": r.clip, "fps": a.fps, "max_pixels": a.max_pixels}, {"type": "text", "text": r.prompt}]}]
            text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False); _, images, videos = process_mm_info(conv, use_audio_in_video=False)
            kw = dict(text=[text], images=images, videos=videos, return_tensors="pt", padding=True)
            try: inp = proc(**kw, fps=a.fps)
            except TypeError: inp = proc(**kw)
            inp = inp.to("cuda")
            for k, v in inp.items():
                if torch.is_tensor(v) and v.is_floating_point(): inp[k] = v.to(model.dtype)
            o = model.generate(**inp, max_new_tokens=a.max_new, do_sample=False)
            return proc.tokenizer.decode(o[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    elif a.model == "vl3":   # VideoLLaMA3-7B, usage as on its model card (remote code, system message of the card), greedy
        from transformers import AutoModelForCausalLM, AutoProcessor
        name = "DAMO-NLP-SG/VideoLLaMA3-7B"; proc = AutoProcessor.from_pretrained(name, trust_remote_code=True)
        try: model = AutoModelForCausalLM.from_pretrained(name, trust_remote_code=True, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2").to("cuda").eval()
        except Exception as e:  # noqa: BLE001
            print("flash attention not usable, default attention instead:", str(e)[:120], flush=True)
            model = AutoModelForCausalLM.from_pretrained(name, trust_remote_code=True, torch_dtype=torch.bfloat16).to("cuda").eval()
        @torch.inference_mode()
        def gen(r):
            conv = [{"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": [{"type": "video", "video": {"video_path": r.clip, "fps": a.fps, "max_frames": 128}}, {"type": "text", "text": r.prompt}]}]
            inp = proc(conversation=conv, return_tensors="pt"); inp = {k: v.cuda() if torch.is_tensor(v) else v for k, v in inp.items()}
            if "pixel_values" in inp: inp["pixel_values"] = inp["pixel_values"].to(torch.bfloat16)
            o = model.generate(**inp, max_new_tokens=a.max_new, do_sample=False)
            return proc.batch_decode(o, skip_special_tokens=True)[0].strip()
    else:
        snap = str(R / "models/ming_lite_omni"); sys.path.insert(0, snap); os.chdir(snap)   # as in run_ming.py
        from transformers import AutoProcessor, GenerationConfig
        from modeling_bailingmm import BailingMMNativeForConditionalGeneration
        BailingMMNativeForConditionalGeneration.load_image_gen_modules = lambda self, path: None
        model = BailingMMNativeForConditionalGeneration.from_pretrained(snap, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda").eval()
        proc = AutoProcessor.from_pretrained(snap, trust_remote_code=True); tok = proc.tokenizer; cfg = GenerationConfig.from_dict({"do_sample": False, "return_dict_in_generate": True})
        @torch.inference_mode()
        def gen(r):
            n = int(round(a.fps * max(r.dur, 1.0))); n = max(2, min(60, n)); n -= n % 2
            media = [{"type": "video", "video": r.clip, "max_frames": n, "sample": "uniform", "max_pixels": a.max_pixels}]
            messages = [{"role": "HUMAN", "content": media + [{"type": "text", "text": r.prompt}]}]; text = proc.apply_chat_template(messages, add_generation_prompt=True)
            im, vi, au = proc.process_vision_info(messages); inputs = proc(text=[text], images=im, videos=vi, audios=au, return_tensors="pt").to("cuda")
            for k in inputs.keys():
                if k in ("pixel_values", "pixel_values_videos", "audio_feats"): inputs[k] = inputs[k].to(dtype=torch.bfloat16)
            o = model.generate(**inputs, max_new_tokens=a.max_new, use_cache=True, eos_token_id=proc.gen_terminator, generation_config=cfg)
            seq = o.sequences[0] if hasattr(o, "sequences") else o[0]; n_in = int(inputs["input_ids"].shape[1])
            if seq.shape[0] > n_in and torch.equal(seq[:n_in].cpu(), inputs["input_ids"][0].cpu()): seq = seq[n_in:]
            return tok.decode(seq, skip_special_tokens=True).strip()
    h = f.open("a", newline=""); w = csv.writer(h); t0 = time.time(); n = 0
    if not done: w.writerow(["event_id", "text", "behaviour", "state", "seconds"])
    for r in d.itertuples():
        if r.event_id in done: continue
        try:
            ts = time.time(); txt = " ".join(gen(r).split()); beh, _, st = txt.partition("State:"); w.writerow([r.event_id, txt, beh.replace("Behaviour:", "").strip(), st.strip(), round(time.time() - ts, 2)]); n += 1
        except Exception as e:  # noqa: BLE001
            print(f"  skip {r.event_id}: {type(e).__name__}: {str(e)[:200]}", flush=True); torch.cuda.empty_cache()
        h.flush()
        if n and n % 50 == 0: print(f"  {n} events {time.time() - t0:.0f}s", flush=True)
    h.close(); g = pd.read_csv(f); print(f"DONE {n} events in {time.time() - t0:.0f}s; two-part form kept {((g.behaviour.fillna('') != '') & (g.state.fillna('') != '')).mean():.3f}")
    for t in g.text.head(3): print("   GEN:", str(t)[:260])
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
