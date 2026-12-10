#!/usr/bin/env python3
"""tables/fd_contrasts.tex: the paired differences that Sect. 6 states in words and that no other table shows, each with the two values
it compares and its 95% interval. Every cell is read from tex/numbers.tex or tex/numbers_extra.tex (nothing is typed); a missing key stops the script.
   python3 scripts/make_contrast_table.py"""
import re
from pathlib import Path
T = Path(__file__).resolve().parent.parent / "tex"
N = {}
for f in ("numbers.tex", "numbers_extra.tex", "numbers_ginterv.tex", "numbers_review2.tex", "numbers_seeds.tex"): N.update(dict(re.findall(r"\\@namedef\{num@([^}]+)\}\{([^}]*)\}", (T / f).read_text())))
c, l, t, k = "cue_F1_llm", "letter", "tem", "lik"
S = [("What tuning learns without the frames (Sect.~\\ref{sec:exp-results})", [
        ("Constant note $-$ blank-frame control, cue F1", f"fd.bconst.{c}", f"fd.blank.{c}", f"fd.bconst-blank.{c}"),
        ("Constant note $-$ blank-frame control, TEM", f"fd.bconst.{t}", f"fd.blank.{t}", f"fd.bconst-blank.{t}"),
        ("Blank frames: tuned $-$ not tuned, letter", f"fd.blank.{l}", f"fd.r0blank.{l}", f"fd.blank-r0blank.{l}")]),
     ("What the frames add (Sect.~\\ref{sec:res-frames})", [
        ("Not tuned: body $-$ blank frames, letter", f"fd.r0.{l}", f"fd.r0blank.{l}", "rv.int.letter.untuned"),
        ("Tuned, first seed: body $-$ blank frames, letter", f"fd.r1.{l}", f"fd.blank.{l}", "rv.int.letter.tuned"),
        ("\\quad difference of these two steps", None, None, "rv.int.letter.interaction"),
        ("Generated-state match with the entailment model, body $-$ blank\\textsuperscript{m}", None, None, "rv.smn.seed.body-blank"),
        ("Letter, moments that the text reader misses: body $-$ blank", "x.r1.letter.ti", "x.blank.letter.ti", "x.r1-blank.letter.ti"),
        ("Letter, the other moments: body $-$ blank", "x.r1.letter.ts", "x.blank.letter.ts", "x.r1-blank.letter.ts"),
        ("Likelihood: without the behaviour line $-$ with it", f"fd.r1lnone.{k}", f"fd.r1.{k}", f"fd.r1lnone-r1.{k}"),
        ("Likelihood: line of another moment $-$ own line", f"fd.r1lswap.{k}", f"fd.r1.{k}", f"fd.r1lswap-r1.{k}"),
        ("Text reader: generated line with transcript $-$ transcript", "fd.reader.r1.gent", "fd.reader.ref.transcript", "fd.reader.r1.gain"),
        ("Text reader: observer's note with transcript $-$ transcript", "fd.reader.ref.both", "fd.reader.ref.transcript", "fd.reader.ref.gain")]),
     ("What in the frames the model uses (Sect.~\\ref{sec:res-interv})", [
        ("Blank frames $-$ own frames, cue F1", f"fd.r1bblank.{c}", f"fd.r1.{c}", f"fd.r1bblank-r1.{c}"),
        ("Blank frames $-$ own frames, letter", f"fd.r1bblank.{l}", f"fd.r1.{l}", f"fd.r1bblank-r1.{l}"),
        ("Blank frames $-$ blank-frame control, letter", f"fd.r1bblank.{l}", f"fd.blank.{l}", f"fd.r1bblank-blank.{l}"),
        ("Another person $-$ own frames, cue F1", f"fd.r1bswap.{c}", f"fd.r1.{c}", f"fd.r1bswap-r1.{c}"),
        ("Another person $-$ own frames, letter", f"fd.r1bswap.{l}", f"fd.r1.{l}", f"fd.r1bswap-r1.{l}"),
        ("Same person, another moment $-$ own frames, cue F1", f"fd.r1bperson.{c}", f"fd.r1.{c}", f"fd.r1bperson-r1.{c}"),
        ("Same person, another moment $-$ own frames, letter", f"fd.r1bperson.{l}", f"fd.r1.{l}", f"fd.r1bperson-r1.{l}"),
        ("Same person, another moment $-$ blank-frame control, cue F1", f"fd.r1bperson.{c}", f"fd.blank.{c}", f"fd.r1bperson-blank.{c}"),
        ("Same person, another moment $-$ blank-frame control, letter", f"fd.r1bperson.{l}", f"fd.blank.{l}", f"fd.r1bperson-blank.{l}"),
        ("One repeated frame $-$ own frames, F1 of hand cues", "cr.r1bstatic.hands.F1", "cr.r1.hands.F1", "cr.r1bstatic-r1.hands"),
        ("One repeated frame $-$ own frames, F1 of face cues", "cr.r1bstatic.face.F1", "cr.r1.face.F1", "cr.r1bstatic-r1.face"),
        ("Random order $-$ own frames, F1 of hand cues", "cr.r1bshuffle.hands.F1", "cr.r1.hands.F1", "cr.r1bshuffle-r1.hands"),
        ("Random order $-$ own frames, F1 of face cues", "cr.r1bshuffle.face.F1", "cr.r1.face.F1", "cr.r1bshuffle-r1.face"),
        ("VideoLLaMA2, frames of the donor moment $-$ own frames: cue F1 against the note of the original moment", "rv2.vl2.so", "rv2.vl2.oo", "rv2.vl2.dorig"),
        ("VideoLLaMA2, frames of the donor moment $-$ own frames: cue F1 against the note of the donor moment", "rv2.vl2.sd", "rv2.vl2.od", "rv2.vl2.ddonor"),
        ("Gemma, frames of the donor moment $-$ own frames: cue F1 against the note of the original moment", "rv2.gemma.so", "rv2.gemma.oo", "rv2.gemma.dorig"),
        ("Gemma, frames of the donor moment $-$ own frames: cue F1 against the note of the donor moment", "rv2.gemma.sd", "rv2.gemma.od", "rv2.gemma.ddonor"),
        ("Two streams: blank face frames $-$ own, F1 of face cues", "cr.r3fblank.face.F1", "cr.r3.face.F1", "cr.r3fblank-r3.face"),
        ("Two streams: blank body frames $-$ own, F1 of hand cues", "cr.r3bblank.hands.F1", "cr.r3.hands.F1", "cr.r3bblank-r3.hands"),
        ("Two streams: blank face frames $-$ own, letter", f"fd.r3fblank.{l}", f"fd.r3.{l}", f"fd.r3fblank-r3.{l}"),
        ("Two streams: blank body frames $-$ own, letter", f"fd.r3bblank.{l}", f"fd.r3.{l}", f"fd.r3bblank-r3.{l}")]),
     ("Giving the model a view of the face (Sect.~\\ref{sec:res-face})", [
        ("Token-matched control $-$ body frames, TEM", f"fd.r5.{t}", f"fd.r1.{t}", f"fd.r5-r1.{t}"),
        ("Token-matched control $-$ body frames, F1 of face cues", "cr.r5.face.F1", "cr.r1.face.F1", "cr.r5-r1.face"),
        ("Tracked stream $-$ token-matched control, F1 of face cues", "cr.r3.face.F1", "cr.r5.face.F1", "cr.r3-r5.face"),
        ("Tracked stream $-$ token-matched control, F1 of hand cues", None, None, "cr.r3-r5.hands"),
        ("Tracked stream $-$ token-matched control, letter", f"fd.r3.{l}", f"fd.r5.{l}", f"fd.r3-r5.{l}"),
        ("Tracked stream $-$ token-matched control, TEM", f"fd.r3.{t}", f"fd.r5.{t}", f"fd.r3-r5.{t}"),
        ("One repeated face frame $-$ tracked stream, F1 of face cues", "cr.r3fstatic.face.F1", "cr.r3.face.F1", "cr.r3fstatic-r3.face"),
        ("One repeated face frame $-$ tracked stream, letter", f"fd.r3fstatic.{l}", f"fd.r3.{l}", f"fd.r3fstatic-r3.{l}"),
        ("FaceXFormer tokens $-$ body frames, cue F1", f"fd.r4.{c}", f"fd.r1.{c}", f"fd.r4-r1.{c}"),
        ("FaceXFormer tokens $-$ body frames, TEM", f"fd.r4.{t}", f"fd.r1.{t}", f"fd.r4-r1.{t}"),
        ("FaceXFormer tokens $-$ body frames, letter", f"fd.r4.{l}", f"fd.r1.{l}", f"fd.r4-r1.{l}"),
        ("OmniHead tokens $-$ body frames, cue F1", f"fd.r6.{c}", f"fd.r1.{c}", f"fd.r6-r1.{c}"),
        ("OmniHead tokens $-$ body frames, TEM", f"fd.r6.{t}", f"fd.r1.{t}", f"fd.r6-r1.{t}"),
        ("OmniHead tokens $-$ body frames, letter", f"fd.r6.{l}", f"fd.r1.{l}", f"fd.r6-r1.{l}"),
        ("OmniHead labels as text $-$ body frames, cue F1", f"fd.r1oh.{c}", f"fd.r1.{c}", f"fd.r1oh-r1.{c}"),
        ("OmniHead labels as text $-$ body frames, F1 of head cues", "cr.r1oh.head.F1", "cr.r1.head.F1", "cr.r1oh-r1.head"),
        ("OmniHead labels as text $-$ body frames, F1 of face cues", "cr.r1oh.face.F1", "cr.r1.face.F1", "cr.r1oh-r1.face"),
        ("OmniHead labels as text $-$ body frames, letter", f"fd.r1oh.{l}", f"fd.r1.{l}", f"fd.r1oh-r1.{l}"),
        ("Label line of another person $-$ own label line, TEM", f"fd.r1ohswap.{t}", f"fd.r1oh.{t}", f"fd.r1ohswap-r1oh.{t}"),
        ("OmniHead tokens at the second epoch $-$ body frames, cue F1", None, f"fd.r1.{c}", f"fd.r6e2-r1.{c}"),
        ("OmniHead tokens at the second epoch $-$ body frames, TEM", None, f"fd.r1.{t}", f"fd.r6e2-r1.{t}"),
        ("OmniHead tokens at the second epoch $-$ body frames, letter", None, f"fd.r1.{l}", f"fd.r6e2-r1.{l}")]),
     ("Robustness (Sect.~\\ref{sec:res-robust-fd})", [
        ("Second judge: body $-$ blank frames, TEM", "jc.r1.second.tem", "jc.blank.second.tem", "jc.r1-blank.second.tem"),
        ("Main judge: body $-$ blank frames, TEM", "jc.r1.main.tem", "jc.blank.main.tem", "jc.r1-blank.main.tem"),
        ("Second parser: body $-$ blank frames, cue F1", "cp.r1.all.F1", "cp.blank.all.F1", "cp.r1-blank.all"),
        ("State notes not in training: body $-$ blank, letter\\textsuperscript{m}", "sx.novel.body.letter", "sx.novel.blank.letter", "sx.novel.body-blank.letter"),
        ("State notes not in training: body $-$ blank, likelihood\\textsuperscript{m}", "sx.novel.body.lik", "sx.novel.blank.lik", "sx.novel.body-blank.lik"),
        ("State notes in training: body $-$ blank, letter\\textsuperscript{m}", None, None, "sx.verb.body-blank.letter"),
        ("State notes in training: body $-$ blank, likelihood\\textsuperscript{m}", None, None, "sx.verb.body-blank.lik"),
        ("Improvised recordings: body $-$ blank frames, cue F1\\textsuperscript{m}", None, None, f"xs.body-blank.{c}.imp"),
        ("Naturalistic recordings: body $-$ blank frames, cue F1\\textsuperscript{m}", None, None, f"xs.body-blank.{c}.nat"),
        ("Improvised recordings: tracked stream $-$ body frames, TEM\\textsuperscript{m}", None, None, f"xs.face-body.{t}.imp"),
        ("Naturalistic recordings: tracked stream $-$ body frames, TEM\\textsuperscript{m}", None, None, f"xs.face-body.{t}.nat"),
        ("A quarter of the training moments: body $-$ blank frames, cue F1", None, None, f"fd.r1f25-blankf25.{c}"),
        ("Half of the training moments: body $-$ blank frames, cue F1", None, None, f"fd.r1f50-blankf50.{c}")]),
     ("Open models without tuning (Sect.~\\ref{sec:res-bench})", [
        ("Nemotron~3.5 $-$ blank-frame control, cue F1", f"fd.bnemo.{c}", f"fd.blank.{c}", f"fd.bnemo-blank.{c}"),
        ("Nemotron~3.5 $-$ tuned body-frame model, cue F1", f"fd.bnemo.{c}", f"fd.r1.{c}", f"fd.bnemo-r1.{c}"),
        ("Gemma~4 31B $-$ blank-frame control, cue F1", f"fd.bgemma.{c}", f"fd.blank.{c}", f"fd.bgemma-blank.{c}"),
        ("Gemma~4 31B $-$ tuned body-frame model, cue F1", f"fd.bgemma.{c}", f"fd.r1.{c}", f"fd.bgemma-r1.{c}"),
        ("Gemma~4 31B $-$ tuned body-frame model, TEM", f"fd.bgemma.{t}", f"fd.r1.{t}", f"fd.bgemma-r1.{t}"),
        ("Gemma~4 31B $-$ tuned body-frame model, event F", "fd.bgemma.autodq_F", "fd.r1.autodq_F", "fd.bgemma-r1.autodq_F")]),
     ("A stronger base model (Sect.~\\ref{sec:res-backbone})", [
        ("Blank-frame controls: Gemma $-$ VideoLLaMA2, cue F1\\textsuperscript{m}", f"sx.gblank-blank.{c}.a", f"sx.gblank-blank.{c}.b", f"sx.gblank-blank.{c}"),
        ("Blank-frame controls: Gemma $-$ VideoLLaMA2, likelihood\\textsuperscript{m}", "sx.gblank-blank.lik.a", "sx.gblank-blank.lik.b", "sx.gblank-blank.lik"),
        ("Body-frame models: Gemma $-$ VideoLLaMA2, cue F1\\textsuperscript{m}", f"sx.gbody-body.{c}.a", f"sx.gbody-body.{c}.b", f"sx.gbody-body.{c}"),
        ("Gemma not tuned $-$ VideoLLaMA2 tuned, letter", f"fd.gbase.{l}", f"fd.r1.{l}", f"fd.gbase-r1.{l}"),
        ("Gemma not tuned $-$ VideoLLaMA2 tuned, cue F1", f"fd.gbase.{c}", f"fd.r1.{c}", f"fd.gbase-r1.{c}"),
        ("Gemma not tuned $-$ VideoLLaMA2 tuned, likelihood", f"fd.gbase.{k}", f"fd.r1.{k}", f"fd.gbase-r1.{k}"),
        ("Gemma, body frames: tuned $-$ not tuned, F1 of face cues", "cr.gbody.face.F1", "cr.gbase.face.F1", "cr.gbody-gbase.face"),
        ("Gemma, body frames: tuned $-$ not tuned, F1 of hand cues", "cr.gbody.hands.F1", "cr.gbase.hands.F1", "cr.gbody-gbase.hands"),
        ("Gemma, blank frames: tuned $-$ not tuned, likelihood", f"fd.gblank.{k}", f"fd.gbaseblank.{k}", f"fd.gblank-gbaseblank.{k}"),
        ("VideoLLaMA2, blank frames: tuned $-$ not tuned, likelihood", f"fd.blank.{k}", f"fd.r0blank.{k}", f"fd.blank-r0blank.{k}"),
        ("Gemma not tuned: body $-$ blank frames, letter", f"fd.gbase.{l}", f"fd.gbaseblank.{l}", "rv.int.gletter.untuned"),
        ("Gemma not tuned: body $-$ blank frames, likelihood", f"fd.gbase.{k}", f"fd.gbaseblank.{k}", "rv.int.glik.untuned"),
        ("VideoLLaMA2, cue F1: (tuned body $-$ blank) $-$ (not tuned body $-$ blank)", None, None, "rv2.vl2.gain_diff"),
        ("Gemma, cue F1: (tuned body $-$ blank) $-$ (not tuned body $-$ blank)", None, None, "rv2.gemma.gain_diff"),
        ("Gemma not tuned: describer's inputs $-$ inputs of the open-model benchmark, cue F1", f"fd.gbase.{c}", f"fd.bgemma.{c}", f"fd.gbase-bgemma.{c}"),
        ("Gemma tuned: body $-$ blank frames, generated-state match\\textsuperscript{m}", "rv.sm.seed.gbody.mean", "rv.sm.seed.gblank.mean", "rv.sm.seed.gbody-gblank")]),
     ("Diagnostic study of a frozen model (Sect.~\\ref{sec:diag})", [
        ("Panel of 500 moments: with video $-$ audio and transcript only", "m1.panel500.C3.acc", "m1.panel500.C2.acc", "m1.panel500.fam.C3-C2"),
        ("All moments of that study: with video $-$ audio and transcript only", "m1.test.C3.acc", "m1.test.C2.acc", "m1.test.fam.C3-C2"),
        ("Panel of 500 moments: observer's behaviour note $-$ video", "m1.panel500.ORACLE.acc", "m1.panel500.C3.acc", "m1.panel500.fam.ORACLE-C3")])]
# Order of Sect. 6 since version 3.6: the diagnostic study comes first, the open models before the stronger base model, and the two parts of the
# answer have a section of their own. The rows are regrouped here by name; no key changes.
def _grp(start): return next(g for g in S if g[0].startswith(start))
_fr, _bb = _grp("What the frames add"), _grp("A stronger base model")
_two = [r for r in _fr[1] if r[0].startswith(("Likelihood:", "Text reader:"))]; _steps = [r for r in _fr[1] if r[3].startswith("rv.int.letter.")]
assert len(_two) == 4 and len(_steps) == 3
_fr[1][:] = [r for r in _fr[1] if r not in _two and r not in _steps]
_ren = {"Not tuned: body $-$ blank frames, letter": "VideoLLaMA2 not tuned: body $-$ blank frames, letter", "Tuned, first seed: body $-$ blank frames, letter": "VideoLLaMA2 tuned: body $-$ blank frames, letter", "\\quad difference of these two steps": "\\quad difference of these two steps"}
_bb[1].extend([(_ren[r[0]],) + r[1:] for r in _steps])
_iv = _grp("What in the frames")          # the replacements on VideoLLaMA2 are reported over three seeds in tables/fd_interv_seeds.tex; the first-seed rows are dropped here
_iv[1][:] = [r for r in _iv[1] if not (r[3].startswith(("fd.r1b", "cr.r1b")))]
_bb[1].extend([("Gemma, option choice with the answer prefix, tuned: body $-$ blank frames\\textsuperscript{m}", "la.gbody-gblank.a", "la.gbody-gblank.b", "la.gbody-gblank"),
               ("Gemma, option choice with the answer prefix, not tuned: body $-$ blank frames", "la.gbase-gbaseblank.a", "la.gbase-gbaseblank.b", "la.gbase-gbaseblank"),
               ("Gemma, option choice with the answer prefix, body frames: tuned $-$ not tuned\\textsuperscript{m}", "la.gbody-gbase.a", "la.gbody-gbase.b", "la.gbody-gbase"),
               ("Gemma, option choice with the answer prefix, blank frames: tuned $-$ not tuned\\textsuperscript{m}", "la.gblank-gbaseblank.a", "la.gblank-gbaseblank.b", "la.gblank-gbaseblank")])
_fc = _grp("Giving the model a view of the face"); _ts = [r for r in _iv[1] if r[0].startswith("Two streams:")]; assert len(_ts) == 4      # the two-stream finding stands in Experiment 4
_iv[1][:] = [r for r in _iv[1] if r not in _ts]; _fc[1][:] = _ts + _fc[1]
_twog = ("The two parts of the answer (Sect.~\\ref{sec:res-twoparts})", _two)
S = [_grp("Diagnostic study"), _grp("What tuning learns"), _fr, _grp("What in the frames"), _grp("Giving the model a view of the face"), _grp("Open models"), _bb, _grp("Robustness"), _twog]
HEAD = ["% GENERATED by scripts/make_contrast_table.py from numbers.tex and numbers_extra.tex -- do not edit", "\\begin{tabular}{lrrl}", "\\toprule", "Comparison ($A - B$) & $A$ & $B$ & $A - B$ \\\\"]
def _measure(lab):      # names of the state measures as the paper uses them (option choice, likelihood choice)
    lab = re.sub(r", letter(?=\\textsuperscript|$| with| \()", ", option choice", lab); lab = re.sub(r"^Letter, ", "Option choice, ", lab)
    return re.sub(r", likelihood(?=\\textsuperscript|$| \()", ", likelihood choice", lab)
n = 0
for name, groups in (("fd_contrasts", S[:4]), ("fd_contrasts_face", S[4:5]), ("fd_contrasts_b", S[5:])):      # three tables of about thirty rows, each near its sections
    out = list(HEAD)
    for head, rows in groups:
        out += ["\\midrule", "\\multicolumn{4}{l}{\\textit{" + head + "}} \\\\"]
        for lab, a, b, d in rows:
            lab = _measure(lab)
            for key in [x for x in (a, b) if x] + [d + s for s in (".d", ".lo", ".hi")]: assert key in N, ("missing key", key, lab)
            out.append(f"{lab} & {N[a] if a else '--'} & {N[b] if b else '--'} & ${N[d + '.d']}$ \\tci{{[${N[d + '.lo']}$, ${N[d + '.hi']}$]}} \\\\"); n += 1
    (T / f"tables/{name}.tex").write_text("\n".join(out + ["\\botrule", "\\end{tabular}"]) + "\n")
print("fd_contrasts.tex, fd_contrasts_face.tex and fd_contrasts_b.tex:", n, "rows")
