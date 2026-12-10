"""Closed cue ontology for the 3P-V visible-behaviour layer (region -> actions), shared by the
LLM parser (parse_cues.py), the keyword robustness parser, and the keypoint signals (cue_signals.py)."""
from __future__ import annotations
import re

ONTOLOGY: dict[str, list[str]] = {
    "head":    ["nod", "shake", "tilt", "turn_away", "lower", "jerk_back"],
    "brows":   ["raise", "frown"],
    "eyes":    ["look_at_partner", "look_away", "look_up", "eye_roll", "close_or_blink", "widen", "squint"],
    "mouth":   ["smile", "laugh", "lip_press", "lip_bite", "mouth_open", "grimace", "lick_lips"],
    "hands":   ["gesture", "clasp", "self_touch", "cross_arms", "point", "open_palms", "fidget", "hands_still"],
    "posture": ["lean_forward", "lean_back", "shrug", "shift", "sigh_breathe", "still"],
}
CUE_KEYS = [f"{r}_{a}" for r, acts in ONTOLOGY.items() for a in acts]

# keyword parser: cue_key -> regex on the lower-cased text (pilot_formats.py list, mapped onto the ontology)
KEYWORDS: dict[str, str] = {
    "head_nod": r"\bnod",
    "head_shake": r"sh(oo|a)k\w* (the |their |his |her )?head|head ?shake",
    "head_tilt": r"tilt",
    "brows_raise": r"rais\w* (the |their |his |her |both )?(eye)?brows?|brows? (were |was )?rais",
    "brows_frown": r"frown|furrow",
    "mouth_smile": r"smil|grin",
    "mouth_laugh": r"laugh|chuckl|giggl",
    "mouth_lip_press": r"purs|press\w* (the |their |his |her )?lips|lips? (pressed|tight)|bit\w* (the |their |his |her )?lip",
    "eyes_look_at_partner": r"(look|star|gaz|glanc)\w* (directly |straight |intently |tentatively |attentively )?(at|to|toward|towards) (the |their |his |her )?(partner|other|interlocutor|speaker)|eye contact",
    "eyes_look_away": r"(look|gaz|glanc)\w* (away|down|up|upward|upwards|downward|downwards|aside|sideways|to the (side|left|right))|avert",
    "hands_gesture": r"gestur|mov\w* (the |their |his |her |both )?(hand|arm)s?|(hand|arm)s? (mov|wav)|\bwav|point",
    "hands_clasp": r"clasp|interlock|fold\w* (the |their |his |her )?hands|hands? (together|folded)",
    "hands_self_touch": r"touch\w* (the |their |his |her |own )?(face|chin|cheek|head|hair|neck|nose|mouth|forehead|ear)|scratch|\brub|hand (on|to|over) (the |their |his |her )?(face|chin|cheek|head|hair|neck|nose|mouth|forehead)",
    "hands_cross_arms": r"cross\w* (the |their |his |her )?arms|arms? (crossed|folded)|fold\w* (the |their |his |her )?arms",
    "posture_lean_forward": r"lean\w* (forward|in\b|toward|towards|closer)",
    "posture_lean_back": r"lean\w* (back|backward|backwards|away)",
    "posture_shrug": r"shrug",
}
_KW = {k: re.compile(v) for k, v in KEYWORDS.items()}

# normalisation of parser output that strays from the ontology: (region, action) -> cue key or None
REGION_ALIAS = {"shoulders": "posture", "shoulder": "posture", "torso": "posture", "body": "posture", "arms": "hands",
                "arm": "hands", "hand": "hands", "face": "head", "eyebrows": "brows", "eyebrow": "brows", "brow": "brows",
                "eye": "eyes", "gaze": "eyes", "lips": "mouth", "lip": "mouth", "chin": "head", "neck": "head"}
ACTION_ALIAS = {"head_lean_forward": "posture_lean_forward", "head_lean_back": "posture_lean_back",
                "head_lower": "head_lower", "head_bow": "head_lower", "head_down": "head_lower",
                "hands_touch": "hands_self_touch", "hands_near": "hands_self_touch", "hands_on_body": "hands_self_touch",
                "hands_rest": "hands_hands_still", "hands_clench": "hands_clasp", "hands_fold": "hands_clasp",
                "hands_move": "hands_gesture", "hands_wave": "hands_gesture", "hands_raise": "hands_gesture",
                "mouth_stretch": "mouth_grimace", "mouth_pout": "mouth_lip_press", "mouth_purse": "mouth_lip_press",
                "mouth_frown": "mouth_grimace", "mouth_exhale": "posture_sigh_breathe", "mouth_sigh": "posture_sigh_breathe",
                "eyes_narrow": "eyes_squint", "eyes_stare": "eyes_look_at_partner", "eyes_glance_away": "eyes_look_away",
                "eyes_look_down": "eyes_look_away", "eyes_look_aside": "eyes_look_away", "eyes_blink": "eyes_close_or_blink",
                "eyes_close": "eyes_close_or_blink", "posture_tense": "posture_shift", "posture_lower": "posture_shift",
                "posture_sit_still": "posture_still", "posture_sigh": "posture_sigh_breathe", "posture_breathe": "posture_sigh_breathe",
                "head_turn": "head_turn_away", "posture_cross_arms": "hands_cross_arms", "eyes_look_forward": "eyes_look_at_partner", "eyes_look_ahead": "eyes_look_at_partner", "posture_tensed": "posture_shift", "posture_slump": "posture_shift", "mouth_pout": "mouth_lip_press", "head_jerk": "head_jerk_back", "brows_furrow": "brows_frown"}

def normalise(region: str, action: str) -> str | None:
    r = REGION_ALIAS.get(str(region).lower().strip(), str(region).lower().strip())
    a = str(action).lower().strip().replace(" ", "_").replace("-", "_")
    key = f"{r}_{a}"
    key = ACTION_ALIAS.get(key, key)
    if key in CUE_KEYS:
        return key
    for k in CUE_KEYS:  # prefix match, e.g. mouth_smile_slightly -> mouth_smile
        if key.startswith(k):
            return k
    return None

def clean(t) -> str:
    return " ".join(str(t or "").replace(" ||| ", "; ").split())

def keyword_parse(text: str) -> set[str]:
    t = clean(text).lower()
    return {k for k, rx in _KW.items() if rx.search(t)}
