"""
Avito Dialogue Buyer-Price Extraction — Self-Contained Offline Solution
======================================================================
Runs 100% offline in PyCharm with zero model downloads (uses only numpy, scipy, scikit-learn).
Outputs `answer.csv` in the project directory, validated against Stepik submission rules.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import numpy as np
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

# ---------------------------------------------------------------------------
# Paths (works both from project root and when data/ is next to solution.py)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" if (BASE_DIR / "data" / "train.csv").exists() else BASE_DIR
OUTPUT_CSV = BASE_DIR / "answer.csv"

VERTICALS: Tuple[str, ...] = ("Goods", "Transport", "Realty", "Services")
VERTICAL_TO_ID: Dict[str, int] = {v: i for i, v in enumerate(VERTICALS)}

# Vertical sample weights reflecting equal 25% Macro-F1 weighting and rare positives in Services
TRAIN_VERTICAL_WEIGHTS: Dict[str, float] = {
    "Goods": 1.0,
    "Transport": 1.0,
    "Realty": 1.3,
    "Services": 1.8,
}


# ---------------------------------------------------------------------------
# Stepik Metric & Submission Verification
# ---------------------------------------------------------------------------
def compute_stepik_metrics(
    rows: Sequence[Mapping[str, str]],
    preds: Mapping[str, str],
) -> Dict[str, object]:
    """Exact Stepik Macro-F1 across the 4 verticals."""
    counts = {v: {"P": 0, "T": 0, "C": 0} for v in VERTICALS}
    for r in rows:
        cid = str(r["chat_id"])
        v = r["vertical"]
        gold = r["target"]
        pred = preds.get(cid, "NONE")
        if gold != "NONE":
            counts[v]["T"] += 1
        if pred != "NONE":
            counts[v]["P"] += 1
        if gold != "NONE" and pred == gold:
            counts[v]["C"] += 1

    per_vertical: Dict[str, Dict[str, float]] = {}
    f1_sum = 0.0
    for v in VERTICALS:
        p, t, c = counts[v]["P"], counts[v]["T"], counts[v]["C"]
        f1 = (2.0 * c / (p + t)) if (p + t) > 0 else 0.0
        prec = (c / p) if p > 0 else 0.0
        rec = (c / t) if t > 0 else 0.0
        per_vertical[v] = {"P": p, "T": t, "C": c, "precision": prec, "recall": rec, "f1": f1}
        f1_sum += f1
    return {"macro_f1": f1_sum / len(VERTICALS), "per_vertical": per_vertical}


def format_metrics_report(metrics: Dict[str, object], prefix: str = "") -> str:
    lines = [f"{prefix}Macro-F1: {metrics['macro_f1']:.5f}"]
    pv = metrics["per_vertical"]
    for v in VERTICALS:
        m = pv[v]
        lines.append(
            f"  {v:<10s} | F1={m['f1']:.5f} | P={m['P']:4d} T={m['T']:4d} C={m['C']:4d} "
            f"| Prec={m['precision']:.4f} Rec={m['recall']:.4f}"
        )
    return "\n".join(lines)


def load_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["chat_id"] = str(r["chat_id"])
    return rows


def write_submission(
    test_rows: Sequence[Mapping[str, str]],
    preds: Mapping[str, str],
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter=",", quotechar='"', quoting=csv.QUOTE_MINIMAL)
        writer.writerow(["chat_id", "target_price"])
        for r in test_rows:
            cid = str(r["chat_id"])
            val = preds.get(cid, "NONE")
            if not isinstance(val, str) or not val.strip():
                val = "NONE"
            writer.writerow([cid, val])
    return output_path


def verify_submission(test_csv_path: Path, answer_csv_path: Path) -> Dict[str, object]:
    if not answer_csv_path.exists():
        raise FileNotFoundError(f"Submission not found: {answer_csv_path}")
    test_rows = load_csv_rows(test_csv_path)
    test_by_id = {r["chat_id"]: r["vertical"] for r in test_rows}

    raw_bytes = answer_csv_path.read_bytes()
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        raise ValueError("answer.csv must not have UTF-8 BOM.")
    raw_lines = raw_bytes.decode("utf-8").splitlines()
    if not raw_lines or raw_lines[0] != "chat_id,target_price":
        raise ValueError(f"Invalid header: {raw_lines[0] if raw_lines else ''!r}")

    with answer_csv_path.open("r", encoding="utf-8", newline="") as f:
        ans_rows = list(csv.DictReader(f))

    if len(ans_rows) != len(test_rows):
        raise ValueError(f"Row count mismatch: {len(ans_rows)} vs {len(test_rows)}")

    seen = set()
    vert_total = {v: 0 for v in VERTICALS}
    vert_pos = {v: 0 for v in VERTICALS}
    comma_examples = []

    for i, r in enumerate(ans_rows):
        cid = str(r["chat_id"])
        val = r["target_price"]
        if cid in seen or cid not in test_by_id:
            raise ValueError(f"Invalid or duplicate chat_id at row {i}: {cid}")
        seen.add(cid)
        if not val or not val.strip() or val.lower() in {"nan", "null"} or (val.lower() == "none" and val != "NONE"):
            raise ValueError(f"Invalid target_price for {cid}: {val!r}")
        v = test_by_id[cid]
        vert_total[v] += 1
        if val != "NONE":
            vert_pos[v] += 1
            if "," in val and len(comma_examples) < 5:
                comma_examples.append((cid, val))

    if seen != set(test_by_id.keys()):
        raise ValueError("chat_id set mismatch with test.csv")

    rates = {v: vert_pos[v] / vert_total[v] for v in VERTICALS}
    return {
        "rows": len(ans_rows),
        "vert_total": vert_total,
        "vert_pos": vert_pos,
        "vert_pos_rate": rates,
        "comma_examples": comma_examples,
    }


# ---------------------------------------------------------------------------
# Candidate Span Generation & Feature Extraction
# ---------------------------------------------------------------------------
RE_MASK = re.compile(r"\\u[0-9a-fA-F]{4}|<[A-Z_]+(?:-#\d+)?>")

NUM_CORE = r"\d+(?:[.,’']\d{3})+(?:[.,]\d+)?|\d+(?:[ \u00a0]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?"
UNIT_TOKEN = (
    r"(?:"
    r"тыс(?:яч[аиу]?|ч|\.)?"
    r"|тыщ(?:и|а)?"
    r"|т\.?\s*р\.?"
    r"|т\.?\s*₽"
    r"|тр"
    r"|млн\.?"
    r"|мил(?:лион(?:а|ов)?|\.)?"
    r"|мл\.?"
    r"|мр\.?"
    r"|кк"
    r"|к(?![а-яёa-z0-9])"
    r"|руб(?:л(?:ей|я|ь)|\.)?"
    r"|рэ"
    r"|₽"
    r"|ляма?|лямов"
    r"|р\.?(?![а-яёa-z0-9])"
    r"|т\.?(?![а-яёa-z0-9])"
    r"|м(?![а-яёa-z0-9])"
    r"|максимум|край|штук|нал|дирхам"
    r")"
)
RE_NUM = re.compile(
    rf"(?<!\d)({NUM_CORE})(?:\s*[-–]\s*({NUM_CORE}))?(?:[.,:\s]*({UNIT_TOKEN})(?:[.,\s]*({UNIT_TOKEN}))?)?",
    re.IGNORECASE,
)

WORD_PART = (
    r"(?:пол\s*цены|полцены|сотку|сотни|сотню|сотен|лям[ао]?в?|мильон[ао]?в?|миллион(?:а|ов)?|мил|"
    r"тысяч[аиу]?|тыс\.?|тыщ|двестиписят|"
    r"один|одна|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|"
    r"одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|семнадцать|восемнадцать|девятнадцать|"
    r"двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|"
    r"сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|"
    r"руб(?:лей|ля|ль)?|р\.?|\d+)"
)
RE_WORD = re.compile(
    rf"(?<![а-яёa-z0-9])({WORD_PART}(?:\s+{WORD_PART}){{0,3}})(?![а-яёa-z0-9])",
    re.IGNORECASE,
)

RE_UNIT_RIGHT = re.compile(
    r"^\s*(?:тыс(?:яч[аиу]?|ч|\.)?|тыщ[иа]?|т\.?\s*р\.?|тр|млн\.?|мл\.?|кк|к\b|руб(?:лей|ля|ь|\.)?|р\.?\b|₽|лям)",
    re.IGNORECASE,
)

RE_LEFT_PRICE = re.compile(
    r"(?:\bза\b|\bдо\b|отдам|заберу|предлож|бюджет|максимум|край|готов|рассмотр|"
    r"отдадит|продадит|уступит|скинет|дам|куплю|возьму|цена|торг|налич|на руках|\bпо\b|\bв\b)\s*$",
    re.IGNORECASE,
)
RE_RIGHT_PRICE = re.compile(
    r"^\s*(?:заберу|отдадит|продадит|уступит|готов|край|максимум|договор|рассмотр|"
    r"устроит|норм|налич|сразу|приеду|возмож|реальн|макс|мин|не\s+больше|\?)",
    re.IGNORECASE,
)
RE_ANTI_RIGHT = re.compile(
    r"^\s*(?:%|проц|год|года|г\.?\b|лет|км|тыс\.?\s*км|пробег|л\.?\s*с|лс|гб|тб|мб|см|мм|м2|кв\.?\s*м|"
    r"этаж|комн|соток|сотки|час|мин|дн|мес|класс|шт\b|штук|кг|гр|литр|чел|мест|размер|сери|модел|[:/])",
    re.IGNORECASE,
)
RE_ANTI_LEFT = re.compile(
    r"(?:пробег|год|выпуск|модел|размер|возраст|класс|версия|iphone|айфон|айпад|серии|дома|кв|этаж|комн|с\s+\d+\s+до|тел|номер|:)\s*$",
    re.IGNORECASE,
)
RE_SELLER_NEG = re.compile(
    r"(?:торг|край|минимум|дорож|мало|нет|не\s+отдам|не\s+прода|без\s+торга|ок|хорошо|забирай|отдам|приезжай|договори)",
    re.IGNORECASE,
)

UNIT_GROUPS = (
    ("none", re.compile(r"^$")),
    ("rub_short", re.compile(r"^(?:₽|р\.?|рэ)$", re.I)),
    ("rub_word", re.compile(r"^руб", re.I)),
    ("k", re.compile(r"^к+$", re.I)),
    ("tys", re.compile(r"^(?:тыс|тыщ|т\.?$)", re.I)),
    ("tr", re.compile(r"^(?:т\.?\s*р\.?|тр|т\.?\s*₽)", re.I)),
    ("mln", re.compile(r"^(?:млн|мил|мл|лям|м$)", re.I)),
)


def _mask_noise(text: str) -> str:
    return RE_MASK.sub(lambda m: " " * len(m.group(0)), text)


def _classify_unit(unit_str: str) -> Tuple[int, float]:
    u = unit_str.strip().lower()
    if not u:
        return 0, 1.0
    if "млн" in u or "мил" in u or "лям" in u or u in ("мл", "мл.", "м"):
        return 6, 1_000_000.0
    if "тыс" in u or "тыщ" in u or "т.р" in u or "т р" in u or u in ("тр", "т", "т.", "к"):
        return 4, 1_000.0
    if "кк" in u:
        return 6, 1_000_000.0
    if "руб" in u or "₽" in u or u in ("р", "р.", "рэ"):
        return 1, 1.0
    return 2, 1.0


def _parse_numeric_value(core_str: str, mult: float) -> float:
    s = core_str.replace("\u00a0", " ").strip()
    if "-" in s or "–" in s:
        parts = re.split(r"[-–]", s)
        s = parts[-1].strip()
    # Remove space thousand separators
    s = re.sub(r"(?<=\d)\s+(?=\d{3}\b)", "", s).replace(" ", "")
    # If multiple dots or commas, remove all thousand separators
    if s.count(".") > 1 or (s.count(".") == 1 and len(s.split(".")[-1]) == 3 and mult == 1.0):
        s = s.replace(".", "")
    if s.count(",") > 1 or (s.count(",") == 1 and len(s.split(",")[-1]) == 3 and mult == 1.0):
        s = s.replace(",", "")
    s = s.replace(",", ".")
    try:
        return float(s) * mult
    except ValueError:
        return 0.0


def _clean_snippet(s: str) -> str:
    return RE_MASK.sub(" ", s).replace("\n", " ")


def extract_dialogue_candidates(row: Mapping[str, str]) -> Dict[str, object]:
    """Extract deduplicated span candidates + metadata for one dialogue."""
    msgs = json.loads(row["payload"])
    vert = row["vertical"]
    n_msgs = len(msgs)
    buyer_indices = [i for i, m in enumerate(msgs) if not m["side"]]
    last_buyer_idx = buyer_indices[-1] if buyer_indices else -1
    first_buyer_idx = buyer_indices[0] if buyer_indices else -1

    # Build dialogue-level texts for Stage A
    dlg_parts = [f"__V_{vert}__"]
    buyer_parts = [f"__V_{vert}__"]
    for i, m in enumerate(msgs):
        tag = "S_" if m["side"] else "B_"
        cleaned = _clean_snippet(m["text"])
        dlg_parts.append(f"{tag} {cleaned}")
        if not m["side"]:
            buyer_parts.append(cleaned)
            if i == last_buyer_idx:
                dlg_parts.append(f"LASTB_ {cleaned}")
                buyer_parts.append(f"LASTB_ {cleaned}")

    dlg_text = " ".join(dlg_parts)
    buyer_dlg_text = " ".join(buyer_parts)

    raw_occs: List[Dict[str, object]] = []
    match_group_id = 0

    for msg_idx, m in enumerate(msgs):
        raw_text = m["text"]
        masked = _mask_noise(raw_text)
        is_buyer = not bool(m["side"])
        msg_len = max(1, len(raw_text))

        # Check subsequent seller reply cues
        seller_after = any(bool(msgs[j]["side"]) for j in range(msg_idx + 1, n_msgs))
        next_seller_neg = False
        for j in range(msg_idx + 1, min(n_msgs, msg_idx + 3)):
            if msgs[j]["side"] and RE_SELLER_NEG.search(msgs[j]["text"]):
                next_seller_neg = True
                break

        def add_occ(
            cs: int,
            ce: int,
            core_str: str,
            unit_str: str,
            grp_id: int,
            is_word: bool,
            is_range: bool,
            is_range_upper: bool,
            is_range_lower: bool,
        ) -> None:
            cand_text = raw_text[cs:ce].strip()
            if not cand_text or len(cand_text) > 35:
                return
            left_60 = _clean_snippet(raw_text[max(0, cs - 60) : cs])
            right_60 = _clean_snippet(raw_text[ce : min(len(raw_text), ce + 60)])
            left_20 = raw_text[max(0, cs - 25) : cs]
            right_25 = raw_text[ce : min(len(raw_text), ce + 25)]

            unit_id, mult = _classify_unit(unit_str)
            val = _parse_numeric_value(core_str, mult) if not is_word else (
                1_000_000.0 if ("мил" in cand_text.lower() or "лям" in cand_text.lower()) else 1000.0
            )
            unconsumed_unit = 1.0 if (unit_id == 0 and RE_UNIT_RIGHT.search(right_25)) else 0.0
            glued_unit = 1.0 if (unit_id == 0 and ce < len(raw_text) and raw_text[ce].isalpha()) else 0.0

            role_tok = "B" if is_buyer else "S"
            lastb_tok = "LASTB" if msg_idx == last_buyer_idx else "OTHER"
            ctx_text = (
                f"__V_{vert}__ __R_{role_tok}__ __{lastb_tok}__ __U_{unit_id}__ "
                f"L: {left_60} __SPAN__ {cand_text} __ENDSPAN__ R: {right_60}"
            )
            msg_ctx_text = f"__V_{vert}__ __R_{role_tok}__ __{lastb_tok}__ {_clean_snippet(raw_text)}"
            bound_text = (
                f"__V_{vert}__ __U_{unit_id}__ __UNCON_{int(unconsumed_unit)}__ "
                f"{_clean_snippet(left_20[-18:])} [[ {cand_text} ]] {_clean_snippet(right_25[:18])}"
            )

            raw_digits = re.sub(r"\D", "", core_str)
            raw_int = int(raw_digits) if raw_digits and len(raw_digits) <= 9 else -1

            feats = [
                1.0 if is_buyer else 0.0,
                1.0 if msg_idx == last_buyer_idx else 0.0,
                1.0 if msg_idx == first_buyer_idx else 0.0,
                float((last_buyer_idx - msg_idx) if (is_buyer and last_buyer_idx >= 0) else 10),
                float(n_msgs - 1 - msg_idx),
                float(msg_idx) / max(1, n_msgs - 1),
                float(ce) / msg_len,
                float(n_msgs),
                float(len(buyer_indices)),
                1.0 if seller_after else 0.0,
                1.0 if next_seller_neg else 0.0,
                math.log1p(max(0.0, val)),
                1.0 if (unit_id == 0 and 1985 <= raw_int <= 2027) else 0.0,
                1.0 if (raw_int > 0 and raw_int % 100 == 0) else 0.0,
                1.0 if (raw_int > 0 and raw_int % 1000 == 0) else 0.0,
                float(len(cand_text)),
                float(sum(c.isdigit() for c in cand_text)),
                1.0 if unit_id > 0 else 0.0,
                float(unit_id),
                unconsumed_unit,
                glued_unit,
                1.0 if cand_text.endswith(".") else 0.0,
                1.0 if "," in cand_text else 0.0,
                1.0 if "." in cand_text else 0.0,
                1.0 if " " in cand_text else 0.0,
                1.0 if is_word else 0.0,
                1.0 if is_range else 0.0,
                1.0 if is_range_upper else 0.0,
                1.0 if is_range_lower else 0.0,
                1.0 if RE_LEFT_PRICE.search(left_20) else 0.0,
                1.0 if RE_RIGHT_PRICE.search(right_25) else 0.0,
                1.0 if RE_ANTI_RIGHT.search(right_25) else 0.0,
                1.0 if RE_ANTI_LEFT.search(left_20) else 0.0,
                float(sum(len(m_["text"]) for m_ in msgs)),
            ]

            raw_occs.append(
                {
                    "text": cand_text,
                    "msg_idx": msg_idx,
                    "char_end": ce,
                    "is_buyer": is_buyer,
                    "grp_id": grp_id,
                    "ctx_text": ctx_text,
                    "msg_text": msg_ctx_text,
                    "bound_text": bound_text,
                    "feats": feats,
                }
            )

        for m_num in RE_NUM.finditer(masked):
            match_group_id += 1
            gid = match_group_id
            s1, e1 = m_num.start(1), m_num.end(1)
            c1 = raw_text[s1:e1].strip()
            has_range = m_num.group(2) is not None

            add_occ(s1, e1, c1, "", gid, False, False, False, has_range)
            starts: List[Tuple[int, bool, bool, bool]] = [(s1, False, False, has_range)]

            if has_range:
                s2, e2 = m_num.start(2), m_num.end(2)
                c2 = raw_text[s2:e2].strip()
                add_occ(s2, e2, c2, "", gid, False, False, True, False)
                add_occ(s1, e2, raw_text[s1:e2].strip(), "", gid, False, True, False, False)
                starts.append((s2, False, True, False))
                starts.append((s1, True, False, False))

            for st, is_r, is_ru, is_rl in starts:
                core_s = raw_text[st : (e2 if (has_range and not is_rl) else e1)].strip()
                for g_idx in (3, 4):
                    if m_num.group(g_idx):
                        ge = m_num.end(g_idx)
                        sub = raw_text[st:ge]
                        unit_sub = raw_text[
                            (e2 if (has_range and not is_rl) else e1) : ge
                        ].strip()
                        add_occ(st, ge, core_s, unit_sub, gid, False, is_r, is_ru, is_rl)
                        if sub.rstrip().endswith("."):
                            dot_pos = sub.rstrip().rfind(".")
                            if dot_pos > 0:
                                add_occ(
                                    st,
                                    st + dot_pos,
                                    core_s,
                                    unit_sub.rstrip("."),
                                    gid,
                                    False,
                                    is_r,
                                    is_ru,
                                    is_rl,
                                )

        for m_word in RE_WORD.finditer(masked):
            w_s, w_e = m_word.start(1), m_word.end(1)
            w_txt = raw_text[w_s:w_e].strip()
            if not w_txt or w_txt.isdigit():
                continue
            # Require at least one actual Russian price/number word (avoid matching pure "руб" alone)
            if w_txt.lower() in {"руб", "руб.", "рублей", "рубля", "рубль", "р", "р."}:
                continue
            match_group_id += 1
            add_occ(w_s, w_e, w_txt, w_txt, match_group_id, True, False, False, False)

    # Deduplicate occurrences by exact candidate text, keeping primary (last buyer, else last seller)
    by_text: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for occ in raw_occs:
        by_text[occ["text"]].append(occ)

    n_total_cands = len(by_text)
    n_buyer_cands = sum(1 for occs in by_text.values() if any(o["is_buyer"] for o in occs))
    last_buyer_cand_text = None
    for occ in raw_occs:
        if occ["is_buyer"]:
            last_buyer_cand_text = occ["text"]
    last_any_cand_text = raw_occs[-1]["text"] if raw_occs else None

    # Precompute group max lengths so we know shortest/longest within each regex match group
    grp_lens: Dict[int, List[int]] = defaultdict(list)
    for occ in raw_occs:
        grp_lens[occ["grp_id"]].append(len(occ["text"]))

    unique_cands: List[Dict[str, object]] = []
    for txt, occs in by_text.items():
        buyer_occs = [o for o in occs if o["is_buyer"]]
        primary = buyer_occs[-1] if buyer_occs else occs[-1]
        gid = primary["grp_id"]
        glens = grp_lens[gid]
        is_longest = 1.0 if len(txt) == max(glens) else 0.0
        is_shortest = 1.0 if len(txt) == min(glens) else 0.0

        extra_feats = [
            float(len(buyer_occs)),
            float(len(occs) - len(buyer_occs)),
            float(n_total_cands),
            float(n_buyer_cands),
            1.0 if txt == last_buyer_cand_text else 0.0,
            1.0 if txt == last_any_cand_text else 0.0,
            is_longest,
            is_shortest,
            float(VERTICAL_TO_ID[vert]),
        ]
        # Vertical one-hot
        vert_oh = [1.0 if vert == v else 0.0 for v in VERTICALS]

        unique_cands.append(
            {
                "text": txt,
                "grp_id": gid,
                "occs": occs,
                "primary": primary,
                "base_feats": primary["feats"] + extra_feats + vert_oh,
            }
        )

    return {
        "chat_id": str(row["chat_id"]),
        "vertical": vert,
        "target": row.get("target", "NONE"),
        "dlg_text": dlg_text,
        "buyer_dlg_text": buyer_dlg_text,
        "cands": unique_cands,
    }


def extract_dataset(rows: Sequence[Dict[str, str]]) -> Tuple[List[Dict[str, object]], float]:
    dlgs = [extract_dialogue_candidates(r) for r in rows]
    pos = sum(1 for d in dlgs if d["target"] != "NONE")
    hit = sum(
        1
        for d in dlgs
        if d["target"] != "NONE" and any(c["text"] == d["target"] for c in d["cands"])
    )
    recall = (hit / pos) if pos > 0 else 1.0
    return dlgs, recall


# ---------------------------------------------------------------------------
# Stage A & B: Sparse NLP Models (Vectorize once, 5-fold OOF via liblinear)
# ---------------------------------------------------------------------------
def _oof_and_eval_tfidf_lr(
    fit_texts: Sequence[str],
    fit_y: np.ndarray,
    fit_w: np.ndarray,
    fit_folds: np.ndarray,
    eval_texts: Sequence[str],
    n_splits: int,
    word_max_features: int,
    char_max_features: int,
    C: float,
    word_ngram: Tuple[int, int] = (1, 2),
    char_ngram: Tuple[int, int] = (3, 4),
    use_char: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    vec_w = TfidfVectorizer(
        ngram_range=word_ngram,
        max_features=word_max_features,
        sublinear_tf=True,
        min_df=2,
        dtype=np.float32,
        token_pattern=r"(?u)\b\w+\b|[₽%?!:]",
    )
    Xw_fit = vec_w.fit_transform(fit_texts)
    Xw_ev = vec_w.transform(eval_texts) if eval_texts else sparse.csr_matrix((0, Xw_fit.shape[1]), dtype=np.float32)

    if use_char:
        vec_c = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=char_ngram,
            max_features=char_max_features,
            sublinear_tf=True,
            min_df=3,
            dtype=np.float32,
        )
        Xc_fit = vec_c.fit_transform(fit_texts)
        Xc_ev = vec_c.transform(eval_texts) if eval_texts else sparse.csr_matrix((0, Xc_fit.shape[1]), dtype=np.float32)
        X_fit = sparse.hstack([Xw_fit, Xc_fit], format="csr")
        X_ev = sparse.hstack([Xw_ev, Xc_ev], format="csr")
    else:
        X_fit, X_ev = Xw_fit, Xw_ev

    oof_p = np.zeros(len(fit_texts), dtype=np.float64)
    for fold in range(n_splits):
        tr_mask = fit_folds != fold
        va_mask = fit_folds == fold
        clf = LogisticRegression(C=C, solver="liblinear", tol=1e-3, max_iter=200)
        clf.fit(X_fit[tr_mask], fit_y[tr_mask], sample_weight=fit_w[tr_mask])
        oof_p[va_mask] = clf.predict_proba(X_fit[va_mask])[:, 1]

    clf_full = LogisticRegression(C=C, solver="liblinear", tol=1e-3, max_iter=200)
    clf_full.fit(X_fit, fit_y, sample_weight=fit_w)
    ev_p = clf_full.predict_proba(X_ev)[:, 1] if len(eval_texts) else np.zeros(0, dtype=np.float64)
    return oof_p, ev_p


def compute_oof_and_eval_nlp(
    fit_dlgs: Sequence[Dict[str, object]],
    eval_dlgs: Sequence[Dict[str, object]],
    n_splits: int = 5,
    seed: int = 42,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Compute leak-free 5-fold OOF NLP scores on fit_dlgs and full-fit scores on eval_dlgs."""
    t_nlp = time.time()
    n_fit = len(fit_dlgs)
    y_dlg = np.array([1 if d["target"] != "NONE" else 0 for d in fit_dlgs], dtype=np.int32)
    w_dlg = np.array([TRAIN_VERTICAL_WEIGHTS[d["vertical"]] for d in fit_dlgs], dtype=np.float32)
    strata = [f"{d['vertical']}_{int(d['target'] != 'NONE')}" for d in fit_dlgs]

    fit_dlg_texts = [d["dlg_text"] for d in fit_dlgs]
    fit_buyer_texts = [d["buyer_dlg_text"] for d in fit_dlgs]
    eval_dlg_texts = [d["dlg_text"] for d in eval_dlgs]
    eval_buyer_texts = [d["buyer_dlg_text"] for d in eval_dlgs]

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    dlg_fold_id = np.zeros(n_fit, dtype=np.int32)
    for fold, (_, va_idx) in enumerate(skf.split(fit_dlg_texts, strata)):
        dlg_fold_id[va_idx] = fold

    oof_p_dlg, eval_p_dlg = _oof_and_eval_tfidf_lr(
        fit_dlg_texts, y_dlg, w_dlg, dlg_fold_id, eval_dlg_texts,
        n_splits=n_splits, word_max_features=30000, char_max_features=30000, C=2.0, char_ngram=(3, 4),
    )
    oof_p_buyer, eval_p_buyer = _oof_and_eval_tfidf_lr(
        fit_buyer_texts, y_dlg, w_dlg, dlg_fold_id, eval_buyer_texts,
        n_splits=n_splits, word_max_features=25000, char_max_features=25000, C=2.0, char_ngram=(3, 4),
    )

    def flatten_primary(dlgs: Sequence[Dict[str, object]], has_fold: bool = False):
        ctx_t, msg_t, bnd_t, y_arr, w_arr, folds = [], [], [], [], [], []
        for d_idx, d in enumerate(dlgs):
            t = d["target"]
            vw = TRAIN_VERTICAL_WEIGHTS[d["vertical"]]
            for c in d["cands"]:
                p = c["primary"]
                ctx_t.append(p["ctx_text"])
                msg_t.append(p["msg_text"])
                bnd_t.append(p["bound_text"])
                y_arr.append(1 if (t != "NONE" and c["text"] == t) else 0)
                w_arr.append(vw)
                if has_fold:
                    folds.append(dlg_fold_id[d_idx])
        return (
            ctx_t,
            msg_t,
            bnd_t,
            np.array(y_arr, dtype=np.int32),
            np.array(w_arr, dtype=np.float32),
            np.array(folds, dtype=np.int32),
        )

    f_ctx, f_msg, f_bnd, f_y, f_w, f_folds = flatten_primary(fit_dlgs, has_fold=True)
    e_ctx, e_msg, e_bnd, _, _, _ = flatten_primary(eval_dlgs, has_fold=False)

    oof_cand_ctx, eval_cand_ctx = _oof_and_eval_tfidf_lr(
        f_ctx, f_y, f_w, f_folds, e_ctx,
        n_splits=n_splits, word_max_features=30000, char_max_features=25000, C=2.0, char_ngram=(3, 4),
    )
    oof_cand_msg, eval_cand_msg = _oof_and_eval_tfidf_lr(
        f_msg, f_y, f_w, f_folds, e_msg,
        n_splits=n_splits, word_max_features=30000, char_max_features=0, C=1.5, use_char=False,
    )
    oof_cand_bnd, eval_cand_bnd = _oof_and_eval_tfidf_lr(
        f_bnd, f_y, f_w, f_folds, e_bnd,
        n_splits=n_splits, word_max_features=15000, char_max_features=25000, C=1.5, char_ngram=(2, 4),
    )
    print(f"  NLP Stage A+B done in {time.time() - t_nlp:.1f}s (cands={len(f_ctx)})", flush=True)

    fit_nlp = {
        "p_dlg": oof_p_dlg,
        "p_buyer": oof_p_buyer,
        "cand_ctx": oof_cand_ctx,
        "cand_msg": oof_cand_msg,
        "cand_bnd": oof_cand_bnd,
    }
    eval_nlp = {
        "p_dlg": eval_p_dlg,
        "p_buyer": eval_p_buyer,
        "cand_ctx": eval_cand_ctx,
        "cand_msg": eval_cand_msg,
        "cand_bnd": eval_cand_bnd,
    }
    return fit_nlp, eval_nlp


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def build_feature_matrix(
    dlgs: Sequence[Dict[str, object]],
    nlp_scores: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, int]]]:
    """Assemble dense feature matrix X, target y, sample weights w, and (dlg_idx, cand_idx) map."""
    rows_X: List[List[float]] = []
    rows_y: List[int] = []
    rows_w: List[float] = []
    cand_ref: List[Tuple[int, int]] = []

    cursor = 0
    p_dlg_arr = nlp_scores["p_dlg"]
    p_buyer_arr = nlp_scores["p_buyer"]
    c_ctx_arr = nlp_scores["cand_ctx"]
    c_msg_arr = nlp_scores["cand_msg"]
    c_bnd_arr = nlp_scores["cand_bnd"]

    for d_idx, d in enumerate(dlgs):
        cands = d["cands"]
        n_c = len(cands)
        if n_c == 0:
            continue

        p_dlg = float(p_dlg_arr[d_idx])
        p_buyer = float(p_buyer_arr[d_idx])
        l_dlg = _logit(p_dlg)
        l_buyer = _logit(p_buyer)

        slice_ctx = c_ctx_arr[cursor : cursor + n_c]
        slice_msg = c_msg_arr[cursor : cursor + n_c]
        slice_bnd = c_bnd_arr[cursor : cursor + n_c]
        cursor += n_c

        comb = 0.45 * slice_ctx + 0.30 * slice_msg + 0.25 * slice_bnd

        max_ctx = float(np.max(slice_ctx))
        max_msg = float(np.max(slice_msg))
        max_bnd = float(np.max(slice_bnd))
        max_comb = float(np.max(comb))
        sorted_comb = np.sort(comb)[::-1]
        second_comb = float(sorted_comb[1]) if n_c > 1 else 0.0
        sum_comb = float(np.sum(comb)) + 1e-9

        # Match-group max boundary score
        grp_max_bnd: Dict[int, float] = {}
        grp_max_ctx: Dict[int, float] = {}
        for c_i, c in enumerate(cands):
            gid = int(c["grp_id"])
            if gid not in grp_max_bnd or slice_bnd[c_i] > grp_max_bnd[gid]:
                grp_max_bnd[gid] = float(slice_bnd[c_i])
            if gid not in grp_max_ctx or slice_ctx[c_i] > grp_max_ctx[gid]:
                grp_max_ctx[gid] = float(slice_ctx[c_i])

        order_comb = np.argsort(-comb)
        ranks = np.empty(n_c, dtype=np.float64)
        ranks[order_comb] = np.arange(n_c, dtype=np.float64)

        vert_w = TRAIN_VERTICAL_WEIGHTS[d["vertical"]]
        gold = d["target"]

        for c_i, c in enumerate(cands):
            sc_ctx = float(slice_ctx[c_i])
            sc_msg = float(slice_msg[c_i])
            sc_bnd = float(slice_bnd[c_i])
            sc_comb = float(comb[c_i])
            gid = int(c["grp_id"])

            nlp_feats = [
                p_dlg,
                p_buyer,
                l_dlg,
                l_buyer,
                sc_ctx,
                sc_msg,
                sc_bnd,
                sc_comb,
                _logit(sc_ctx),
                _logit(sc_msg),
                _logit(sc_bnd),
                sc_ctx - max_ctx,
                sc_msg - max_msg,
                sc_bnd - max_bnd,
                sc_comb - max_comb,
                sc_comb - second_comb,
                sc_comb / max(1e-6, max_comb),
                sc_comb / sum_comb,
                float(ranks[c_i]),
                sc_bnd - grp_max_bnd[gid],
                sc_ctx - grp_max_ctx[gid],
                p_dlg * sc_ctx,
                p_buyer * sc_ctx,
            ]
            rows_X.append(c["base_feats"] + nlp_feats)
            rows_y.append(1 if (gold != "NONE" and c["text"] == gold) else 0)
            rows_w.append(vert_w)
            cand_ref.append((d_idx, c_i))

    X = np.array(rows_X, dtype=np.float32)
    y = np.array(rows_y, dtype=np.int32)
    w = np.array(rows_w, dtype=np.float32)
    return X, y, w, cand_ref


# ---------------------------------------------------------------------------
# Stage C & D: GBDT Ensemble & Regularized Threshold Calibration
# ---------------------------------------------------------------------------
def train_gbdt_ensemble(
    X_train: np.ndarray,
    y_train: np.ndarray,
    w_train: np.ndarray,
    X_eval: np.ndarray,
) -> np.ndarray:
    configs = [
        {"max_depth": 6, "learning_rate": 0.05, "max_iter": 380, "min_samples_leaf": 30, "l2_regularization": 0.5, "random_state": 42},
        {"max_depth": 8, "learning_rate": 0.04, "max_iter": 420, "min_samples_leaf": 40, "l2_regularization": 1.5, "random_state": 43},
        {"max_depth": 5, "learning_rate": 0.06, "max_iter": 350, "min_samples_leaf": 25, "l2_regularization": 0.2, "random_state": 44},
    ]
    preds = np.zeros(len(X_eval), dtype=np.float64)
    for cfg in configs:
        clf = HistGradientBoostingClassifier(**cfg)
        clf.fit(X_train, y_train, sample_weight=w_train)
        preds += clf.predict_proba(X_eval)[:, 1]
    return preds / len(configs)


def score_dialogues(
    dlgs: Sequence[Dict[str, object]],
    cand_ref: Sequence[Tuple[int, int]],
    cand_probs: np.ndarray,
) -> List[Dict[str, object]]:
    best_per_dlg: List[Tuple[str, float]] = [("NONE", 0.0) for _ in range(len(dlgs))]
    for (d_idx, c_i), prob in zip(cand_ref, cand_probs):
        txt = dlgs[d_idx]["cands"][c_i]["text"]
        if prob > best_per_dlg[d_idx][1]:
            best_per_dlg[d_idx] = (txt, float(prob))

    out: List[Dict[str, object]] = []
    for d, (txt, prob) in zip(dlgs, best_per_dlg):
        out.append(
            {
                "chat_id": d["chat_id"],
                "vertical": d["vertical"],
                "target": d["target"],
                "best_text": txt,
                "best_score": prob,
            }
        )
    return out


def _best_threshold(
    items: Sequence[Dict[str, object]],
    default_t: float = 0.45,
    min_t: float = 0.20,
    max_t: float = 0.70,
    reg_lambda: float = 0.03,
) -> float:
    best_obj = -1e9
    best_t = default_t
    for t in np.linspace(min_t, max_t, 51):
        p = t_cnt = c = 0
        for it in items:
            g = it["target"]
            pred = it["best_text"] if (it["best_text"] != "NONE" and it["best_score"] >= t) else "NONE"
            if g != "NONE":
                t_cnt += 1
            if pred != "NONE":
                p += 1
            if g != "NONE" and pred == g:
                c += 1
        f1 = (2.0 * c / (p + t_cnt)) if (p + t_cnt) > 0 else 0.0
        obj = f1 - reg_lambda * ((t - default_t) ** 2)
        if obj > best_obj:
            best_obj = obj
            best_t = float(t)
    return best_t


def calibrate_thresholds_cv(
    scored_val: Sequence[Dict[str, object]],
    n_splits: int = 5,
) -> Tuple[Dict[str, object], Dict[str, object], Dict[str, float]]:
    strata = [f"{it['vertical']}_{int(it['target'] != 'NONE')}" for it in scored_val]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_preds: Dict[str, str] = {}
    fold_th: List[Dict[str, float]] = []

    for tr_idx, va_idx in skf.split(scored_val, strata):
        tr_items = [scored_val[i] for i in tr_idx]
        global_t = _best_threshold(tr_items, default_t=0.45, min_t=0.15, max_t=0.70, reg_lambda=0.04)
        th_v: Dict[str, float] = {}
        for v in VERTICALS:
            v_items = [it for it in tr_items if it["vertical"] == v]
            reg = 0.04 if v == "Services" else 0.05
            th_v[v] = _best_threshold(v_items, default_t=global_t, min_t=0.12, max_t=0.72, reg_lambda=reg)
        fold_th.append(th_v)

        for i in va_idx:
            it = scored_val[i]
            t = th_v[it["vertical"]]
            oof_preds[it["chat_id"]] = it["best_text"] if (it["best_text"] != "NONE" and it["best_score"] >= t) else "NONE"

    raw_preds = {
        it["chat_id"]: (it["best_text"] if (it["best_text"] != "NONE" and it["best_score"] >= 0.45) else "NONE")
        for it in scored_val
    }
    raw_metrics = compute_stepik_metrics(scored_val, raw_preds)
    cv_metrics = compute_stepik_metrics(scored_val, oof_preds)
    final_th = {v: float(np.mean([ft[v] for ft in fold_th])) for v in VERTICALS}
    return raw_metrics, cv_metrics, final_th


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    t0 = time.time()
    print(f"Loading data from: {DATA_DIR}", flush=True)
    train_rows = load_csv_rows(DATA_DIR / "train.csv")
    val_rows = load_csv_rows(DATA_DIR / "val.csv")
    test_rows = load_csv_rows(DATA_DIR / "test.csv")

    print("Extracting candidate spans...")
    train_dlgs, train_rec = extract_dataset(train_rows)
    val_dlgs, val_rec = extract_dataset(val_rows)
    test_dlgs, _ = extract_dataset(test_rows)
    print(f"Candidate recall -> train: {train_rec:.4%} | val: {val_rec:.4%} ({time.time()-t0:.1f}s)")

    print("\n--- Validation Phase (Train -> Val) ---")
    fit_nlp, val_nlp = compute_oof_and_eval_nlp(train_dlgs, val_dlgs, n_splits=5, seed=42)
    X_tr, y_tr, w_tr, _ = build_feature_matrix(train_dlgs, fit_nlp)
    X_va, _, _, va_ref = build_feature_matrix(val_dlgs, val_nlp)
    print(f"Features built: X_train={X_tr.shape}, X_val={X_va.shape} ({time.time()-t0:.1f}s)")

    val_cand_probs = train_gbdt_ensemble(X_tr, y_tr, w_tr, X_va)
    scored_val = score_dialogues(val_dlgs, va_ref, val_cand_probs)
    raw_metrics, cv_metrics, final_th = calibrate_thresholds_cv(scored_val)

    print(format_metrics_report(raw_metrics, prefix="[Val Raw thr=0.45] "))
    print(format_metrics_report(cv_metrics, prefix="[Val 5-fold CV thr] "))
    print("Calibrated thresholds:", {k: round(v, 4) for k, v in final_th.items()})

    use_th = final_th if cv_metrics["macro_f1"] >= raw_metrics["macro_f1"] else {v: 0.45 for v in VERTICALS}

    print("\n--- Final Refit Phase (Train + Val -> Test) ---")
    full_dlgs = train_dlgs + val_dlgs
    full_nlp, test_nlp = compute_oof_and_eval_nlp(full_dlgs, test_dlgs, n_splits=5, seed=101)
    X_full, y_full, w_full, _ = build_feature_matrix(full_dlgs, full_nlp)
    X_te, _, _, te_ref = build_feature_matrix(test_dlgs, test_nlp)

    test_cand_probs = train_gbdt_ensemble(X_full, y_full, w_full, X_te)
    scored_test = score_dialogues(test_dlgs, te_ref, test_cand_probs)

    test_preds = {
        it["chat_id"]: (
            it["best_text"]
            if (it["best_text"] != "NONE" and it["best_score"] >= use_th[it["vertical"]])
            else "NONE"
        )
        for it in scored_test
    }

    write_submission(test_rows, test_preds, OUTPUT_CSV)
    summary = verify_submission(DATA_DIR / "test.csv", OUTPUT_CSV)
    print(f"\nSaved & verified submission: {OUTPUT_CSV}")
    print(f"Rows: {summary['rows']} | Positive counts: {summary['vert_pos']}")
    print("Positive rates:", {k: f"{v:.1%}" for k, v in summary["vert_pos_rate"].items()})
    if summary["comma_examples"]:
        print("Comma-quoted samples:", summary["comma_examples"])
    print(f"Total runtime: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
