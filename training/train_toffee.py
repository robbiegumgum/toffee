#!/usr/bin/env python3
"""Train Toffee's learned card gate and wording-style ranking from exported study sessions.

What it trains
  1. Card gate: a logistic regression that predicts "was this a useful moment for a card?"
     (the thumbs up / down ratings) from the per-trigger features the app records. In the app,
     Study mode -> "Learned gate" hides cards whose predicted probability is below the threshold.
  2. Style ranking: a Bradley-Terry model (a logistic regression on pairwise choices) of which
     card wording style people prefer, from the blind A/B comparisons in the review screen.

Usage
  pip install -r requirements.txt
  python train_toffee.py sessions/*.json          # your downloaded session files
  python train_toffee.py --demo                   # synthetic data, to check that everything runs

Outputs (in --out, default ./toffee-training-output)
  toffee-model.json   load it in the app: Study mode -> Load trained model
  cards.csv           one row per trigger (features, rating, gate probability) for your own analysis
  comparisons.csv     one row per wording comparison
  report.txt          the evaluation that is also printed to the screen
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Must match GATE_FEATURES in src/learning/features.ts (same names, same order).
GATE_FEATURES = [
    "isRecap", "confusion", "drift", "confPeak8s", "browZ8s", "squintZ8s", "smileZ8s",
    "attendFrac30s", "driftDurationS", "sinceLastCardS", "wordsPerMin", "sessionMin",
]
STYLES = ["standard", "concise", "detailed", "example"]
MIN_PER_CLASS = 5  # refuse to fit a gate with fewer useful or not-useful ratings than this

out_lines: list[str] = []


def say(text: str = "") -> None:
    print(text)
    out_lines.append(text)


# ---------------------------------------------------------------------------- loading

def load_sessions(paths: list[str]) -> list[dict]:
    sessions = []
    for p in paths:
        try:
            s = json.loads(Path(p).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            say(f"  skipped {p}: {e}")
            continue
        if s.get("schema") != "toffee-session/1":
            say(f"  skipped {p}: not a Toffee session file")
            continue
        s["_file"] = Path(p).name
        sessions.append(s)
    return sessions


def person(s: dict) -> str:
    return (s.get("participant") or "").strip() or f"session-{s.get('sessionId', '?')}"


# ---------------------------------------------------------------------------- card gate

def gate_rows(sessions: list[dict], include_gate_sessions: bool):
    X, y, groups = [], [], []
    for s in sessions:
        for c in s.get("cards", []):
            if c.get("manual") or not c.get("shown") or c.get("rating") not in ("up", "down"):
                continue
            if c.get("mode", "collect") != "collect" and not include_gate_sessions:
                continue  # cards that already passed a gate are a filtered sample
            f = c.get("features", {})
            X.append([float(f.get(name, math.nan)) for name in GATE_FEATURES])
            y.append(1 if c["rating"] == "up" else 0)
            groups.append(person(s))
    X = np.array(X, dtype=float).reshape(-1, len(GATE_FEATURES))
    # Features missing from older files are filled with the column median.
    for j in range(X.shape[1]):
        col = X[:, j]
        if np.isnan(col).any():
            med = np.nanmedian(col) if (~np.isnan(col)).any() else 0.0
            col[np.isnan(col)] = med
    return X, np.array(y, dtype=int), np.array(groups)


def make_gate(C: float):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=2000))


def evaluate_gate(X, y, groups, C: float, threshold: float) -> dict:
    n_groups = len(set(groups))
    if n_groups >= 2:
        splitter, how = LeaveOneGroupOut(), f"leave-one-participant-out ({n_groups} participants)"
        splits = list(splitter.split(X, y, groups))
    else:
        k = int(min(5, y.sum(), (1 - y).sum()))
        if k < 2:
            return {"cv": "not enough data for cross-validation"}
        splitter, how = StratifiedKFold(n_splits=k, shuffle=True, random_state=0), f"{k}-fold within one participant"
        splits = list(splitter.split(X, y))
    oof = np.full(len(y), np.nan)
    for tr, te in splits:
        if len(set(y[tr])) < 2:
            continue  # this fold's training data has only one class
        m = make_gate(C).fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    ok = ~np.isnan(oof)
    res: dict = {"cv": how, "n_scored": int(ok.sum())}
    if ok.sum() == 0:
        return res
    yy, pp = y[ok], oof[ok]
    keep = pp >= threshold
    n_up, n_down = int(yy.sum()), int((1 - yy).sum())
    res["auc"] = float(roc_auc_score(yy, pp)) if 0 < n_up < len(yy) else None
    res["kept_useful"] = float(keep[yy == 1].mean()) if n_up else None
    res["removed_unuseful"] = float((~keep)[yy == 0].mean()) if n_down else None
    res["precision_before"] = float(yy.mean())
    res["precision_after"] = float(yy[keep].mean()) if keep.any() else None
    res["cards_shown_after"] = float(keep.mean())
    return res


def train_gate(sessions, args) -> dict | None:
    say("=" * 72)
    say("1. CARD GATE  (logistic regression: was this a useful moment for a card?)")
    say("=" * 72)
    X, y, groups = gate_rows(sessions, args.include_gate_sessions)
    n_up, n_down = int(y.sum()), int(len(y) - y.sum())
    say(f"Rated automatic cards: {len(y)}  (useful {n_up}, not useful {n_down}) from {len(set(groups))} participant(s)")
    if n_up < MIN_PER_CLASS or n_down < MIN_PER_CLASS:
        say(f"Not enough ratings yet: need at least {MIN_PER_CLASS} useful and {MIN_PER_CLASS} not-useful cards. No gate was trained.")
        return None
    per_weight = min(n_up, n_down) / len(GATE_FEATURES)
    if per_weight < 10:
        say(f"Note: {min(n_up, n_down)} cards in the smaller class for {len(GATE_FEATURES)} features "
            f"({per_weight:.1f} per feature). The usual rule of thumb is about 10, so treat the result as a pilot.")

    m = evaluate_gate(X, y, groups, args.C, args.threshold)
    say("")
    say(f"Evaluation ({m['cv']}), threshold {args.threshold:.2f}:")
    pct = lambda v: "n/a" if v is None else f"{100 * v:.0f}%"
    if "precision_before" in m:
        say(f"  Without the gate (current system): every card shown; {pct(m['precision_before'])} of cards were useful.")
        say(f"  With the gate: {pct(m['cards_shown_after'])} of cards shown; {pct(m['precision_after'])} of shown cards useful.")
        say(f"  Useful cards kept: {pct(m['kept_useful'])}.  Not-useful cards removed: {pct(m['removed_unuseful'])}.")
        auc = "n/a" if m.get("auc") is None else f"{m['auc']:.2f}"
        say(f"  AUC (0.5 = chance, 1.0 = perfect): {auc}")
    else:
        say(f"  {m['cv']}")

    final = make_gate(args.C).fit(X, y)
    scaler, lr = final.named_steps["standardscaler"], final.named_steps["logisticregression"]
    coefs = lr.coef_[0]
    say("")
    say("Feature weights (standardised, so sizes are comparable; + means 'more likely useful'):")
    for name, w in sorted(zip(GATE_FEATURES, coefs), key=lambda t: -abs(t[1])):
        say(f"  {name:<16} {w:+.3f}")
    metrics = {k: v for k, v in m.items()}
    metrics.update({"n_useful": n_up, "n_not_useful": n_down, "participants": len(set(groups))})
    return {
        "features": GATE_FEATURES,
        "mean": [float(v) for v in scaler.mean_],
        "std": [float(v) if v > 1e-12 else 1.0 for v in scaler.scale_],
        "weights": [float(v) for v in coefs],
        "bias": float(lr.intercept_[0]),
        "threshold": float(args.threshold),
        "n": int(len(y)),
        "metrics": metrics,
    }


# ---------------------------------------------------------------------------- style ranking

def comparisons(sessions: list[dict]) -> list[dict]:
    rows = []
    for s in sessions:
        for c in s.get("cards", []):
            cmp = c.get("comparison")
            if not cmp or cmp.get("winner") not in ("shown", "alternative", "tie"):
                continue
            shown, alt = c.get("style", "standard"), cmp.get("alternative")
            if shown not in STYLES or alt not in STYLES or shown == alt:
                continue
            w = cmp["winner"]
            picked_left = None if w == "tie" else ((w == "shown") == bool(cmp.get("shownOnLeft")))
            rows.append({"participant": person(s), "sessionId": s.get("sessionId"), "type": c.get("type"),
                         "shownStyle": shown, "altStyle": alt, "winner": w,
                         "shownOnLeft": bool(cmp.get("shownOnLeft")), "pickedLeft": picked_left})
    return rows


def fit_bradley_terry(rows: list[dict], C: float) -> dict[str, float]:
    """Strengths on the log-odds scale with 'standard' fixed at 0. P(a beats b) = sigmoid(s_a - s_b)."""
    present = sorted({r["shownStyle"] for r in rows} | {r["altStyle"] for r in rows}, key=STYLES.index)
    ref = "standard" if "standard" in present else present[0]
    free = [s for s in present if s != ref]
    X, y, w = [], [], []
    for r in rows:
        x = np.zeros(len(free))
        if r["shownStyle"] != ref:
            x[free.index(r["shownStyle"])] += 1
        if r["altStyle"] != ref:
            x[free.index(r["altStyle"])] -= 1
        outcomes = [(1, 0.5), (0, 0.5)] if r["winner"] == "tie" else [(1 if r["winner"] == "shown" else 0, 1.0)]
        for yy, ww in outcomes:
            # Each choice is also added mirrored (b vs a). This leaves the Bradley-Terry likelihood
            # unchanged and guarantees both classes exist, even if one side always won.
            X += [x, -x]
            y += [yy, 1 - yy]
            w += [ww / 2, ww / 2]
    lr = LogisticRegression(C=C, fit_intercept=False, max_iter=2000)
    lr.fit(np.array(X), np.array(y), sample_weight=np.array(w))
    scores = {ref: 0.0}
    scores.update({s: float(v) for s, v in zip(free, lr.coef_[0])})
    return scores


def train_styles(sessions, args) -> dict | None:
    say("")
    say("=" * 72)
    say("2. WORDING STYLE RANKING  (Bradley-Terry model of the blind A/B choices)")
    say("=" * 72)
    rows = comparisons(sessions)
    say(f"Comparisons: {len(rows)}  (ties: {sum(r['winner'] == 'tie' for r in rows)})")
    if len(rows) < 5:
        say("Not enough comparisons yet (need at least 5). No style ranking was trained.")
        return None
    scores = fit_bradley_terry(rows, args.C)
    say("")
    say("Style strengths (log-odds vs 'standard'; higher = preferred) and raw win rates:")
    for s in sorted(scores, key=lambda k: -scores[k]):
        games = [r for r in rows if s in (r["shownStyle"], r["altStyle"]) and r["winner"] != "tie"]
        wins = sum((r["winner"] == "shown") == (r["shownStyle"] == s) for r in games)
        rate = f"{wins}/{len(games)} won" if games else "no decided comparisons"
        say(f"  {s:<9} {scores[s]:+.2f}   ({rate})")
    by_type = {}
    for t in ("CLARIFY", "RECAP"):
        sub = [r for r in rows if r["type"] == t]
        if len(sub) >= 10:
            by_type[t] = fit_bradley_terry(sub, args.C)
            best = max(by_type[t], key=by_type[t].get)
            say(f"  {t}: preferred style '{best}' ({len(sub)} comparisons)")

    decided = [r for r in rows if r["pickedLeft"] is not None]
    if decided:
        left = sum(r["pickedLeft"] for r in decided)
        shown_wins = sum(r["winner"] == "shown" for r in decided)
        say("")
        say("Bias checks (each should be near 50% if choices were driven by wording alone):")
        say(f"  Left option chosen: {left}/{len(decided)} ({100 * left / len(decided):.0f}%)" + binom_note(left, len(decided)))
        say(f"  Live-shown version chosen: {shown_wins}/{len(decided)} ({100 * shown_wins / len(decided):.0f}%)"
            + binom_note(shown_wins, len(decided)) + "  [familiarity can favour the version you already saw]")
    return {"scores": scores, "byType": by_type, "n": len(rows)}


def binom_note(k: int, n: int) -> str:
    try:
        from scipy.stats import binomtest
        return f", two-sided binomial p = {binomtest(k, n, 0.5).pvalue:.3f}"
    except Exception:  # scipy missing or too old
        return ""


# ---------------------------------------------------------------------------- outputs

def write_csvs(sessions: list[dict], out: Path) -> None:
    with open(out / "cards.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["participant", "sessionId", "configFingerprint", "mode", "type", "manual", "firedAt_s", "shown",
                     "style", "rating", "ratingSource", "gateP", "dismissed", "visibleMs", "provider", "degraded", *GATE_FEATURES])
        for s in sessions:
            for c in s.get("cards", []):
                f = c.get("features", {})
                wr.writerow([person(s), s.get("sessionId"), s.get("configFingerprint"), c.get("mode", "collect"), c.get("type"),
                             int(bool(c.get("manual"))), round((c.get("firedAt", 0) - s.get("startedAtMs", 0)) / 1000, 1),
                             int(bool(c.get("shown"))), c.get("style"), c.get("rating", ""), c.get("ratingSource", ""),
                             "" if c.get("gateP") is None else round(c["gateP"], 4), c.get("dismissed", ""), c.get("visibleMs", ""),
                             c.get("provider", ""), int(bool(c.get("degraded"))), *[f.get(n, "") for n in GATE_FEATURES]])
    rows = comparisons(sessions)
    with open(out / "comparisons.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=["participant", "sessionId", "type", "shownStyle", "altStyle", "winner", "shownOnLeft", "pickedLeft"])
        wr.writeheader()
        wr.writerows(rows)


# ---------------------------------------------------------------------------- demo data

def demo_sessions(folder: Path, seed: int = 7) -> list[str]:
    """Synthetic sessions with a known structure, to check the pipeline end to end."""
    rng = random.Random(seed)
    true_style = {"standard": 0.0, "concise": 0.6, "example": 0.3, "detailed": -0.4}
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for p in range(1, 5):
        for k in range(2):
            cards, t = [], 60_000.0
            for i in range(rng.randint(12, 18)):
                t += rng.uniform(40_000, 120_000)
                recap = rng.random() < 0.4
                f = {
                    "isRecap": int(recap), "confusion": round(rng.uniform(0.6, 0.95), 3), "drift": round(rng.uniform(0, 0.4), 3),
                    "confPeak8s": round(rng.uniform(0.6, 1.0), 3), "browZ8s": round(rng.gauss(2.0, 1.2), 3),
                    "squintZ8s": round(rng.gauss(1.0, 1.0), 3), "smileZ8s": round(rng.gauss(0, 0.8), 3),
                    "attendFrac30s": round(rng.uniform(0.3 if recap else 0.7, 1.0), 3),
                    "driftDurationS": round(rng.uniform(8, 60), 1) if recap else 0.0,
                    "sinceLastCardS": round(min(600, rng.uniform(30, 300)), 1), "wordsPerMin": rng.randint(90, 170),
                    "sessionMin": round(t / 60_000, 2),
                }
                logit = 0.3 + 4.0 * (f["confPeak8s"] - 0.8) + 0.008 * (f["sinceLastCardS"] - 150) - 0.6 * f["smileZ8s"]
                if recap:
                    logit += 0.05 * (f["driftDurationS"] - 30)
                rating = "up" if rng.random() < 1 / (1 + math.exp(-logit)) else "down"
                alt = rng.choice([s for s in true_style if s != "standard"])
                if rng.random() < 0.1:
                    winner = "tie"
                else:
                    p_shown = 1 / (1 + math.exp(-(true_style["standard"] - true_style[alt])))
                    winner = "shown" if rng.random() < p_shown else "alternative"
                cards.append({
                    "triggerId": f"trg_{p}{k}{i}", "cardId": f"card_{p}{k}{i}", "type": "RECAP" if recap else "CLARIFY",
                    "manual": False, "firedAt": t, "mode": "collect", "features": f, "gateP": None, "shown": True,
                    "style": "standard", "title": "Demo card", "bullets": ["Demo bullet"], "provider": "demo", "degraded": False,
                    "rating": rating, "ratingSource": "review",
                    "comparison": {"alternative": alt, "altTitle": "Alt", "altBullets": ["Alt bullet"], "altProvider": "demo",
                                   "shownOnLeft": rng.random() < 0.5, "winner": winner, "decidedAt": "demo"},
                    "payload": {},
                })
            s = {"schema": "toffee-session/1", "sessionId": f"demo{p}{k}", "participant": f"P0{p}",
                 "startedAt": datetime.now(timezone.utc).isoformat(), "startedAtMs": 0, "mode": "collect",
                 "configFingerprint": "demo", "baseline": None, "cards": cards}
            path = folder / f"toffee-P0{p}-demo{k}.json"
            path.write_text(json.dumps(s), encoding="utf-8")
            paths.append(str(path))
    return paths


# ---------------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="*", help="session .json files (wildcards allowed)")
    ap.add_argument("--out", default="toffee-training-output", help="output folder")
    ap.add_argument("--threshold", type=float, default=0.5, help="gate threshold: hide cards below this probability")
    ap.add_argument("--C", type=float, default=1.0, help="inverse regularisation strength (smaller = simpler model)")
    ap.add_argument("--include-gate-sessions", action="store_true", help="also train on cards rated while a gate was active")
    ap.add_argument("--demo", action="store_true", help="generate synthetic sessions and train on them")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    paths = [p for pat in args.sessions for p in (glob.glob(pat) or [pat])]
    if args.demo:
        paths = demo_sessions(out / "demo-sessions")
        say(f"Demo mode: wrote {len(paths)} synthetic session files to {out / 'demo-sessions'}")
    if not paths:
        ap.print_help()
        return 1
    sessions = load_sessions(paths)
    say(f"Loaded {len(sessions)} session file(s) from {len({person(s) for s in sessions})} participant(s).")
    if not sessions:
        return 1
    prints = sorted({s.get("configFingerprint", "?") for s in sessions})
    if len(prints) > 1:
        say(f"Warning: these sessions were recorded with {len(prints)} different sensing settings ({', '.join(prints)}). "
            "Triggers from different settings are not directly comparable.")
    say("")

    gate = train_gate(sessions, args)
    styles = train_styles(sessions, args)
    write_csvs(sessions, out)
    if gate or styles:
        model = {"schema": "toffee-model/1", "trainedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "configFingerprints": prints}
        if gate:
            model["gate"] = gate
        if styles:
            model["styles"] = styles
        (out / "toffee-model.json").write_text(json.dumps(model, indent=1), encoding="utf-8")
        say("")
        say(f"Wrote {out / 'toffee-model.json'}  ->  in the app: Study mode -> Load trained model")
    else:
        say("")
        say("Nothing was trained yet, so no model file was written. Collect more ratings and comparisons.")
    say(f"Wrote {out / 'cards.csv'} and {out / 'comparisons.csv'} for your own analysis.")
    (out / "report.txt").write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
