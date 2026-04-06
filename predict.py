#!/usr/bin/env python3
"""
predict.py
----------
Command-line interface for IPL win prediction.

Usage examples
--------------
# Interactive mode (prompts for all inputs)
python predict.py

# Direct mode (all args supplied)
python predict.py \
    --team1 "Mumbai Indians" \
    --team2 "Chennai Super Kings" \
    --venue "Wankhede Stadium" \
    --toss-winner "Mumbai Indians" \
    --toss-decision bat \
    --pitch-type batting \
    --spin 3 \
    --pace 7 \
    --pitch-score 180

# Batch mode (CSV of match contexts → predictions CSV)
python predict.py --batch fixtures.csv --output predictions.csv
"""

import argparse
import sys
import json
import csv
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from prediction import IPLPredictor

# ── ANSI colour helpers ───────────────────────────────────────────────────────
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"
DIM    = "\033[2m"

def _c(text, *codes): return "".join(codes) + str(text) + RESET
def _bar(prob, width=40):
    filled = int(prob * width)
    return f"[{GREEN}{'█' * filled}{DIM}{'░' * (width - filled)}{RESET}]"


# ── Pretty print prediction ───────────────────────────────────────────────────
def print_result(result: dict) -> None:
    t1, t2 = result["team1"], result["team2"]
    p1, p2 = result["team1_win_prob"], result["team2_win_prob"]
    winner  = result["predicted_winner"]
    conf    = result["confidence"]
    conf_color = GREEN if conf == "High" else YELLOW if conf == "Medium" else RED

    print()
    print(_c("=" * 60, BOLD))
    print(_c(f"  IPL WIN PROBABILITY", BOLD, CYAN))
    print(_c("=" * 60, BOLD))
    print(f"  {_c(t1, BOLD):<42} {_c(f'{p1*100:.1f}%', BOLD, GREEN if winner==t1 else RESET)}")
    print(f"  {_bar(p1)}")
    print()
    print(f"  {_c(t2, BOLD):<42} {_c(f'{p2*100:.1f}%', BOLD, GREEN if winner==t2 else RESET)}")
    print(f"  {_bar(p2)}")
    print()
    print(_c("-" * 60, DIM))
    print(f"  🏆 Predicted winner : {_c(winner, BOLD, GREEN)}")
    print(f"  Confidence          : {_c(conf, BOLD, conf_color)}")
    print(_c("-" * 60, DIM))
    print(f"\n  {_c('Top influencing factors:', BOLD)}")
    for i, f in enumerate(result["top_factors"], 1):
        icon  = "🟢" if "Team 1" in f["direction"] else "🔴"
        team_lbl = t1 if "Team 1" in f["direction"] else t2
        print(f"  {i}. {icon} {f['feature']:<35} → favours {_c(team_lbl, BOLD)}")
    print()


# ── Interactive input ─────────────────────────────────────────────────────────
def _prompt_choice(label: str, options: list, default: int = 0) -> str:
    print(f"\n  {_c(label, BOLD)}")
    for i, opt in enumerate(options):
        marker = _c("▶", GREEN) if i == default else " "
        print(f"    {marker} [{i+1}] {opt}")
    while True:
        raw = input(f"  Choice [1-{len(options)}] (default {default+1}): ").strip()
        if raw == "":
            return options[default]
        try:
            idx = int(raw) - 1
            if 0 <= idx < len(options):
                return options[idx]
        except ValueError:
            pass
        print("  Invalid — try again.")


def _prompt_float(label: str, lo: float, hi: float, default: float) -> float:
    while True:
        raw = input(f"  {_c(label, BOLD)} [{lo}–{hi}] (default {default}): ").strip()
        if raw == "":
            return default
        try:
            val = float(raw)
            if lo <= val <= hi:
                return val
        except ValueError:
            pass
        print(f"  Must be a number between {lo} and {hi}.")


def interactive_mode(predictor: IPLPredictor) -> None:
    teams  = predictor.list_teams()
    venues = predictor.list_venues()

    print(_c("\n  🏏  IPL WIN PREDICTOR — Interactive Mode\n", BOLD, CYAN))

    team1 = _prompt_choice("Select Team 1", teams)
    team2 = _prompt_choice("Select Team 2", [t for t in teams if t != team1])
    venue = _prompt_choice("Select Venue", venues)
    toss_winner   = _prompt_choice("Toss Winner", [team1, team2])
    toss_decision = _prompt_choice("Toss Decision", ["bat", "field"])
    pitch_type    = _prompt_choice("Pitch Type", ["balanced", "batting", "bowling"])
    spin_support  = _prompt_float("Spin Support", 0, 10, 5)
    pace_support  = _prompt_float("Pace Support", 0, 10, 5)
    pitch_avg     = _prompt_float("Expected Avg Score", 100, 250, 165)

    result = predictor.predict(
        team1=team1, team2=team2, venue=venue,
        toss_winner=toss_winner, toss_decision=toss_decision,
        pitch_type=pitch_type, spin_support=spin_support,
        pace_support=pace_support, pitch_avg_score=pitch_avg,
    )
    print_result(result)


# ── Batch mode ────────────────────────────────────────────────────────────────
def batch_mode(predictor: IPLPredictor, input_csv: str, output_csv: str) -> None:
    """
    Input CSV columns:
        team1, team2, venue, toss_winner, toss_decision,
        pitch_type, spin_support, pace_support, pitch_avg_score
    """
    rows = []
    with open(input_csv, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            result = predictor.predict(
                team1=row["team1"], team2=row["team2"],
                venue=row["venue"], toss_winner=row["toss_winner"],
                toss_decision=row["toss_decision"],
                pitch_type=row.get("pitch_type", "balanced"),
                spin_support=float(row.get("spin_support", 5)),
                pace_support=float(row.get("pace_support", 5)),
                pitch_avg_score=float(row.get("pitch_avg_score", 165)),
            )
            rows.append({
                "team1": result["team1"],
                "team2": result["team2"],
                "team1_win_prob": result["team1_win_prob"],
                "team2_win_prob": result["team2_win_prob"],
                "predicted_winner": result["predicted_winner"],
                "confidence": result["confidence"],
                "top_factor_1": result["top_factors"][0]["feature"] if result["top_factors"] else "",
                "top_factor_2": result["top_factors"][1]["feature"] if len(result["top_factors"]) > 1 else "",
            })
            print(f"  ✓ {result['team1']} vs {result['team2']} → {result['predicted_winner']} ({result['team1_win_prob']*100:.1f}%/{result['team2_win_prob']*100:.1f}%)")

    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n  Predictions written to: {_c(output_csv, BOLD, GREEN)}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="IPL Win Predictor CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--team1",         help="Team 1 name")
    parser.add_argument("--team2",         help="Team 2 name")
    parser.add_argument("--venue",         help="Match venue")
    parser.add_argument("--toss-winner",   help="Toss winner (team name)")
    parser.add_argument("--toss-decision", choices=["bat", "field"], help="Bat or field")
    parser.add_argument("--pitch-type",    choices=["batting", "bowling", "balanced"], default="balanced")
    parser.add_argument("--spin",          type=float, default=5.0, help="Spin support 0-10")
    parser.add_argument("--pace",          type=float, default=5.0, help="Pace support 0-10")
    parser.add_argument("--pitch-score",   type=float, default=165.0, help="Expected avg score")
    parser.add_argument("--batch",         help="Input CSV for batch predictions")
    parser.add_argument("--output",        default="predictions.csv", help="Output CSV path (batch mode)")
    parser.add_argument("--json",          action="store_true", help="Output raw JSON (non-batch)")
    parser.add_argument("--models",        default="models/", help="Path to models directory")
    args = parser.parse_args()

    print(_c("  Loading prediction engine…", DIM), end="\r")
    predictor = IPLPredictor.load(
        model_path   = f"{args.models}/best_model.pkl",
        store_path   = f"{args.models}/feature_store.pkl",
        columns_path = f"{args.models}/feature_columns.json",
        xgb_path     = f"{args.models}/xgboost.pkl",
    )
    print(" " * 35, end="\r")  # clear loading line

    # ── Batch mode ─────────────────────────────────────────────────────────────
    if args.batch:
        print(_c(f"\n  Batch prediction from: {args.batch}\n", BOLD))
        batch_mode(predictor, args.batch, args.output)
        return

    # ── Direct / interactive mode ──────────────────────────────────────────────
    direct_args = [args.team1, args.team2, args.venue, args.toss_winner, args.toss_decision]
    if all(a is not None for a in direct_args):
        result = predictor.predict(
            team1=args.team1, team2=args.team2, venue=args.venue,
            toss_winner=args.toss_winner, toss_decision=args.toss_decision,
            pitch_type=args.pitch_type, spin_support=args.spin,
            pace_support=args.pace, pitch_avg_score=args.pitch_score,
        )
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print_result(result)
    else:
        interactive_mode(predictor)


if __name__ == "__main__":
    main()
