"""From the repo root, use python3 run_qwen_dev30.py --run to complete the team's Dev30."""
import argparse
import hashlib
import csv
from pathlib import Path
import subprocess
import sys

from qwen_dev30 import execute
from dev30_summary import summarize


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", action="store_true", help="Run missing requests through the paid DashScope API.")
    cli.add_argument("--env", type=Path, default=Path(".env"))
    cli.add_argument("--retry-failed", action="store_true")
    cli.add_argument("--limit", type=int, default=30)
    cli.add_argument("--out", type=Path, default=Path("results/task2/dev30_qwen"))
    cli.add_argument("--data", type=Path, default=Path("data/dev30"))
    args = cli.parse_args()
    args.input = args.data / "input"
    manifest = args.input / "dev30.csv"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != "611884c214afe42e659c53bc959879a2ca3a1e55b0bf1c81cef8f4eb3ae0a4c9":
        raise ValueError("Expected the original group Dev30 manifest")
    execute(args)
    pred = args.out / "dev30_predictions.csv"
    if not pred.is_file():
        return
    with pred.open(encoding="utf-8-sig",newline="") as f:
        if sum(row.get("status")=="ok" for row in csv.DictReader(f))!=30:
            print("Waiting for 30 valid predictions. No scoring attempted.")
            return
    scorer = args.data / "scoring/score.py"
    if hashlib.sha256(scorer.read_bytes()).hexdigest() != "cda41e085ac5714ca7fa6642af95d300e7c66e87563deeeb07fa2f331f6cff54":
        raise ValueError("The group's scoring script changed. Review before running.")
    stats = summarize(args.data, pred, args.out, "CNY")
    score = subprocess.check_output([sys.executable,"-I","-B",str(scorer),"dev30",str(pred)],text=True).strip()
    expected = "n={n}  MAE={mae:.6f}  RMSE={rmse:.6f}  Exact={exact_count}/{n} ({exact_accuracy:.2%})".format(**stats)
    if score != expected:
        raise ValueError("The two scoring implementations disagree")
    (args.out/"score.txt").write_text(score+"\n", encoding="utf-8")
    print(score)
    print("Verified against team score.py")
    print("Mean latency (ms):",stats["mean_latency_ms"],"Tokens:",stats["total_tokens"],
          "Estimated cost (CNY):",stats["total_cost"])


if __name__=="__main__":
    try:
        main()
    except (ValueError, OSError) as e:
        raise SystemExit(str(e))
