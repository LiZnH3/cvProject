"""Offline verification of a complete Dev30 direct-counting run (Python 3.9+)."""
import argparse
import csv
import json
import math
import re
from decimal import Decimal
from pathlib import Path


def load(path, required):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []
        if not set(required).issubset(headers) or len(set(headers)) != len(headers):
            raise ValueError(f"{path}: invalid or missing columns")
        for i, record in enumerate(reader, 2):
            if None in record or None in record.values():
                raise ValueError(f"{path}:{i} malformed row")
            row = {k: v.strip() for k, v in record.items()}
            key = row["id"]
            if not re.fullmatch(r"[0-9]+", key) or key in rows:
                raise ValueError(f"{path}:{i} invalid or duplicate ID {key!r}")
            rows[key] = row
    if len(rows) != 30:
        raise ValueError(f"{path}: expected 30 distinct IDs, found {len(rows)}")
    return rows


def number(row, key, optional=False):
    value = row.get(key, "")
    if optional and not value:
        return None
    decimal = key in ("cost", "latency_ms")
    pattern = r"[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?" if decimal else r"[0-9]+"
    if not re.fullmatch(pattern, value) or (decimal and not math.isfinite(float(value))):
        raise ValueError(f"ID {row['id']}: invalid {key} {value!r}")
    return Decimal(value) if decimal else int(value)


def metrics(rows):
    errors = [r["signed_error"] for r in rows]
    n = len(rows)
    exact = errors.count(0)
    stats = dict(n=n, mae=sum(map(abs, errors)) / n,
                 rmse=math.sqrt(sum(x * x for x in errors) / n),
                 exact_count=exact, exact_accuracy=exact / n, signed_bias=sum(errors) / n)
    for field in ("latency_ms", "input_tokens", "output_tokens", "cost"):
        values = [r[field] for r in rows if r[field] is not None]
        stats[field + "_n"] = len(values)
        total = sum(values) if len(values) == n else None
        if field == "latency_ms":
            stats["mean_latency_ms"] = float(total / n) if total is not None else None
        else:
            stats["total_" + field] = float(total) if isinstance(total, Decimal) else total
        if values and len(values) < n:
            stats["known_" + field + "_subtotal"] = float(sum(values))
    stats["total_tokens"] = (stats["total_input_tokens"] + stats["total_output_tokens"]
                             if stats["input_tokens_n"] == stats["output_tokens_n"] == n else None)
    return stats


def summarize(root, predictions, output, currency=""):
    inputs = load(root / "input/dev30.csv", ["id", "label"])
    truth = load(root / "scoring/dev30_answers.csv", ["id", "label", "count", "bin"])
    preds = load(predictions, ["id", "pred", "status"])
    if not (inputs.keys() == truth.keys() == preds.keys()):
        raise ValueError("Prediction IDs, input IDs and answer IDs must match exactly")
    rows = []
    for key, item in inputs.items():
        answer, pred = truth[key], preds[key]
        if pred["status"] != "ok":
            raise ValueError(f"ID {key}: status is not ok")
        if not answer["bin"] or not item["label"] or answer["label"] != item["label"]:
            raise ValueError(f"ID {key}: invalid label or bin")
        count, estimate = number(answer, "count"), number(pred, "pred")
        diff = estimate - count
        usage = {k: number(pred, k, True) for k in ("latency_ms", "input_tokens", "output_tokens", "cost")}
        rows.append(dict(id=key, label=item["label"], bin=answer["bin"], truth=count,
                         pred=estimate, signed_error=diff, abs_error=abs(diff), exact=int(diff == 0),
                         **usage, currency=pred.get("currency", currency), status=pred["status"]))
    currencies = {r["currency"] for r in rows if r["cost"] is not None}
    if len(currencies) > 1:
        raise ValueError("Cannot aggregate costs in mixed or inconsistent currencies")
    result = metrics(rows)
    result["currency"] = next(iter(currencies), None) or None
    groups = sorted({r["bin"] for r in rows}, key=lambda b: int(b.split("-")[0]))
    result["by_bin"] = {b: metrics([r for r in rows if r["bin"] == b]) for b in groups}
    output.mkdir(parents=True, exist_ok=True)
    with (output / "per_image.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "predictions", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--currency", default="", help="e.g. CNY if all cost values use yuan")
    args = parser.parse_args()
    try:
        result = summarize(args.root, args.predictions, args.output, args.currency)
    except (ValueError, OSError) as e:
        parser.error(str(e))
    print("n={n}  MAE={mae:.6f}  RMSE={rmse:.6f}  Exact={exact_count}/{n} ({exact_accuracy:.2%})".format(**result))
