"""Render a one-page monitoring snapshot from a running API's /metrics endpoint.

A dependency-light alternative to Grafana for quick checks / reports:
    python scripts/metrics_dashboard.py http://localhost:8000 reports/figures/11_api_metrics_dashboard.png
"""

from __future__ import annotations

import sys
import urllib.request
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from prometheus_client.parser import text_string_to_metric_families  # noqa: E402


def scrape(base_url: str) -> dict:
    text = urllib.request.urlopen(f"{base_url.rstrip('/')}/metrics", timeout=10).read().decode()
    samples = defaultdict(list)
    for fam in text_string_to_metric_families(text):
        for s in fam.samples:
            samples[s.name].append((s.labels, s.value))
    return samples


def main(base_url: str, out: str) -> None:
    m = scrape(base_url)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    fig.suptitle(f"Heart Disease API - monitoring snapshot ({base_url})", fontweight="bold", fontsize=14)

    # 1 requests by endpoint/status
    ax = axes[0, 0]
    reqs = sorted(m["heart_api_requests_total"], key=lambda x: -x[1])
    labels = [f"{lab['method']} {lab['endpoint']}\n{lab['status']}" for lab, _ in reqs]
    colors = ["#C8553D" if lab["status"].startswith(("4", "5")) else "#4C78A8" for lab, _ in reqs]
    ax.bar(labels, [v for _, v in reqs], color=colors)
    ax.set_title("Requests by endpoint & status")
    for i, (_, v) in enumerate(reqs):
        ax.text(i, v, f"{int(v)}", ha="center", va="bottom")

    # 2 latency histogram for /predict
    ax = axes[0, 1]
    buckets = [
        (float(lab["le"]), v)
        for lab, v in m["heart_api_request_latency_seconds_bucket"]
        if lab["endpoint"] == "/predict" and lab["le"] != "+Inf"
    ]
    buckets.sort()
    prev, edges, counts = 0, [], []
    for le, cum in buckets:
        edges.append(f"<={le * 1000:g}ms")
        counts.append(cum - prev)
        prev = cum
    ax.bar(edges, counts, color="#72B7B2")
    ax.set_title("/predict latency distribution")
    ax.tick_params(axis="x", rotation=45)
    cnt = sum(v for lab, v in m["heart_api_request_latency_seconds_count"] if lab["endpoint"] == "/predict")
    tot = sum(v for lab, v in m["heart_api_request_latency_seconds_sum"] if lab["endpoint"] == "/predict")
    if cnt:
        ax.text(
            0.98,
            0.95,
            f"mean {1000 * tot / cnt:.1f} ms\nn = {int(cnt)}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            bbox=dict(fc="white", ec="#ccc"),
        )

    # 3 predictions by class
    ax = axes[0, 2]
    preds = m["heart_api_predictions_total"]
    ax.pie(
        [v for _, v in preds],
        labels=[f"{lab['label']}\n{int(v)}" for lab, v in preds],
        colors=["#4C9F70", "#C8553D"],
        startangle=90,
        wedgeprops=dict(width=0.45),
    )
    ax.set_title("Predictions by class")

    # 4 probability distribution
    ax = axes[1, 0]
    pb = sorted(
        (float(lab["le"]), v)
        for lab, v in m["heart_api_prediction_probability_bucket"]
        if lab["le"] != "+Inf"
    )
    prev, xs, ys = 0, [], []
    for le, cum in pb:
        xs.append(f"{le - 0.1:.1f}-{le:.1f}")
        ys.append(cum - prev)
        prev = cum
    ax.bar(xs[1:], ys[1:], color="#9D755D")
    ax.set_title("Predicted P(disease) histogram")
    ax.tick_params(axis="x", rotation=45)

    # 5 drift counters
    ax = axes[1, 1]
    drift = m.get("heart_api_input_out_of_training_range_total", [])
    if drift:
        ax.barh([lab["feature"] for lab, _ in drift], [v for _, v in drift], color="#E45756")
    else:
        ax.text(0.5, 0.5, "no out-of-range inputs", ha="center", transform=ax.transAxes)
    ax.set_title("Inputs outside training range (drift signal)")

    # 6 summary text
    ax = axes[1, 2]
    ax.axis("off")
    total = sum(v for _, v in m["heart_api_requests_total"])
    errors = sum(v for lab, v in m["heart_api_requests_total"] if lab["status"].startswith(("4", "5")))
    pos = dict((lab["label"], v) for lab, v in preds).get("heart_disease", 0)
    info = m.get("heart_api_model_info", [({}, 0)])[0][0]
    lines = [
        f"Model: {info.get('model_name', '?')}",
        f"Version: {info.get('model_version', '?')}",
        f"Total requests: {int(total)}",
        f"Error rate: {errors / max(total, 1):.1%}",
        f"Positive rate: {pos / max(sum(v for _, v in preds), 1):.1%}",
    ]
    ax.text(0.05, 0.9, "\n".join(lines), va="top", fontsize=13, family="monospace")
    ax.set_title("Summary")

    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    main(
        sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000",
        sys.argv[2] if len(sys.argv) > 2 else "reports/figures/11_api_metrics_dashboard.png",
    )
