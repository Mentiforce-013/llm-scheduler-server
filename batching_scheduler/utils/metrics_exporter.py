"""
Metrics exporter utility for JSON and CSV formats.

Provides helper functions to export Prometheus metrics in different formats
for easier consumption by clients and monitoring tools.
"""

import csv
import io
import math
from typing import Dict, List, Any, Optional
from prometheus_client import REGISTRY


def get_metric_samples() -> List[Dict[str, Any]]:
    """
    Extract all metric samples from the Prometheus registry.

    Returns:
        List of dictionaries containing metric information.
    """
    samples = []

    for metric in REGISTRY.collect():
        metric_type = metric.type

        for sample in metric.samples:
            samples.append({
                "name": sample.name,
                "labels": sample.labels,
                "value": sample.value,
                "timestamp": sample.timestamp,
                "type": metric_type,
                "documentation": metric.documentation
            })

    return samples


def export_metrics_json() -> Dict[str, Any]:
    """
    Export metrics in JSON format.

    Returns:
        Dictionary containing all metrics organized by name.
    """
    samples = get_metric_samples()

    # Group by metric name
    metrics_dict = {}
    for sample in samples:
        name = sample["name"]
        if name not in metrics_dict:
            metrics_dict[name] = {
                "type": sample["type"],
                "documentation": sample["documentation"],
                "samples": []
            }

        metrics_dict[name]["samples"].append({
            "labels": sample["labels"],
            "value": sample["value"],
            "timestamp": sample["timestamp"]
        })

    return {
        "metrics": metrics_dict,
        "total_metrics": len(metrics_dict)
    }


def export_metrics_csv() -> str:
    """
    Export metrics in CSV format.

    Returns:
        CSV string containing all metric samples.
    """
    samples = get_metric_samples()

    # Create CSV in memory
    output = io.StringIO()
    writer = csv.writer(output)

    # Write header
    writer.writerow([
        "metric_name",
        "metric_type",
        "value",
        "labels",
        "timestamp",
        "documentation"
    ])

    # Write data rows
    for sample in samples:
        # Format labels as key=value pairs
        labels_str = ",".join(f"{k}={v}" for k, v in sample["labels"].items())

        writer.writerow([
            sample["name"],
            sample["type"],
            sample["value"],
            labels_str,
            sample["timestamp"] if sample["timestamp"] else "",
            sample["documentation"]
        ])

    return output.getvalue()


def get_summary_stats() -> Dict[str, Any]:
    """
    Get a summary of key metrics for dashboard display.

    Returns:
        Dictionary with aggregated statistics.
    """
    samples = get_metric_samples()

    stats = {
        "server": {},
        "requests": {},
        "batching": {},
        "tokens": {},
        "gpu": {}
    }

    # Extract key metrics
    for sample in samples:
        name = sample["name"]
        value = sample["value"]

        # Request metrics
        if "requests_in_flight" in name:
            stats["requests"]["in_flight"] = value
        elif "requests_total" in name:
            status = sample["labels"].get("status", "unknown")
            stats["requests"][f"total_{status}"] = stats["requests"].get(f"total_{status}", 0) + value

        # Queue metrics
        elif "queue_length" in name:
            stats["batching"]["queue_length"] = value

        # Token metrics
        elif "tokens_total" in name:
            token_type = sample["labels"].get("type", "unknown")
            stats["tokens"][f"total_{token_type}"] = stats["tokens"].get(f"total_{token_type}", 0) + value
        elif "token_throughput" in name:
            token_type = sample["labels"].get("type", "unknown")
            stats["tokens"][f"throughput_{token_type}"] = value

        # GPU metrics
        elif name == "batching_scheduler_gpu_memory_allocated_bytes":
            stats["gpu"]["allocated_bytes"] = value
            stats["gpu"]["allocated_mb"] = value / (1024 ** 2)
        elif name == "batching_scheduler_gpu_memory_reserved_bytes":
            stats["gpu"]["reserved_bytes"] = value
            stats["gpu"]["reserved_mb"] = value / (1024 ** 2)
        elif "gpu_memory_peak" in name:
            stats["gpu"]["peak_bytes"] = value
            stats["gpu"]["peak_mb"] = value / (1024 ** 2)

    return stats


def get_throughput_latency_data() -> Dict[str, Any]:
    """
    Extract throughput and latency metrics suitable for plotting curves.

    Returns data points correlating:
    - Request throughput (derived from rate of requests)
    - Token throughput (tokens/sec)
    - Latency percentiles (p50, p95, p99) from histograms
    - TTFT and TPOT statistics

    Ideal for generating throughput-latency performance curves.
    """
    samples = get_metric_samples()

    data = {
        "throughput": {
            "tokens_per_second_input": 0,
            "tokens_per_second_output": 0,
            "requests_in_flight": 0
        },
        "latency": {
            "request": {"samples": [], "count": 0, "sum": 0},
            "ttft": {"samples": [], "count": 0, "sum": 0},
            "tpot": {"samples": [], "count": 0, "sum": 0},
            "batch_processing": {"samples": [], "count": 0, "sum": 0}
        },
        "percentiles": {},
        "metadata": {
            "queue_length": 0,
            "batch_size_avg": 0
        }
    }

    batch_counts = {}
    # Collect histogram data
    histogram_buckets = {
        "request_latency": {},
        "ttft": {},
        "tpot": {},
        "batch_processing": {}
    }

    for sample in samples:
        name = sample["name"]
        value = sample["value"]
        labels = sample["labels"]

        # Throughput metrics
        if "token_throughput" in name:
            token_type = labels.get("type", "unknown")
            data["throughput"][f"tokens_per_second_{token_type}"] = value
        elif "requests_in_flight" in name:
            data["throughput"]["requests_in_flight"] = value

        # Histogram buckets and stats
        elif "request_latency_seconds" in name:
            if "_bucket" in name:
                le = labels.get("le", "inf")
                histogram_buckets["request_latency"][le] = value
            elif "_count" in name:
                data["latency"]["request"]["count"] = value
            elif "_sum" in name:
                data["latency"]["request"]["sum"] = value

        elif "time_to_first_token" in name:
            if "_bucket" in name:
                le = labels.get("le", "inf")
                histogram_buckets["ttft"][le] = value
            elif "_count" in name:
                data["latency"]["ttft"]["count"] = value
            elif "_sum" in name:
                data["latency"]["ttft"]["sum"] = value

        elif "time_per_output_token" in name:
            if "_bucket" in name:
                le = labels.get("le", "inf")
                histogram_buckets["tpot"][le] = value
            elif "_count" in name:
                data["latency"]["tpot"]["count"] = value
            elif "_sum" in name:
                data["latency"]["tpot"]["sum"] = value

        elif "batch_processing_latency" in name:
            if "_bucket" in name:
                le = labels.get("le", "inf")
                histogram_buckets["batch_processing"][le] = value
            elif "_count" in name:
                data["latency"]["batch_processing"]["count"] = value
            elif "_sum" in name:
                data["latency"]["batch_processing"]["sum"] = value

        # Keep scheduler release and model input sizes separate.
        elif name in {
            "batching_scheduler_batch_size_sum", "batching_scheduler_batch_size_count",
            "batching_scheduler_tensor_batch_size_sum", "batching_scheduler_tensor_batch_size_count",
        }:
            batch_counts[name] = value
        elif "queue_length" in name:
            data["metadata"]["queue_length"] = value

    for metric in ("batch_size", "tensor_batch_size"):
        prefix = f"batching_scheduler_{metric}"
        count = batch_counts.get(f"{prefix}_count", 0)
        data["metadata"][f"{metric}_avg"] = batch_counts.get(f"{prefix}_sum", 0) / count if count else 0

    # Calculate percentiles from histogram buckets
    for metric_name, buckets in histogram_buckets.items():
        if buckets:
            data["percentiles"][metric_name] = _calculate_percentiles(buckets)

    # Calculate averages
    for latency_type, latency_data in data["latency"].items():
        if latency_data["count"] > 0:
            latency_data["average"] = latency_data["sum"] / latency_data["count"]
        else:
            latency_data["average"] = 0

    return data


def _calculate_percentiles(buckets: Dict[str, float]) -> Dict[str, Optional[float]]:
    """
    Calculate percentiles from Prometheus histogram buckets.

    Args:
        buckets: Dictionary of {upper_bound: cumulative_count}

    Returns:
        Dictionary with p50, p95, p99 values
    """
    # Sort buckets by upper bound
    sorted_buckets = sorted(
        [(float(le) if le != "inf" else float('inf'), count)
         for le, count in buckets.items()],
        key=lambda x: x[0]
    )

    if not sorted_buckets or sorted_buckets[-1][1] == 0:
        return {"p50": 0, "p95": 0, "p99": 0}

    total_count = sorted_buckets[-1][1]  # Total observations

    percentiles = {}
    for p_name, p_value in [("p50", 0.50), ("p95", 0.95), ("p99", 0.99)]:
        target_count = total_count * p_value

        # Find bucket containing this percentile
        for i, (upper_bound, cum_count) in enumerate(sorted_buckets):
            if cum_count >= target_count:
                # An open-ended bucket has no interpolable upper bound.
                # JSON cannot represent infinity, and a finite guess misleads.
                if not math.isfinite(upper_bound):
                    percentiles[p_name] = None
                    break
                # Linear interpolation within bucket
                if i == 0:
                    lower_bound = 0
                    lower_count = 0
                else:
                    lower_bound = sorted_buckets[i-1][0]
                    lower_count = sorted_buckets[i-1][1]

                if cum_count == lower_count:
                    percentiles[p_name] = upper_bound
                else:
                    # Interpolate
                    fraction = (target_count - lower_count) / (cum_count - lower_count)
                    percentiles[p_name] = lower_bound + fraction * (upper_bound - lower_bound)
                break
        else:
            percentiles[p_name] = sorted_buckets[-1][0]

    return percentiles

