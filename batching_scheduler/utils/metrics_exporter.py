"""
Metrics exporter utility for JSON and CSV formats.

Provides helper functions to export Prometheus metrics in different formats
for easier consumption by clients and monitoring tools.
"""

import csv
import io
import json
from typing import Dict, List, Any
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
        elif "gpu_memory_allocated" in name:
            stats["gpu"]["allocated_bytes"] = value
            stats["gpu"]["allocated_mb"] = value / (1024 ** 2)
        elif "gpu_memory_reserved" in name:
            stats["gpu"]["reserved_bytes"] = value
            stats["gpu"]["reserved_mb"] = value / (1024 ** 2)
        elif "gpu_memory_peak" in name:
            stats["gpu"]["peak_bytes"] = value
            stats["gpu"]["peak_mb"] = value / (1024 ** 2)

    return stats

