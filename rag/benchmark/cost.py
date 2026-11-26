"""Analytical cost comparison: local ChromaDB vs managed vector database.

All figures are analytical estimates based on documented pricing assumptions,
clearly labeled as estimates. No provider quotations are invented.
Vector dimensionality: 384 (all-MiniLM-L6-v2), float32 (4 bytes).

Comparison:
- Low-cost architecture: ChromaDB on a self-hosted VM (CPU/RAM, local disk).
- Managed vector database: representative managed offering.
"""

from __future__ import annotations

import json
import os
from typing import Any, cast

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

VECTOR_DIM = 384
BYTES_PER_FLOAT = 4
VECTOR_BYTES = VECTOR_DIM * BYTES_PER_FLOAT  # 1536 bytes
METADATA_BYTES_PER_VECTOR = 512
TOTAL_BYTES_PER_VECTOR = VECTOR_BYTES + METADATA_BYTES_PER_VECTOR  # ~2048 bytes

ASSUMPTIONS = {
    "vector_dimensionality": VECTOR_DIM,
    "vector_encoding": "float32",
    "bytes_per_vector_raw": VECTOR_BYTES,
    "metadata_bytes_per_vector_estimate": METADATA_BYTES_PER_VECTOR,
    "total_bytes_per_vector_estimate": TOTAL_BYTES_PER_VECTOR,
    "replication": {
        "self_hosted": "single node, no replication (development/low-cost).",
        "managed": "3x replica factor typical for managed HA.",
    },
    "self_hosted": {
        "instance": "General-purpose cloud VM, 4 vCPU / 16 GB RAM.",
        "storage_type": "General-purpose SSD (gp3-equivalent).",
        "storage_cost_per_gb_month_usd": 0.08,
        "instance_cost_per_hour_usd": 0.08,
        "backup_cost_per_gb_month_usd": 0.05,
    },
    "managed": {
        "tier": "Starter / entry managed tier (representative).",
        "storage_cost_per_gb_month_usd": 0.25,
        "index_read_write_units": "included up to tier limits; overage estimate applied.",
        "backup_included": "1-day point-in-time restore included at entry tier.",
    },
}


def _gb(bytes_count: int) -> float:
    return bytes_count / (1024**3)


def compare(counts: list[int] | None = None) -> dict:
    counts = counts or [100_000, 1_000_000, 10_000_000]
    rows = []
    for n in counts:
        raw_gb = _gb(n * VECTOR_BYTES)
        total_gb = _gb(n * TOTAL_BYTES_PER_VECTOR)

        self_hosted_cfg = cast(dict[str, Any], ASSUMPTIONS["self_hosted"])
        managed_cfg = cast(dict[str, Any], ASSUMPTIONS["managed"])

        instance_monthly = float(self_hosted_cfg["instance_cost_per_hour_usd"]) * 730
        storage_monthly = total_gb * float(
            self_hosted_cfg["storage_cost_per_gb_month_usd"]
        )
        backup_monthly = total_gb * float(
            self_hosted_cfg["backup_cost_per_gb_month_usd"]
        )
        self_hosted_total = round(
            instance_monthly + storage_monthly + backup_monthly, 2
        )

        managed_gb = total_gb * 3
        managed_storage = managed_gb * float(
            managed_cfg["storage_cost_per_gb_month_usd"]
        )
        managed_total = round(managed_storage, 2)

        rows.append(
            {
                "vectors": n,
                "raw_vector_gb": round(raw_gb, 3),
                "estimated_storage_gb_with_metadata": round(total_gb, 3),
                "managed_storage_gb_3x_replica": round(managed_gb, 3),
                "self_hosted_estimate_usd_per_month": self_hosted_total,
                "managed_estimate_usd_per_month": managed_total,
                "cheaper": (
                    "self_hosted" if self_hosted_total < managed_total else "managed"
                ),
            }
        )

    result = {
        "assumptions": ASSUMPTIONS,
        "calculations_note": (
            "Analytical estimates only. Storage = vectors * dim * 4 bytes + "
            "metadata overhead. Self-hosted includes a 4vCPU/16GB VM (730 h/mo), "
            "SSD storage and snapshots. Managed uses 3x replication and a premium "
            "per-GB rate. Real pricing varies by provider, region and tier."
        ),
        "rows": rows,
    }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(
        os.path.join(RESULTS_DIR, "cost_comparison.json"), "w", encoding="utf-8"
    ) as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    compare()
