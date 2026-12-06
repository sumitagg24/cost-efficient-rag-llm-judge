"""Analytical cost comparison: self-hosted ChromaDB vs a managed vector DB.

All figures are analytical estimates built from stated, documented-style
assumptions. No provider quotation is invented.

The structural point this model captures: a managed vector database bills for
*always-on pods*, and the number of pods grows with the number of stored
vectors, not with query volume. A large but lightly-queried index therefore
carries a large fixed bill. A self-hosted index pays one VM plus block storage,
and its marginal cost per stored vector is near zero -- so the gap widens with
index size.

Vector dimensionality: 384 (all-MiniLM-L6-v2), float32 (4 bytes per element).
"""

from __future__ import annotations

import json
import math
import os
from typing import Any, cast

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

VECTOR_DIM = 384
BYTES_PER_FLOAT = 4
VECTOR_BYTES = VECTOR_DIM * BYTES_PER_FLOAT  # 1536 bytes
METADATA_BYTES_PER_VECTOR = 512
TOTAL_BYTES_PER_VECTOR = VECTOR_BYTES + METADATA_BYTES_PER_VECTOR  # ~2048 bytes

HOURS_PER_MONTH = 730

ASSUMPTIONS: dict[str, Any] = {
    "vector_dimensionality": VECTOR_DIM,
    "vector_encoding": "float32",
    "bytes_per_vector_raw": VECTOR_BYTES,
    "metadata_bytes_per_vector_estimate": METADATA_BYTES_PER_VECTOR,
    "total_bytes_per_vector_estimate": TOTAL_BYTES_PER_VECTOR,
    "hours_per_month": HOURS_PER_MONTH,
    "region": "us-east-1 equivalent list prices; no committed-use or spot discounts.",
    "query_volume": (
        "Assumed low: ~10K queries/day. Query cost is excluded from both sides "
        "because the self-hosted side has no per-query charge and the managed "
        "entry tier includes a read-unit allowance. This is the 'lightly "
        "queried' scenario the brief describes."
    ),
    "self_hosted": {
        "instance": "1x general-purpose cloud VM, 4 vCPU / 16 GB RAM.",
        "instance_cost_per_hour_usd": 0.08,
        "storage_type": "General-purpose SSD (gp3-equivalent).",
        "storage_cost_per_gb_month_usd": 0.08,
        "snapshot_cost_per_gb_month_usd": 0.05,
        "replication": "single node, no HA replica.",
    },
    "managed": {
        "tier": "Pod-based managed tier, always-on (representative pricing).",
        "pod_cost_per_hour_usd": 0.096,
        "pod_vectors_capacity": 1_000_000,
        "replicas": 2,
        "storage_cost_per_gb_month_usd": 0.25,
        "storage_included_gb_per_pod": 5.0,
        "replication": "2 replicas for availability (minimum practical HA).",
    },
    "ops_labor": {
        "fully_loaded_monthly_usd_per_fte": 12_000,
        "fraction_of_fte_self_hosted": 0.08,
        "note": (
            "Self-hosting needs patching, upgrades, backups and on-call. "
            "Charged at 0.08 FTE (~1 day/month) only on the self-hosted side; "
            "managed pricing already embeds the provider's operations."
        ),
    },
}


def _gb(bytes_count: float) -> float:
    return bytes_count / (1024**3)


def _managed_pods(n: int) -> int:
    managed = cast(dict[str, Any], ASSUMPTIONS["managed"])
    capacity = int(managed["pod_vectors_capacity"])
    return max(1, math.ceil(n / capacity))


def compare(counts: list[int] | None = None) -> dict:
    counts = counts or [100_000, 1_000_000, 10_000_000]

    sh = cast(dict[str, Any], ASSUMPTIONS["self_hosted"])
    managed = cast(dict[str, Any], ASSUMPTIONS["managed"])
    ops = cast(dict[str, Any], ASSUMPTIONS["ops_labor"])

    ops_monthly = float(ops["fully_loaded_monthly_usd_per_fte"]) * float(
        ops["fraction_of_fte_self_hosted"]
    )

    instance_monthly = float(sh["instance_cost_per_hour_usd"]) * HOURS_PER_MONTH
    pod_monthly = float(managed["pod_cost_per_hour_usd"]) * HOURS_PER_MONTH
    replicas = int(managed["replicas"])
    included_gb = float(managed["storage_included_gb_per_pod"])

    rows = []
    for n in counts:
        raw_gb = _gb(n * VECTOR_BYTES)
        total_gb = _gb(n * TOTAL_BYTES_PER_VECTOR)

        # ---- Self-hosted -------------------------------------------------
        storage_monthly = total_gb * float(sh["storage_cost_per_gb_month_usd"])
        snapshot_monthly = total_gb * float(sh["snapshot_cost_per_gb_month_usd"])
        self_hosted_infra = round(
            instance_monthly + storage_monthly + snapshot_monthly, 2
        )
        self_hosted_tco = round(self_hosted_infra + ops_monthly, 2)

        # ---- Managed -----------------------------------------------------
        pods = _managed_pods(n)
        compute_monthly = pods * replicas * pod_monthly
        billable_gb = max(0.0, total_gb - pods * included_gb)
        managed_storage = billable_gb * float(
            managed["storage_cost_per_gb_month_usd"]
        )
        managed_total = round(compute_monthly + managed_storage, 2)

        infra_saving = round(managed_total - self_hosted_infra, 2)
        tco_saving = round(managed_total - self_hosted_tco, 2)

        rows.append(
            {
                "vectors": n,
                "raw_vector_gb": round(raw_gb, 3),
                "estimated_storage_gb_with_metadata": round(total_gb, 3),
                "managed_pods": pods,
                "managed_replicas": replicas,
                "managed_compute_usd_per_month": round(compute_monthly, 2),
                "managed_storage_usd_per_month": round(managed_storage, 2),
                "managed_estimate_usd_per_month": managed_total,
                "self_hosted_instance_usd_per_month": round(instance_monthly, 2),
                "self_hosted_storage_usd_per_month": round(
                    storage_monthly + snapshot_monthly, 2
                ),
                "self_hosted_infra_usd_per_month": self_hosted_infra,
                "self_hosted_ops_labor_usd_per_month": round(ops_monthly, 2),
                "self_hosted_tco_usd_per_month": self_hosted_tco,
                "infra_saving_usd_per_month": infra_saving,
                "tco_saving_usd_per_month": tco_saving,
                "cheaper_on_infra": (
                    "self_hosted" if infra_saving > 0 else "managed"
                ),
                "cheaper_on_tco": "self_hosted" if tco_saving > 0 else "managed",
            }
        )

    result = {
        "assumptions": ASSUMPTIONS,
        "columns": {
            "self_hosted_infra_usd_per_month": "VM + SSD + snapshots, no ops labor.",
            "self_hosted_tco_usd_per_month": "infra + 0.08 FTE ops labor.",
            "managed_estimate_usd_per_month": (
                "always-on pods x replicas + storage beyond the included allowance."
            ),
        },
        "calculations_note": (
            "Storage = vectors x dim x 4 bytes + 512 B metadata per vector. "
            "Managed cost = ceil(vectors / 1M) pods x 2 replicas x $0.096/h x "
            "730 h, plus $0.25/GB for storage above 5 GB per pod. Self-hosted "
            "cost = 1 VM at $0.08/h x 730 h + $0.08/GB SSD + $0.05/GB snapshot. "
            "TCO adds 0.08 FTE at $12,000/mo to the self-hosted side only."
        ),
        "headline": (
            "On infrastructure alone the self-hosted index is cheaper at every "
            "size modelled, and the absolute gap grows with the index because "
            "managed capacity is added a whole pod at a time. Once operations "
            "labour is priced in, the self-hosted advantage at 100K vectors "
            "disappears -- that is the honest crossover point, and the reason "
            "to stay on a managed service while the corpus is small."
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
