"""Host-side aggregation for compact counters and historical histograms."""

import numpy as np


def aggregate(reports):
    rows = np.zeros((40, 2), dtype=np.int64)
    skipped = np.zeros_like(rows)
    histogram = np.zeros((40, 2, 7), dtype=np.int64)
    full = True
    for report in reports:
        if report.get("statistics_format") == "compact":
            n = np.asarray(report["phase_rows"], dtype=np.int64)
            q = np.asarray(report["phase_skipped"], dtype=np.int64)
            full = False
        else:
            h = np.asarray(report["histogram"], dtype=np.int64)
            if h.shape != histogram.shape:
                raise ValueError("Expected 40-layer, two-phase route histograms")
            histogram += h
            n, q = h.sum(-1), (h * np.arange(7)).sum(-1)
        if (
            n.shape != rows.shape
            or q.shape != rows.shape
            or np.any(n < 0)
            or np.any(q < 0)
            or np.any(q > 6 * n)
        ):
            raise ValueError("Invalid compact route counters")
        rows += n
        skipped += q
    if not np.all(rows == rows[:1]):
        raise ValueError("Layer route counters disagree on valid logical positions")
    return rows, skipped, histogram if full else None
