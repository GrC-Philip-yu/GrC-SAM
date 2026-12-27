"""Offline Gate 1 locator metrics and checkpoint ordering (Gate 0B, section 6)."""

from fractions import Fraction
from math import isfinite

import numpy as np


ROOTS = 1024
DIRECTIONS = ("add", "remove")
BIN_EDGES = np.arange(16, dtype=np.float64) / 15


class NoDirectionalErrors(ValueError):
    """Calibration is undefined for at least one direction; do not enter Joint."""

    def __init__(self, directions):
        self.directions = tuple(directions)
        self.thresholds = dict.fromkeys(self.directions)
        super().__init__(f"NO_DIRECTIONAL_ERRORS: {', '.join(self.directions)}")


def _array(record, name):
    a = np.asarray(record[name])
    if a.shape != (ROOTS,) or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"{name} must be a finite numeric array of shape ({ROOTS},)")
    return a


def _counts(record, name, minimum):
    a = _array(record, name)
    if (a < minimum).any() or (a >= 2**63).any() or (
        a.dtype.kind == "f" and (a != np.floor(a)).any()
    ):
        raise ValueError(f"{name} must contain integer counts in [{minimum}, 2**63)")
    return a.astype(np.int64, copy=False)


def _prepare(records):
    areas, data = [], {d: [] for d in DIRECTIONS}
    for index, record in enumerate(records):
        try:
            area = _counts(record, "owner_area", 1)
            areas.append(area)
            for direction in DIRECTIONS:
                scores = _array(record, f"scores_{direction}")
                density = _array(record, f"density_{direction}")
                errors = _counts(record, f"errors_{direction}", 0)
                if scores.dtype.kind != "f" or scores.dtype.itemsize != 4:
                    raise ValueError(f"scores_{direction} must be stored float32 values")
                if any(((x < 0) | (x > 1)).any() for x in (scores, density)):
                    raise ValueError(f"scores_{direction} and density_{direction} must be in [0, 1]")
                if (errors > area).any():
                    raise ValueError(f"errors_{direction} exceeds owner_area")
                data[direction].append((scores, density.astype(np.float64), errors))
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"record {index}: {exc}") from exc
    if not areas:
        raise ValueError("at least one locator record is required")
    return np.stack(areas), {d: tuple(map(np.stack, zip(*data[d]))) for d in DIRECTIONS}


def _macro(values, total):
    return dict(value=float(np.mean(values)) if len(values) else None,
                valid_n=len(values), undefined_n=total - len(values))


def _density_metrics(p, q, positive):
    bins = np.searchsorted(BIN_EDGES[1:-1], p, side="right")
    n = np.bincount(bins, minlength=15)
    p_sum = np.bincount(bins, weights=p, minlength=15)
    q_sum = np.bincount(bins, weights=q, minlength=15)
    reliability = [dict(left=float(BIN_EDGES[i]), right=float(BIN_EDGES[i + 1]),
                        n=int(count), mean_prediction=float(p_sum[i] / count) if count else None,
                        mean_target=float(q_sum[i] / count) if count else None)
                   for i, count in enumerate(n)]
    ap = None
    if positive.any():
        order = np.argsort(-p, kind="stable")
        ends = np.r_[np.flatnonzero(p[order][1:] != p[order][:-1]), p.size - 1]
        tp = np.cumsum(positive[order])[ends]
        ap = float(np.sum((tp / (ends + 1)) * (np.diff(tp, prepend=0) / tp[-1])))
    return dict(brier=float(np.mean((p - q) ** 2)),
                ece=float(np.abs(p_sum - q_sum).sum() / p.size), ap=ap,
                reliability_bins=reliability)


def _coverage(scores, errors):
    order = np.argsort(-scores, axis=1, kind="stable")
    ranked = np.take_along_axis(errors, order, axis=1)
    # Use Python integers only when the int64 accumulator could overflow.
    dtype = object if int(errors.max()) * errors.size >= 2**63 else np.int64
    prefix = np.pad(np.cumsum(ranked, axis=1, dtype=dtype), ((0, 0), (1, 0)))
    pooled = prefix.sum(axis=0)
    totals = prefix[:, -1]
    valid = totals > 0

    def auc(row):
        total = int(row[-1])
        return Fraction(2 * sum(map(int, row[1:-1])) + total, 2 * ROOTS * total) if total else None

    exact = auc(pooled)
    per_instance_auc = [auc(row) for row in prefix]
    valid_auc = [float(x) for x in per_instance_auc if x is not None]
    return dict(k=np.arange(ROOTS + 1), pooled_prefix_mass=pooled,
                per_instance_prefix_mass=prefix, per_instance_error_mass=totals,
                per_instance_auc=per_instance_auc, pooled_auc_exact=exact,
                pooled_auc=float(exact) if exact is not None else None,
                pooled_curve=pooled.astype(np.float64) / int(pooled[-1]) if exact is not None else None,
                macro_auc=_macro(valid_auc, len(scores)),
                macro_curve=(prefix[valid].astype(np.float64) / totals[valid, None].astype(np.float64)).mean(axis=0)
                if valid.any() else None)


def evaluate_locator(records):
    """Evaluate row-major records with float32 scores_<direction>, density_<direction>,
    integer errors_<direction> and owner_area arrays, each of shape (1024,).

    Returns add/remove reports and warmup_auc_exact (Fraction or None) with
    warmup_auc for display. Coverage arrays share the k=0..1024 axis.
    """
    areas, data = _prepare(records)
    report = {}
    for d, (scores, p, errors) in data.items():
        q = errors / areas
        positive = errors > 0
        pooled = _density_metrics(p.ravel(), q.ravel(), positive.ravel())
        instances = [_density_metrics(*row) for row in zip(p, q, positive)]
        macro = {key: _macro([x[key] for x in instances if x[key] is not None], len(areas))
                 for key in ("brier", "ece", "ap")}
        report[d] = dict(pooled=pooled, macro=macro, per_instance=instances,
                         coverage=_coverage(scores, errors))
    a, r = (report[d]["coverage"]["pooled_auc_exact"] for d in DIRECTIONS)
    exact = (a + r) / 2 if a is not None and r is not None else None
    return dict(**report, warmup_auc_exact=exact,
                warmup_auc=float(exact) if exact is not None else None)


def _ratio_metrics(t, a, e):
    return (t / a if a else None, t / e if e else None,
            Fraction(5 * t, 4 * e + a) if e else None)


def _scan(scores, errors, areas, totals):
    scores, errors, areas = scores.ravel(), errors.ravel(), areas.ravel()
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    ends = np.r_[0, np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]) + 1, scores.size]
    e = sum(totals)
    n = len(totals)
    counts, selected_t, selected_a = [0] * n, [0] * n, [0] * n
    macro_sums = [0.0, 0.0, 0.0]
    valid = [0, sum(x > 0 for x in totals), sum(x > 0 for x in totals)]
    histogram = {0: n}
    rows = []
    best_key = None
    t = a = 0
    for start, end in zip(np.r_[0, ends[:-1]], ends):
        updates = {}
        for root in order[start:end]:
            i = int(root) // ROOTS
            dt, da, dk = updates.get(i, (0, 0, 0))
            updates[i] = dt + int(errors[root]), da + int(areas[root]), dk + 1
        for i, (dt, da, dk) in updates.items():
            old = _ratio_metrics(selected_t[i], selected_a[i], totals[i])
            old_k = counts[i]
            histogram[old_k] -= 1
            if not histogram[old_k]:
                del histogram[old_k]
            counts[i] += dk
            histogram[counts[i]] = histogram.get(counts[i], 0) + 1
            valid[0] += old_k == 0
            t += dt
            a += da
            selected_t[i] += dt
            selected_a[i] += da
            new = _ratio_metrics(selected_t[i], selected_a[i], totals[i])
            for j, (before, after) in enumerate(zip(old, new)):
                macro_sums[j] += float(after or 0) - float(before or 0)
        tau = float(sorted_scores[start]) if end else 2.0
        precision, recall, f2 = _ratio_metrics(t, a, e)
        macro = {key: dict(value=macro_sums[j] / valid[j] if valid[j] else None,
                           valid_n=valid[j], undefined_n=n - valid[j])
                 for j, key in enumerate(("precision", "recall", "f2"))}
        row = dict(tau=tau, selected_roots=int(end), T=t, A=a, E=e,
                   precision=precision, recall=recall, f2=float(f2), f2_exact=f2,
                   macro=macro, candidate_count_histogram=dict(sorted(histogram.items())))
        rows.append(row)
        key = (f2, -int(end), tau)
        if best_key is None or key > best_key:
            best_key, best_index, best_counts = key, len(rows) - 1, tuple(counts)
    return dict(tau=rows[best_index]["tau"], selected_index=best_index,
                selected=rows[best_index], selected_per_instance_counts=best_counts, rows=rows)


def calibrate_thresholds(records):
    """Return add/remove scans in descending threshold order, starting at 2.0.

    Uses stored float32 scores unchanged and inclusive selection. Raises
    NoDirectionalErrors (with affected directions and null thresholds) before
    scanning if either direction has no error mass.
    """
    areas, data = _prepare(records)
    totals = {d: [sum(map(int, row)) for row in data[d][2]] for d in DIRECTIONS}
    missing = [d for d in DIRECTIONS if not any(totals[d])]
    if missing:
        raise NoDirectionalErrors(missing)
    return {d: _scan(data[d][0], data[d][2], areas, totals[d]) for d in DIRECTIONS}


def warmup_checkpoint_key(auc_exact, epoch):
    """Maximize this key: exact warm-up Fraction, then earlier epoch."""
    if auc_exact is None:
        raise ValueError("warm-up AUC is undefined; checkpoint selection must stop")
    if not isinstance(auc_exact, Fraction) or not 0 <= auc_exact <= 1:
        raise ValueError("auc_exact must be a Fraction in [0, 1]")
    return auc_exact, -epoch


def joint_checkpoint_key(mean_iou, latency, epoch):
    """Maximize this key using recorded Dev MeanIoU and end-to-end mean latency."""
    if not isfinite(mean_iou) or not 0 <= mean_iou <= 1:
        raise ValueError("mean_iou must be finite and in [0, 1]")
    if not isfinite(latency) or latency < 0:
        raise ValueError("latency must be finite and nonnegative")
    return mean_iou, -latency, -epoch
