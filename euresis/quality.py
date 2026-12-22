"""Quality control for discoveries: catch results that are true but trivial, and say what was really proved.

* ``trivial_pair(x, y)`` — a relation between two dataset columns that holds by construction rather than by
  nature: a statistic and its own p-value, a residual and the column it was computed from, an interaction term and
  its main effect, several performance metrics of one classifier, counts of the same records. Each rule returns a
  short reason, so filtered pairs are explained rather than silently dropped.
* ``positive_domain`` — the theorem prover assumes every variable is positive; statements must say so.
"""
from __future__ import annotations

import re

_P_VALUE = re.compile(r"(^p$|^pc\d|p[\W_]?val|pvalue|^fdr|q[\W_]?val|padj|adj[\W_]?p\b|-?log10[\W_]?p\b)")
_STATISTIC = re.compile(r"(chi|stat\b|statistic|^t$|t[\W_]?val|^z$|z[\W_]?score|^f$|f[\W_]?val|\blod\b|^lod|wald|"
                        r"\blrt\b|deviance|log[\W_]?lik|likelihood)")
_RESIDUAL = re.compile(r"(resid(ual)?s?([\W_]|$)|anomal|deviation|detrend|_dev$|^dev_|delta|_diff$|^diff_)")
_METRIC = re.compile(r"^(acc|accuracy|precision|prec|recall|rec|sensitivity|specificity|spec|f1|f1[\W_]?score|"
                     r"f[\W_]?score|tss|hss|auc|roc[\W_]?auc|pr[\W_]?auc|mcc|kappa|tpr|fpr|tnr|fnr|ppv|npv|"
                     r"balanced[\W_]?acc\w*|bacc|gss|csi|far|pod|pofd|brier|bss|logloss|log[\W_]?loss)$")
_COUNT = re.compile(r"(credit|credito|materia|subject|course|asignatura|registro|enrol|matric|aprob|reprob|cursad|"
                    r"inscrit)")


def _norm(name) -> str:
    return str(name).strip().lower()


def _first_token(name: str) -> str:
    t = re.split(r"[\W_]+", name)
    return t[0] if t else ""


def trivial_pair(cx, cy) -> str | None:
    """Why the relation between columns cx and cy is true by construction — or None if no rule applies."""
    a, b = _norm(cx), _norm(cy)
    if any(re.search(r"(^|[\W_])(qc|qa|flag|flags|quality[\W_]?flag)($|[\W_])", n) for n in (a, b)):
        return "a quality-control flag (a code describing data quality, not a measured quantity)"
    if any(re.search(r"(^|[\W_])(calc|calculated|derived|computed|estimated)($|[\W_])", n) for n in (a, b)):
        return "a calculated column (computed from other columns of the same table)"
    if any(re.search(r"^(column|col|unnamed|var|field|v|x|y|c)\W*\d|unlabelled", n) for n in (a, b)):
        return "an unnamed column (cannot be interpreted)"
    if (_P_VALUE.search(a) and _STATISTIC.search(b)) or (_P_VALUE.search(b) and _STATISTIC.search(a)):
        return "a test statistic and its p-value (a p-value is a fixed function of its statistic)"
    if bool(_RESIDUAL.search(a)) != bool(_RESIDUAL.search(b)) and _first_token(a) and \
            _first_token(a) == _first_token(b):
        return "a residual/anomaly and the quantity it was computed from"
    if _METRIC.match(a) and _METRIC.match(b):
        return "two performance metrics of the same classifier (both computed from one confusion matrix)"
    if _COUNT.search(a) and _COUNT.search(b):
        return "two tallies of the same student records (bookkeeping: credits, courses, enrolments)"
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    ra, rb = a[i:].strip("_. -"), b[i:].strip("_. -")
    if i >= 2 and ra.isalpha() and rb.isalpha() and ra != rb and (ra in rb or rb in ra) and max(len(ra), len(rb)) <= 2:
        return "an interaction/combined term and one of its own components (e.g. effAB vs effB)"
    return None


def positive_domain(variables, assumptions) -> str:
    """The domain the prover actually used: every variable positive, plus the stated bounds."""
    return ", ".join([f"{v} > 0" for v in variables] + list(assumptions))
