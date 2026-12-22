"""Quality control for discoveries: catch results that are true but trivial, and say what was really proved.

* ``trivial_pair(x, y)`` — a relation between two dataset columns that holds by construction rather than by
  nature: a statistic and its own p-value, a residual and the column it was computed from, an interaction term and
  its main effect, several performance metrics of one classifier, counts of the same records, a quantity and its own
  logarithm or normalised copy, adjusted vs raw p-values, a total and one of its parts, the same quantity under two
  conditions. Each rule returns a
  short reason, so filtered pairs are explained rather than silently dropped.
* ``positive_domain`` — the theorem prover assumes every variable is positive; statements must say so.
"""
from __future__ import annotations

import re

_P_VALUE = re.compile(r"(^p$|^pc\d|p[\W_]?val|pvalue|fdr|q[\W_]?val|padj|adj[\W_]?p\b|-?log10[\W_]?p\b|bonferroni|holm)")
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


_UNITS = r"(\(.*?\)|\[.*?\])"
_LOG = re.compile(r"(^|[\W_])(log|ln|log10|log2|log_e)($|[\W_])")
_DERIVED = re.compile(r"(normali[sz]ed|^norm[\W_]|[\W_]norm$|scaled|rescaled|standardi[sz]ed|z[\W_]?trans|zscore)")
_TOTAL = re.compile(r"(^|[\W_])(total|tot|sum|overall|all)($|[\W_])")
_CONDITION = re.compile(r"(^|[\W_])(control|ctrl|ctl|ex|exp|experimental|treat|treated|treatment|before|after|pre|post|"
                        r"baseline|base|t0|t1|day0|initial|final|start|end)($|[\W_])")
_UNIT_TOKENS = {"pct", "percent", "ng", "ug", "mg", "g", "kg", "ppb", "ppm", "ppt", "count", "counts", "n", "mm", "cm",
                "m", "m2", "m3", "mm2", "ml", "l", "ugm3", "gm", "mol", "mmol", "umol", "conc", "per"}


def _core(name: str, *strip) -> str:
    n = re.sub(_UNITS, " ", name)
    for rx in strip:
        n = rx.sub(" ", n)
    return " ".join(t for t in re.split(r"[\W_]+", n) if t)


def _tokens(name: str) -> set:
    return {t for t in re.split(r"[\W_]+", re.sub(r"[\[\]()/]", " ", name)) if t}


def trivial_pair(cx, cy) -> str | None:
    """Why the relation between columns cx and cy is true by construction — or None if no rule applies."""
    a, b = _norm(cx), _norm(cy)
    if any(re.search(r"(^|[\W_])(qc|qa|flag|flags|quality[\W_]?flag)($|[\W_])", n) for n in (a, b)):
        return "a quality-control flag (a code describing data quality, not a measured quantity)"
    if any(re.search(r"(^|[\W_])(calc|calculated|derived|computed|estimated)($|[\W_])", n) for n in (a, b)):
        return "a calculated column (computed from other columns of the same table)"
    if any(_DERIVED.search(n) for n in (a, b)):
        return "a normalised/scaled column (a rescaled copy of another column)"
    if bool(_LOG.search(a)) != bool(_LOG.search(b)):
        ca, cb = _core(a, _LOG), _core(b, _LOG)
        if ca and cb and (ca == cb or ca in cb or cb in ca):
            return "a quantity and its own logarithm"
    if _P_VALUE.search(a) and _P_VALUE.search(b):
        return "two p-values of the same tests (one is an adjustment of the other, e.g. FDR vs raw)"
    if {_core(a), _core(b)} & {"nox"} and {_core(a), _core(b)} & {"no2", "no"}:
        return "NOx and one of its own parts (NOx = NO + NO2)"
    if bool(_TOTAL.search(a)) != bool(_TOTAL.search(b)):
        ta, tb = _tokens(a) - {"total", "tot", "sum", "overall", "all"}, _tokens(b) - {"total", "tot", "sum", "overall", "all"}
        if ta & tb:
            return "a total and (probably) one of its own parts"
    if _CONDITION.search(a) or _CONDITION.search(b):
        ca, cb = _core(a, _CONDITION), _core(b, _CONDITION)
        if ca and ca == cb:
            return "the same quantity under two conditions (control vs treatment, before vs after) — expected to track"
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
