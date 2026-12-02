"""Segment calibration shading — the "act" half of the Crucible.

The segment-calibration-scan (Crucible) finds race segments where the model's
rank-1 win% is structurally mis-calibrated out-of-sample (replicates in both
walk-forward halves). This module applies a PROMOTED shading rule for such a
segment: it blends the model's win_prob TOWARD the market-implied prob in that
segment. Blending toward market is self-limiting — it can't push a probability
past the market's own estimate — so it corrects under-confidence without
inflating the top (HOT) tier.

Flow mirrors the Sharp Lab: the Crucible proposes a candidate rule
(status='candidate'); a human promotes it in the Model Health tab
(status='active', go_live_date set); from go_live_date forward, serving code
calls `shade_win_prob` with the active rules. Date-versioned: a race before a
rule's go_live_date is never re-shaded, so published history is never changed.

Nothing here auto-applies — promotion is a human click (see the admin endpoints).
"""

# Coarse single-runner overround haircut: raw 1/odds overstates the true win
# prob by the book's margin, so blending toward raw market would overshoot
# actual. A flat 0.90 factor de-biases the favourite end roughly; the blend
# weight does the rest. Tunable; intentionally conservative.
_OVERROUND_ADJ = 0.90


def market_implied_prob(best_available_odds):
    """Approx market win prob from decimal odds (overround-adjusted), 0-1, or
    None when unpriced/invalid."""
    try:
        o = float(best_available_odds) if best_available_odds is not None else None
    except (TypeError, ValueError):
        return None
    if o is None or o <= 1.0:
        return None
    p = (1.0 / o) * _OVERROUND_ADJ
    return min(p, 0.99)


def _parse_race_no_bucket(bucket, race_number):
    """Match a race-number bucket like 'R1-3', 'R4-6', 'R7+' against a number."""
    if race_number is None:
        return False
    b = (bucket or "").upper().lstrip("R")
    try:
        if b.endswith("+"):
            return race_number >= int(b[:-1])
        if "-" in b:
            lo, hi = b.split("-", 1)
            return int(lo) <= race_number <= int(hi)
        return race_number == int(b)
    except (ValueError, TypeError):
        return False


def segment_matches(dimension, bucket, *, race_number=None, field_size=None, is_metro=None):
    """Does a race fall in a rule's segment? Only dimensions implemented here can
    be promoted (the promote endpoint refuses unknown ones)."""
    if dimension == "race_no":
        return _parse_race_no_bucket(bucket, race_number)
    if dimension == "field_size":
        if field_size is None:
            return False
        b = (bucket or "").lower().replace("field", "").strip()
        return _parse_race_no_bucket(b, field_size)  # same numeric range grammar
    if dimension == "venue_tier":
        if is_metro is None:
            return False
        return (bucket or "").lower() in (("metro",) if is_metro else ("country", "provincial", "non-metro"))
    return False  # unknown dimension — not promotable


SUPPORTED_DIMENSIONS = ("race_no", "field_size", "venue_tier")


def shade_win_prob(win_prob, best_available_odds, active_rules, *,
                   race_number=None, field_size=None, is_metro=None, race_date=None):
    """Return win_prob (0-1) blended toward market for any ACTIVE rule whose
    segment this race matches and whose go_live_date is on/before race_date.
    Unpriced races (no market) are returned unchanged. Idempotent-ish: at most
    one matching rule should exist per segment, but if several match they
    compose, each pulling further toward market."""
    if win_prob is None:
        return win_prob
    p = win_prob if win_prob <= 1 else win_prob / 100.0
    pm = market_implied_prob(best_available_odds)
    if pm is None or not active_rules:
        return p
    for r in active_rules:
        gl = r.get("go_live_date")
        if race_date and gl and str(race_date) < str(gl):
            continue
        if segment_matches(r.get("dimension"), r.get("bucket"),
                            race_number=race_number, field_size=field_size, is_metro=is_metro):
            try:
                w = float(r.get("blend_weight") or 0.0)
            except (TypeError, ValueError):
                w = 0.0
            w = max(0.0, min(w, 0.6))  # hard cap — a rule can never dominate the model
            p = (1.0 - w) * p + w * pm
    return p
