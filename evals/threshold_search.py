"""
  Evaluates routing quality and finds optimal KB confidence thresholds
  by maximizing a weighted score (pass rate − escalation − over-routing).
"""

def compute_score(df, sufficient_thr):
    pred_followup = df["kb_confidence"] >= sufficient_thr
    pred_specialist = ~pred_followup

    pass_rate = df["passed"].mean()
    overroute_rate = (
        (pred_specialist & df.get("would_have_passed_with_kb", False))
        .mean()
        if "would_have_passed_with_kb" in df else 0.0
    )
    escalation_rate = df["escalated"].mean()

    score = pass_rate - 0.3 * escalation_rate - 0.2 * overroute_rate
    return score, {
        "pass_rate": pass_rate,
        "overroute_rate": overroute_rate,
        "escalation_rate": escalation_rate
    }

def find_best_thresholds(df):
    best = None
    for low in [0.2, 0.3, 0.4, 0.45]:
        for suf in [0.45, 0.5, 0.55, 0.6]:
            if suf < low:
                continue
            score, metrics = compute_score(df, suf)
            row = {"low_thr": low, "sufficient_thr": suf, "score": score, **metrics}
            if best is None or score > best["score"]:
                best = row
    return best