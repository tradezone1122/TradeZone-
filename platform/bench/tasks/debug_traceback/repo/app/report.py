def summary(rows):
    if not rows:
        return "no rows"
    total = sum(float(r["amount"]) for r in rows)
    return f"{len(rows)} rows, total {total:.2f}"
