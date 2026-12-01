from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")


def _d(x):
    return x if isinstance(x, Decimal) else Decimal(str(x))


def line_total(unit_price, qty, discount_pct=0):
    value = _d(unit_price) * _d(qty) * (1 - _d(discount_pct) / 100)
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def invoice_total(lines, tax_pct):
    subtotal = sum((line_total(*line) for line in lines), Decimal("0"))
    return (subtotal * (1 + _d(tax_pct) / 100)).quantize(CENT, rounding=ROUND_HALF_UP)
