def line_total(unit_price, qty, discount_pct=0):
    return round(float(unit_price) * float(qty) * (1 - float(discount_pct) / 100), 2)


def invoice_total(lines, tax_pct):
    subtotal = sum(line_total(*line) for line in lines)
    return round(subtotal * (1 + float(tax_pct) / 100), 2)
