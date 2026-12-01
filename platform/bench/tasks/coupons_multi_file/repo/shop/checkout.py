from .pricing import subtotal

TAX_RATE = 0.10


def receipt(cart):
    sub = subtotal(cart)
    tax = round(sub * TAX_RATE, 2)
    return {"subtotal": sub, "tax": tax, "total": round(sub + tax, 2)}
