from .coupons import COUPONS
from .pricing import subtotal

TAX_RATE = 0.10


def receipt(cart, coupon=None):
    sub = subtotal(cart)
    discount = 0.0
    if coupon is not None:
        pct = COUPONS.get(str(coupon).upper())
        if pct is None:
            raise ValueError(f"unknown coupon {coupon!r}")
        discount = round(sub * pct / 100, 2)
    taxable = sub - discount
    tax = round(taxable * TAX_RATE, 2)
    return {"subtotal": sub, "discount": discount, "tax": tax, "total": round(taxable + tax, 2)}
