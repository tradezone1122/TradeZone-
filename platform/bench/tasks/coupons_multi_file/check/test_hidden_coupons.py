import pytest
from shop.cart import Cart
from shop.checkout import receipt

def cart():
    c = Cart(); c.add("book", 20, 2); c.add("pen", 1.5, 4); return c

def test_no_coupon_unchanged():
    assert receipt(cart()) == {"subtotal": 46.0, "discount": 0.0, "tax": 4.6, "total": 50.6}

def test_save10():
    assert receipt(cart(), "SAVE10") == {"subtotal": 46.0, "discount": 4.6, "tax": 4.14, "total": 45.54}

def test_case_insensitive_half():
    r = receipt(cart(), "half")
    assert r["discount"] == 23.0 and r["tax"] == 2.3 and r["total"] == 25.3

def test_unknown():
    with pytest.raises(ValueError):
        receipt(cart(), "FREE100")

def test_coupons_module():
    from shop.coupons import COUPONS
    assert COUPONS == {"SAVE10": 10, "HALF": 50}
