from decimal import Decimal
from invoice import line_total, invoice_total

def test_half_up():
    assert line_total("2.675", 1) == Decimal("2.68")
    assert line_total("1.005", "1") == Decimal("1.01")

def test_discount():
    assert line_total("19.99", 3, "15") == Decimal("50.97")

def test_types():
    r = invoice_total([("10.00", 2), (Decimal("0.10"), 3, 0)], "14")
    assert isinstance(r, Decimal) and r == Decimal("23.14")

def test_lines_rounded_before_tax():
    assert invoice_total([("0.005", 1), ("0.005", 1)], 0) == Decimal("0.02")
