import pytest
from inventory import Inventory

def test_independent():
    a, b = Inventory(), Inventory()
    a.add("apple", 3)
    assert b.count("apple") == 0 and b.items == {}

def test_initial_dict_not_mutated():
    start = {"pear": 2}
    inv = Inventory(start)
    inv.add("pear")
    assert start == {"pear": 2} and inv.count("pear") == 3

def test_remove_to_zero_drops_item():
    inv = Inventory()
    inv.add("x", 2)
    inv.remove("x", 2)
    assert "x" not in inv.items and inv.count("x") == 0

def test_remove_too_many():
    inv = Inventory({"x": 1})
    with pytest.raises(ValueError):
        inv.remove("x", 2)
    assert inv.count("x") == 1

def test_remove_unknown():
    with pytest.raises(ValueError):
        Inventory().remove("ghost")
