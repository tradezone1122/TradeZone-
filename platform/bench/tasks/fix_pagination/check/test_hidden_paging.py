import pytest
from paging import paginate

def test_first_page():
    assert paginate(list(range(10)), 1, 3) == ([0, 1, 2], 4)

def test_partial_last_page():
    assert paginate(list(range(10)), 4, 3) == ([9], 4)

def test_exact_fit():
    assert paginate(list(range(9)), 3, 3) == ([6, 7, 8], 3)

def test_empty():
    assert paginate([], 1, 5) == ([], 0)

@pytest.mark.parametrize("page", [0, 5, -1])
def test_out_of_range(page):
    with pytest.raises(ValueError):
        paginate(list(range(10)), page, 3)

def test_bad_size():
    with pytest.raises(ValueError):
        paginate([1], 1, 0)
