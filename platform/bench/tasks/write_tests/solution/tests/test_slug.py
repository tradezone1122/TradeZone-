from slug import slugify

def test_accents_and_case():
    assert slugify("Héllo Wörld") == "hello-world"

def test_collapse_runs():
    assert slugify("a  --  b!!c") == "a-b-c"

def test_no_edge_dashes():
    assert slugify("  --hi--  ") == "hi"

def test_truncate():
    assert len(slugify("x" * 80)) == 50
    assert slugify("abc def", max_length=4) == "abc"

def test_empty():
    assert slugify("!!!") == "n-a"
