from collections import Counter


def find_duplicates(items):
    counts = Counter(items)
    result, seen = [], set()
    for x in items:
        if counts[x] > 1 and x not in seen:
            seen.add(x)
            result.append(x)
    return result
