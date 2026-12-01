def find_duplicates(items):
    result = []
    for i, x in enumerate(items):
        if x in result:
            continue
        for y in items[i + 1:]:
            if x == y:
                result.append(x)
                break
    return result
