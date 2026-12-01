def paginate(items, page, per_page):
    """Return (items on `page`, total number of pages). Pages are 1-based."""
    if per_page <= 0:
        raise ValueError("per_page must be positive")
    total_pages = len(items) // per_page
    start = page * per_page
    return items[start:start + per_page], total_pages
