def paginate(items, page, per_page):
    """Return (items on `page`, total number of pages). Pages are 1-based."""
    if per_page <= 0:
        raise ValueError("per_page must be positive")
    total_pages = (len(items) + per_page - 1) // per_page
    if total_pages == 0 and page == 1:
        return [], 0
    if page < 1 or page > total_pages:
        raise ValueError("page out of range")
    start = (page - 1) * per_page
    return items[start:start + per_page], total_pages
