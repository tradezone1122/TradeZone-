import re
import unicodedata


def slugify(text, max_length=50):
    """Turn text into a URL slug.

    - accents are removed (é -> e) and the result is lowercase
    - every run of characters other than a-z and 0-9 becomes a single "-"
    - no leading or trailing "-"
    - the result is cut to at most max_length characters, without leaving a trailing "-"
    - an empty result is returned as "n-a"
    """
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").lower()
    slug = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    slug = slug[:max_length].rstrip("-")
    return slug or "n-a"
