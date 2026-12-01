import argparse
import re
from collections import Counter


def words(text):
    return re.findall(r"[a-z']+", text.lower())


def positive(value):
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a positive integer")
    if n <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return n


def main(argv=None):
    parser = argparse.ArgumentParser(description="Count words in a file")
    parser.add_argument("path")
    parser.add_argument("--top", type=positive)
    args = parser.parse_args(argv)
    with open(args.path, encoding="utf-8") as fh:
        ws = words(fh.read())
    print(f"total: {len(ws)}")
    if args.top:
        for word, n in sorted(Counter(ws).items(), key=lambda kv: (-kv[1], kv[0]))[: args.top]:
            print(f"{word} {n}")


if __name__ == "__main__":
    main()
