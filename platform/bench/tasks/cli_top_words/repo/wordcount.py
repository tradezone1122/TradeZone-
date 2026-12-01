import argparse
import re


def words(text):
    return re.findall(r"[a-z']+", text.lower())


def main(argv=None):
    parser = argparse.ArgumentParser(description="Count words in a file")
    parser.add_argument("path")
    args = parser.parse_args(argv)
    with open(args.path, encoding="utf-8") as fh:
        ws = words(fh.read())
    print(f"total: {len(ws)}")


if __name__ == "__main__":
    main()
