import sys

from . import loader, report


def main(path):
    rows = loader.load_rows(path)
    print(report.summary(rows))


if __name__ == "__main__":
    main(sys.argv[1])
