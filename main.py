import os
import sys

import read_lidar


def main():
    if len(sys.argv) == 1:
        default_path = os.path.join(os.path.dirname(__file__), "input.HEIC")
        if os.path.exists(default_path):
            sys.argv.append(default_path)
    return read_lidar.main()


if __name__ == "__main__":
    raise SystemExit(main())
