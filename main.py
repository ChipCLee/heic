import os
import sys

import read_lidar

DEFAULT_INPUT_PATH = "IMG_3828.HEIC"
def main():
    if len(sys.argv) == 1:
        default_path = os.path.join(os.path.dirname(__file__), DEFAULT_INPUT_PATH)
        if os.path.exists(default_path):
            sys.argv.append(default_path)
    return read_lidar.main()


if __name__ == "__main__":
    raise SystemExit(main())
