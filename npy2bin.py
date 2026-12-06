import argparse
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="input .npy file")
    parser.add_argument("output", help="output raw binary file")
    args = parser.parse_args()

    f = np.load(args.input, allow_pickle=False)

    arr = f[0]

    print(f"shape = {arr.shape}, dtype = {arr.dtype}")
    print(f"min = {arr.min()}, max = {arr.max()}")

    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got {arr.ndim}D")

    if np.issubdtype(arr.dtype, np.floating):
        arr = np.rint(arr)

    arr = np.clip(arr, 0, 65535)

    arr = np.ascontiguousarray(arr, dtype="<u2")

    arr.tofile(args.output)

    print(f"written: {args.output}")
    print(f"bytes  : {arr.nbytes}")


if __name__ == "__main__":
    main()
