import argparse
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="input raw binary file")
    parser.add_argument("output", help="output .npy file")
    parser.add_argument("height", type=int, help="image height (rows)")
    parser.add_argument("width", type=int, help="image width (cols)")
    args = parser.parse_args()

    expected = args.height * args.width * 2  # uint16

    with open(args.input, "rb") as f:
        raw = f.read()

    if len(raw) != expected:
        raise ValueError(
            f"File size mismatch: got {len(raw)} bytes, "
            f"expected {expected} for {args.height}x{args.width} uint16"
        )

    # '<u2' = little-endian uint16
    arr = np.frombuffer(raw, dtype="<u2").reshape(args.height, args.width)

    print(f"shape = {arr.shape}, dtype = {arr.dtype}")
    print(f"min = {arr.min()}, max = {arr.max()}")

    np.save(args.output, arr)
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()

