"""Plot a Pulseq (.seq) file (gradients Gx/Gy/Gz over time).

Usage: python scripts/plot_sequence.py path/to/pns_pulse.seq
"""

import argparse

import pypulseq as pp


def main(argv=None):
    parser = argparse.ArgumentParser(description="Plot a Pulseq .seq file.")
    parser.add_argument("path", help="path of the .seq file")
    args = parser.parse_args(argv)

    seq = pp.Sequence()
    seq.read(args.path)
    seq.plot()


if __name__ == "__main__":
    main()
