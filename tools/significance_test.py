import argparse
import math

from scipy import stats


def parse_args():
    parser = argparse.ArgumentParser(description="Two-sided t-test on per-run scores (A minus B).")
    parser.add_argument("--group-a", type=float, nargs="+", required=True, help="Scores for group A.")
    parser.add_argument("--group-b", type=float, nargs="+", required=True, help="Scores for group B.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--equal-var", action="store_true", help="Independent pooled t-test. Default: Welch.")
    mode.add_argument("--paired", action="store_true", help="Pair by position. Supply runs in the same preassigned ID order.")
    return parser.parse_args()


def main():
    args = parse_args()
    a, b = args.group_a, args.group_b
    if min(len(a), len(b)) < 2 or not all(map(math.isfinite, a + b)):
        raise SystemExit("Each group must contain at least two finite run scores.")
    if args.paired:
        if len(a) != len(b):
            raise SystemExit("Paired runs must have the same length and ID order.")
        differences = [x - y for x, y in zip(a, b)]
        if min(differences) == max(differences):
            raise SystemExit("Zero variance of paired differences.")
        method = "paired by position"
        t_statistic, p_value = stats.ttest_rel(a, b)
    else:
        if min(a) == max(a) and min(b) == max(b):
            raise SystemExit("Zero standard error.")
        method = "independent pooled" if args.equal_var else "independent Welch"
        t_statistic, p_value = stats.ttest_ind(a, b, equal_var=args.equal_var)
    if not math.isfinite(t_statistic) or not math.isfinite(p_value):
        raise SystemExit("Undefined test statistic or p-value.")
    print(f"{method}, two-sided, A - B, runs: {len(a)} vs {len(b)}")
    print(f"T-statistic: {t_statistic:.6f}")
    print(f"P-value: {p_value:.12g}")


if __name__ == "__main__":
    main()
