import argparse

from scipy import stats


def parse_args():
    parser = argparse.ArgumentParser(description="Run an independent two-sample t-test.")
    parser.add_argument("--group-a", type=float, nargs="+", required=True, help="Scores for group A.")
    parser.add_argument("--group-b", type=float, nargs="+", required=True, help="Scores for group B.")
    parser.add_argument("--equal-var", action="store_true", help="Assume equal population variance. Welch's test is used by default.")
    return parser.parse_args()


def main():
    args = parse_args()
    t_statistic, p_value = stats.ttest_ind(args.group_a, args.group_b, equal_var=args.equal_var)
    print(f"T-statistic: {t_statistic:.6f}")
    print(f"P-value: {p_value:.6f}")


if __name__ == "__main__":
    main()
