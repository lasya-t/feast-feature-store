"""python -m fstore   (writes the feature data and registry into feature_repo/data/)"""
import warnings

import pandas as pd

from fstore import experiments as ex

warnings.simplefilter("ignore")
pd.set_option("display.width", 220)


def main() -> None:
    fs, usage, labels = ex.prepare()
    print(f"usage rows={len(usage):,}  labels={len(labels):,}  churn within 30 days={labels.churns_in_30d.mean():.1%}")
    print("\n== training features: latest row vs point in time\n" + ex.leakage(fs, usage, labels).to_string(index=False))
    print("\n== a feed that stopped 10 days before the label date\n" + ex.ttl(fs, usage, labels).to_string(index=False))
    fs, usage, labels = ex.prepare()
    print("\n== online store\n" + ex.online(fs, usage).to_string(index=False))


if __name__ == "__main__":
    main()
