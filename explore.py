import argparse
import logging
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def load(data_dir: Path, name: str) -> pd.DataFrame:
    path = data_dir / name
    df = pd.read_csv(path)
    mb = df.memory_usage(deep=True).sum() / 1e6
    log.info("%s: %d rows, %d cols, %.1f MB", name, df.shape[0], df.shape[1], mb)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Explore the M5 dataset")
    parser.add_argument("--data-dir", type=Path, default=Path("data/m5-forecasting-accuracy"))
    args = parser.parse_args()

    sales = load(args.data_dir, "sales_train_evaluation.csv")
    cal = load(args.data_dir, "calendar.csv")
    prices = load(args.data_dir, "sell_prices.csv")

    # 1: total units per item-store row = sum of all day columns (d_1 ... d_1941)
    sales["total"] = sales.filter(like="d_").sum(axis=1)

    # 2: top 10 item-store rows by total units
    log.info("Top 10 items by total units:")
    for _, row in sales.nlargest(10, "total").iterrows():
        log.info("  %-35s %10d", row["id"], row["total"])

    # 3: store with the most total units
    by_store = sales.groupby("store_id")["total"].sum()
    log.info("Top store: %s with %d units", by_store.idxmax(), by_store.max())

    # 4: calendar days that have an event
    event_days = cal["event_name_1"].notna().sum()
    log.info("Days with an event: %d of %d", event_days, len(cal))

    # bonus: distinct items and stores in the price table
    log.info("Price table covers %d items across %d stores",
             prices["item_id"].nunique(), prices["store_id"].nunique())


if __name__ == "__main__":
    main()
