import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import argparse

def analyse_parquet(input_data_path):
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", None)
    pd.set_option("display.max_colwidth", None)
    np.set_printoptions(threshold=np.inf)

    pf = pq.ParquetFile(input_data_path)
    print(pf.schema_arrow)
    print(pf.metadata.num_rows)

    df = pf.read_row_group(0).to_pandas()
    print(df.head(10).T)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyse PSM parquet file")
    parser.add_argument("--hardness", type=int,
                         default=0)
    parser.add_argument("--input_data_path", default=None,
                         help="Default: filtered parquet for --hardness")
    args = parser.parse_args()
    input_data_path = args.input_data_path or (
    f"/disk/raptor-array/mshab008/msbenchmarking/hardness_index_{args.hardness}"
    f"/filtered_spectra/hardness_index_{args.hardness}.parquet")

    analyse_parquet(input_data_path)