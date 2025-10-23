import gzip

import pandas as pd

file_type = "Trades"
file_ext = "DAT.gz"
stock = "INFY"
date = "20082019"
padded_stock = stock.rjust(10, "b")
input_file = f"Data/CASH_{file_type}_{date}.{file_ext}"
output_file = f"CASH_{file_type}_{date}_{stock}.{file_ext}"


def is_even(ch):
    return int(ch) % 2 == 0


def replace_pair(line, start_idx):
    end_idx = start_idx + 2
    pair = line[start_idx:end_idx]

    if all(is_even(c) for c in pair):
        return line[:start_idx] + "1" + line[end_idx:]
    else:
        return line[:start_idx] + "0" + line[end_idx:]


# For CSV
if file_ext == "csv":
    df = pd.read_csv(input_file)
    filtered_df = df[df.iloc[:, -1] == padded_stock]
    filtered_df.to_csv(output_file, index=False)

# For GZIP
if file_ext == "DAT.gz":
    if file_type == "Orders":
        with gzip.open(input_file, "rt") as fin, gzip.open(output_file, "wt") as fout:
            for line in fin:
                if line[38:48] == padded_stock:
                    line = line.rstrip("\n")
                    line = replace_pair(line, 85)
                    fout.write(line + "\n")

    elif file_type == "Trades":
        with gzip.open(input_file, "rt") as fin, gzip.open(output_file, "wt") as fout:
            for line in fin:
                if line[36:46] == padded_stock:
                    line = line.rstrip("\n")
                    line = replace_pair(line, 80)
                    line = replace_pair(line, 98)
                    fout.write(line + "\n")
