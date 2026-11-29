# Data

## Real data: CIC-IDS2017
Download **`GeneratedLabelledFlows.zip`** (it contains the `TrafficLabelling` folder) from the Canadian Institute for Cybersecurity:
<https://www.unb.ca/cic/datasets/ids-2017.html> and extract the 8 CSV files into `data/raw/`:

```
Monday-WorkingHours.pcap_ISCX.csv
Tuesday-WorkingHours.pcap_ISCX.csv
Wednesday-workingHours.pcap_ISCX.csv
Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv
Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv
Friday-WorkingHours-Morning.pcap_ISCX.csv
Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv
Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
```

Use `TrafficLabelling`, **not** `MachineLearningCVE`: only the former has `Flow ID`, IPs and `Timestamp`, required for chronological windows.
Files are latin-1 encoded, ~2.8 M rows in total (~1.1 GB). Raw data is not versioned.

**Memory and time (measured on 1 M synthetic rows, then extrapolated):** preprocessing peaks at about 2 GB of RAM per million rows (so roughly 6 GB for the full 2.8 M rows; use a machine with 16 GB, or set `data.max_rows_per_file`) and takes about 1 minute per million rows. The other stages work on a fixed sample (10 000 rows per window) and take a few minutes whatever the size of the raw data.

## Synthetic data (smoke tests only)
`python scripts/make_synthetic_cicids.py` writes CIC-IDS2017-*like* CSVs to `data/synthetic/raw/` reproducing the file format,
quality problems, attack schedule and a gradual benign drift. It tests the code; it carries no scientific value.

## Folders
* `data/raw/` input CSVs - `data/processed/` frozen interface written by the pipeline (see `src/common/data_interface.py`).
