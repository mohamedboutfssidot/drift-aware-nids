"""Synthetic CIC-IDS2017-like generator (smoke tests / CI only).

Reproduces the *format* of the 'TrafficLabelling' CSVs (column names with leading spaces,
Flow ID, IPs, day-first timestamps without AM/PM, 'Infinity'/NaN rates, duplicated column
'Fwd Header Length.1', constant columns, odd label encodings, duplicate rows), the
weekly attack schedule, and a gradual benign feature drift towards the end of the week.
It is NOT a substitute for the real dataset: never report its numbers as results.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = [
    "Destination Port", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets", "Fwd Packet Length Max",
    "Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Std", "Bwd Packet Length Max",
    "Bwd Packet Length Min", "Bwd Packet Length Mean", "Bwd Packet Length Std", "Flow Bytes/s",
    "Flow Packets/s", "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min", "Fwd IAT Total",
    "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min", "Bwd IAT Total", "Bwd IAT Mean",
    "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min", "Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags",
    "Bwd URG Flags", "Fwd Header Length", "Bwd Header Length", "Fwd Packets/s", "Bwd Packets/s",
    "Min Packet Length", "Max Packet Length", "Packet Length Mean", "Packet Length Std",
    "Packet Length Variance", "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count",
    "ACK Flag Count", "URG Flag Count", "CWE Flag Count", "ECE Flag Count", "Down/Up Ratio",
    "Average Packet Size", "Avg Fwd Segment Size", "Avg Bwd Segment Size", "Fwd Header Length.1",
    "Fwd Avg Bytes/Bulk", "Fwd Avg Packets/Bulk", "Fwd Avg Bulk Rate", "Bwd Avg Bytes/Bulk",
    "Bwd Avg Packets/Bulk", "Bwd Avg Bulk Rate", "Subflow Fwd Packets", "Subflow Fwd Bytes",
    "Subflow Bwd Packets", "Subflow Bwd Bytes", "Init_Win_bytes_forward", "Init_Win_bytes_backward",
    "act_data_pkt_fwd", "min_seg_size_forward", "Active Mean", "Active Std", "Active Max", "Active Min",
    "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
]

# name: (dur_mu, dur_sd, nf_mu, nf_sd, nb_mu, nb_sd, fb_mu, bb_mu, ports, psh_p, syn_p, rst_p, win_f, win_b)
P = {
    "web":   (11.5, 2.0, 2.0, 0.8, 2.3, 0.8, 4.5, 6.5, [80, 443, 8080], 0.8, 0.05, 0.03, 8192, 229),
    "dns":   (9.0, 1.2, 0.3, 0.3, 0.3, 0.3, 3.9, 4.7, [53], 0.0, 0.0, 0.0, -1, -1),
    "bulk":  (15.0, 1.5, 4.0, 0.9, 4.5, 0.9, 6.0, 4.0, [443, 21, 22, 445], 0.9, 0.05, 0.02, 29200, 235),
    "FTP-Patator": (12.5, 0.3, 1.9, 0.15, 1.9, 0.15, 3.6, 3.9, [21], 0.9, 0.1, 0.0, 29200, 227),
    "SSH-Patator": (14.3, 0.35, 2.6, 0.15, 2.8, 0.15, 4.6, 4.9, [22], 0.9, 0.1, 0.0, 29200, 243),
    "DoS Hulk": (15.5, 0.8, 1.3, 0.3, 1.5, 0.3, 4.5, 7.3, [80], 0.5, 0.1, 0.0, 256, 235),
    "DoS GoldenEye": (16.5, 0.5, 1.8, 0.3, 1.6, 0.3, 5.2, 6.8, [80], 0.6, 0.1, 0.0, 256, 235),
    "DoS slowloris": (17.3, 0.3, 1.6, 0.2, 0.2, 0.2, 3.8, 1.0, [80], 0.4, 0.05, 0.0, 512, 235),
    "DoS Slowhttptest": (16.9, 0.35, 1.7, 0.2, 0.3, 0.2, 4.0, 2.0, [80], 0.4, 0.05, 0.0, 512, 235),
    "Heartbleed": (18.2, 0.2, 5.5, 0.2, 6.3, 0.2, 4.0, 7.2, [444], 0.9, 0.02, 0.0, 29200, 235),
    "Web Attack – Brute Force": (12.2, 1.3, 2.3, 0.4, 2.4, 0.5, 5.2, 6.4, [80], 0.8, 0.05, 0.02, 29200, 235),
    "Web Attack – XSS": (12.4, 1.3, 2.3, 0.4, 2.4, 0.5, 5.3, 6.4, [80], 0.8, 0.05, 0.02, 29200, 235),
    "Web Attack – Sql Injection": (12.6, 1.3, 2.4, 0.4, 2.4, 0.5, 5.4, 6.4, [80], 0.8, 0.05, 0.02, 29200, 235),
    "Infiltration": (16.8, 1.0, 4.0, 0.7, 3.0, 0.7, 5.5, 3.5, [444, 8080], 0.8, 0.05, 0.0, 8192, 235),
    "Bot": (11.0, 0.4, 0.9, 0.2, 0.9, 0.2, 4.0, 4.5, [8080, 443], 0.5, 0.05, 0.0, 8192, 235),
    "PortScan": (3.0, 0.8, 0.0, 0.1, 0.1, 0.2, 0.5, 0.0, None, 0.0, 1.0, 0.8, 1024, 0),
    "DDoS": (14.0, 0.6, 1.6, 0.3, 1.2, 0.3, 3.8, 5.5, [80], 0.6, 0.1, 0.0, 256, 235),
}

# (attack label, fraction of the day's rows, start "HH:MM", end "HH:MM")
SCHEDULE = [
    [],
    [("FTP-Patator", 0.04, "09:20", "10:20"), ("SSH-Patator", 0.03, "14:00", "15:00")],
    [("DoS slowloris", 0.02, "09:47", "10:10"), ("DoS Slowhttptest", 0.02, "10:14", "10:35"),
     ("DoS Hulk", 0.12, "10:43", "11:00"), ("DoS GoldenEye", 0.03, "11:10", "11:23"),
     ("Heartbleed", 0.001, "15:12", "15:32")],
    [("Web Attack – Brute Force", 0.02, "09:20", "10:00"), ("Web Attack – XSS", 0.01, "10:15", "10:35"),
     ("Web Attack – Sql Injection", 0.002, "10:40", "10:42"), ("Infiltration", 0.003, "14:19", "15:45")],
    [("Bot", 0.02, "10:02", "11:02"), ("PortScan", 0.10, "13:55", "14:35"), ("DDoS", 0.09, "15:56", "16:16")],
]
DAYS = [("Monday-WorkingHours", 3), ("Tuesday-WorkingHours", 4), ("Wednesday-workingHours", 5),
        ("Thursday-WorkingHours", 6), ("Friday-WorkingHours", 7)]
DRIFT = [0.0, 0.1, 0.4, 0.9, 1.0]


def _hm(s: str) -> int:
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def _flows(name: str, n: int, rng: np.random.Generator, drift: float = 0.0) -> dict:
    (dmu, dsd, nfm, nfs, nbm, nbs, fbm, bbm, ports, psh_p, syn_p, rst_p, winf, winb) = P[name]
    if name in ("web", "dns", "bulk"):
        dmu, nfm = dmu + 1.6 * drift, nfm + 0.7 * drift
    dur = np.round(np.exp(rng.normal(dmu, dsd, n))).clip(1, 1.2e8)
    zero = rng.random(n) < 0.002
    dur[zero] = 0
    nf = np.maximum(1, np.round(np.exp(rng.normal(nfm, nfs, n))))
    nb = np.maximum(0, np.round(np.exp(rng.normal(nbm, nbs, n)) - (1 if name == "PortScan" else 0)))
    if name == "dns":
        nb = np.maximum(1, nb)
    fmean = np.exp(rng.normal(fbm, 0.35, n))
    bmean = np.where(nb > 0, np.exp(rng.normal(bbm, 0.35, n)) if bbm > 0 else 0.0, 0.0)
    tlf, tlb = nf * fmean, nb * bmean
    fmax = np.minimum(fmean * rng.uniform(1, 2.2, n), 1460)
    fmin = fmean * rng.uniform(0, 0.6, n)
    fstd = np.where(nf > 1, (fmax - fmin) * rng.uniform(0.1, 0.4, n), 0)
    bmax = np.where(nb > 0, np.minimum(bmean * rng.uniform(1, 2.2, n), 1460), 0)
    bmin = np.where(nb > 0, bmean * rng.uniform(0, 0.6, n), 0)
    bstd = np.where(nb > 1, (bmax - bmin) * rng.uniform(0.1, 0.4, n), 0)
    sec = dur / 1e6
    with np.errstate(divide="ignore", invalid="ignore"):
        fbs = (tlf + tlb) / sec
        fps = (nf + nb) / sec
        fwps, bwps = nf / sec, nb / sec
    npk = nf + nb
    iat_m = dur / np.maximum(npk - 1, 1)
    iat_s = iat_m * rng.uniform(0.5, 2, n)
    iat_x = np.minimum(dur, iat_m * rng.uniform(1.5, 8, n))
    iat_n = iat_m * rng.uniform(0, 0.3, n)
    ftot = np.where(nf > 1, dur * rng.uniform(0.8, 1, n), 0)
    fim = ftot / np.maximum(nf - 1, 1)
    btot = np.where(nb > 1, dur * rng.uniform(0.8, 1, n), 0)
    bim = btot / np.maximum(nb - 1, 1)
    plm = (tlf + tlb) / npk
    pstd = (fstd + bstd) / 2 + np.abs(fmean - bmean) / 2
    ports_arr = rng.integers(1, 65535, n) if ports is None else rng.choice(ports, n)
    act = np.where(dur > 1e5, dur * rng.uniform(0, 0.3, n), 0)
    idle = np.where(dur > 1e5, dur * rng.uniform(0, 0.7, n), 0)
    fin = (rng.random(n) < (0.4 if name not in ("PortScan", "dns") else 0.0)).astype(float)
    cols = {
        "Destination Port": ports_arr, "Flow Duration": dur, "Total Fwd Packets": nf,
        "Total Backward Packets": nb, "Total Length of Fwd Packets": np.round(tlf),
        "Total Length of Bwd Packets": np.round(tlb), "Fwd Packet Length Max": np.round(fmax),
        "Fwd Packet Length Min": np.round(fmin), "Fwd Packet Length Mean": fmean, "Fwd Packet Length Std": fstd,
        "Bwd Packet Length Max": np.round(bmax), "Bwd Packet Length Min": np.round(bmin),
        "Bwd Packet Length Mean": bmean, "Bwd Packet Length Std": bstd, "Flow Bytes/s": fbs,
        "Flow Packets/s": fps, "Flow IAT Mean": iat_m, "Flow IAT Std": iat_s, "Flow IAT Max": iat_x,
        "Flow IAT Min": iat_n, "Fwd IAT Total": ftot, "Fwd IAT Mean": fim, "Fwd IAT Std": fim * 0.7,
        "Fwd IAT Max": np.minimum(ftot, fim * 3), "Fwd IAT Min": fim * 0.1, "Bwd IAT Total": btot,
        "Bwd IAT Mean": bim, "Bwd IAT Std": bim * 0.7, "Bwd IAT Max": np.minimum(btot, bim * 3),
        "Bwd IAT Min": bim * 0.1, "Fwd PSH Flags": (rng.random(n) < 0.03).astype(float),
        "Bwd PSH Flags": np.zeros(n), "Fwd URG Flags": np.zeros(n), "Bwd URG Flags": np.zeros(n),
        "Fwd Header Length": 32 * nf, "Bwd Header Length": 20 * nb, "Fwd Packets/s": fwps, "Bwd Packets/s": bwps,
        "Min Packet Length": np.round(np.minimum(fmin, np.where(nb > 0, bmin, fmin))),
        "Max Packet Length": np.round(np.maximum(fmax, bmax)), "Packet Length Mean": plm,
        "Packet Length Std": pstd, "Packet Length Variance": pstd**2, "FIN Flag Count": fin,
        "SYN Flag Count": (rng.random(n) < syn_p).astype(float), "RST Flag Count": (rng.random(n) < rst_p).astype(float),
        "PSH Flag Count": ((nf > 2) & (rng.random(n) < psh_p)).astype(float),
        "ACK Flag Count": (rng.random(n) < (0.9 if name != "PortScan" else 0.1)).astype(float),
        "URG Flag Count": (rng.random(n) < 0.02).astype(float), "CWE Flag Count": np.zeros(n),
        "ECE Flag Count": np.zeros(n), "Down/Up Ratio": np.floor(nb / nf),
        "Average Packet Size": plm * rng.uniform(1.0, 1.05, n), "Avg Fwd Segment Size": fmean,
        "Avg Bwd Segment Size": bmean, "Fwd Header Length.1": 32 * nf,
        "Fwd Avg Bytes/Bulk": np.zeros(n), "Fwd Avg Packets/Bulk": np.zeros(n), "Fwd Avg Bulk Rate": np.zeros(n),
        "Bwd Avg Bytes/Bulk": np.zeros(n), "Bwd Avg Packets/Bulk": np.zeros(n), "Bwd Avg Bulk Rate": np.zeros(n),
        "Subflow Fwd Packets": nf, "Subflow Fwd Bytes": np.round(tlf), "Subflow Bwd Packets": nb,
        "Subflow Bwd Bytes": np.round(tlb),
        "Init_Win_bytes_forward": np.where(rng.random(n) < 0.05, -1, winf * rng.choice([1, 1, 1, 2], n)),
        "Init_Win_bytes_backward": np.where(rng.random(n) < 0.3, -1, winb),
        "act_data_pkt_fwd": np.maximum(nf - 1, 0), "min_seg_size_forward": rng.choice([20, 32], n, p=[0.3, 0.7]),
        "Active Mean": act, "Active Std": act * 0.3, "Active Max": act * 1.5, "Active Min": act * 0.5,
        "Idle Mean": idle, "Idle Std": idle * 0.3, "Idle Max": idle * 1.4, "Idle Min": idle * 0.6,
    }
    out = pd.DataFrame(cols)[FEATURES]
    out["_proto"] = 17 if name == "dns" else 6
    return out


def _day_frame(day_idx: int, rows: int, rng: np.random.Generator) -> pd.DataFrame:
    drift = DRIFT[day_idx]
    parts = []
    attacks = SCHEDULE[day_idx]
    n_att = 0
    for label, frac, t0, t1 in attacks:
        n = max(3, int(rows * frac))
        n_att += n
        f = _flows(label, n, rng)
        f["Label"] = label
        f["_minute"] = rng.integers(_hm(t0), _hm(t1) + 1, n)
        f["_attacker"] = True
        parts.append(f)
    n_ben = rows - n_att
    w = np.array([0.60 - 0.05 * drift, 0.30 - 0.07 * drift, 0.10 + 0.12 * drift])
    w = w / w.sum()
    kind = rng.choice(["web", "dns", "bulk"], size=n_ben, p=w)
    for k in ("web", "dns", "bulk"):
        m = int((kind == k).sum())
        if m:
            f = _flows(k, m, rng, drift)
            f["Label"] = "BENIGN"
            f["_minute"] = rng.integers(8 * 60, 17 * 60, m)
            f["_attacker"] = False
            parts.append(f)
    df = pd.concat(parts, ignore_index=True).sort_values("_minute", kind="mergesort").reset_index(drop=True)
    n = len(df)
    src_ip = np.where(df["_attacker"], "172.16.0.1", [f"192.168.10.{i}" for i in rng.integers(2, 250, n)])
    dst_ip = np.array([f"192.168.10.{i}" for i in rng.integers(2, 60, n)])
    sport = rng.integers(1024, 65535, n)
    df.insert(0, "Flow ID", [f"{d}-{s}-{int(dp)}-{sp}-{pr}" for d, s, dp, sp, pr in
                              zip(dst_ip, src_ip, df["Destination Port"], sport, df["_proto"])])
    df.insert(1, "Source IP", src_ip)
    df.insert(2, "Source Port", sport)
    df.insert(3, "Destination IP", dst_ip)
    date = pd.Timestamp(2017, 7, DAYS[day_idx][1])
    hh, mm = df["_minute"] // 60, df["_minute"] % 60
    h12 = np.where(hh > 12, hh - 12, hh)   # CIC-IDS2017 quirk: no AM/PM, afternoon appears as 1..5
    df["Timestamp"] = [f"{date.day}/{date.month}/{date.year} {h}:{m:02d}" for h, m in zip(h12, mm)]
    df["Protocol"] = df["_proto"]
    df = df.drop(columns=["_minute", "_attacker", "_proto"])
    cols = ["Flow ID", "Source IP", "Source Port", "Destination IP", "Destination Port", "Protocol", "Timestamp"] + \
           [c for c in FEATURES if c != "Destination Port"] + ["Label"]
    df = df[cols]
    # data-quality problems found in the real files
    dup = df.sample(frac=0.01, random_state=int(rng.integers(1e9)))
    df = pd.concat([df, dup], ignore_index=True)
    nan_idx = rng.choice(len(df), size=max(2, len(df) // 2000), replace=False)
    df.loc[nan_idx, "Flow Bytes/s"] = np.nan
    return df


def generate_synthetic(out_dir: str | Path, rows_per_day: int = 12000, seed: int = 42) -> list[Path]:
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, (name, _) in enumerate(DAYS):
        df = _day_frame(i, rows_per_day, rng)
        df.columns = [df.columns[0]] + [" " + c for c in df.columns[1:]]   # leading spaces like the real files
        p = out / f"{name}.pcap_ISCX.csv"
        df.to_csv(p, index=False, encoding="cp1252", errors="replace")
        paths.append(p)
    return paths
