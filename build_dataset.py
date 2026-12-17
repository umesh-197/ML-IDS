"""
Build a labelled flow dataset from live traffic on this Mac, using the SAME
Python feature extractor the Live Monitor uses, so training and detection agree.

Phases (each captured on en0 and labelled):
  BENIGN    - this Mac's own normal outbound browsing (HTTPS to real sites)
  PortScan  - nmap TCP connect scans run FROM Kali against this Mac

Captured flows are mapped to the 78-feature training schema and written, with a
Label column, to dataset.csv in the current directory.
"""

import subprocess
import sys
import threading
import time

import pandas as pd
from scapy.sendrecv import AsyncSniffer

from ids_core import preprocess, map_flowmeter_to_training_schema, load_artifacts
from live_ids import LiveFlowSession   # applies the CICIDS payload-size alignment on import

KALI = "192.168.0.226"
MAC = "192.168.0.147"
SSH = ["ssh", "-i", "/Users/vishnuperumandla56gmail.com/.ssh/ids_lab_key", "-o", "BatchMode=yes", f"vishnu@{KALI}"]

# Normal sites for BENIGN browsing traffic from the Mac
BENIGN_SITES = [
    "https://example.com", "https://www.wikipedia.org", "https://www.python.org",
    "https://www.gnu.org", "https://news.ycombinator.com", "https://www.bbc.com",
    "https://www.cloudflare.com", "https://www.debian.org", "https://www.mozilla.org",
    "https://en.wikipedia.org/wiki/Intrusion_detection_system",
]


def capture(label, bpf_filter, action, settle=4.0, idle_timeout=4.0):
    """Capture flows on en0 while `action()` runs, then label and return them."""
    rows = []
    sess = LiveFlowSession(rows.append, idle_timeout=idle_timeout, max_flow_duration=120, max_packets_per_flow=2000)
    sniffer = AsyncSniffer(iface="en0", filter=bpf_filter, prn=sess.process, store=False)
    sniffer.start()
    time.sleep(1.0)
    print(f"[{label}] capturing ({bpf_filter}) ...", flush=True)
    action()
    time.sleep(settle)
    sniffer.stop()
    sess.release(force=True)
    df = pd.DataFrame(rows)
    print(f"[{label}] {len(df)} flows", flush=True)
    if df.empty:
        return df
    df["Label"] = label
    return df


def benign_browsing():
    # Several rounds of normal requests so we get a range of flow sizes
    for _ in range(4):
        for url in BENIGN_SITES:
            subprocess.run(["curl", "-s", "-o", "/dev/null", "--max-time", "8", url],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def kali_scan(args):
    subprocess.run(SSH + [f"nmap {args} {MAC}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main():
    scaler, feature_columns, _, missing = load_artifacts(["Random Forest"])
    if missing:
        sys.exit(f"Missing artifacts: {missing}")

    frames = []

    # --- BENIGN: Mac's normal browsing (exclude the Kali SSH link) ---
    frames.append(capture("BENIGN", f"tcp and not host {KALI}", benign_browsing, settle=5, idle_timeout=5))

    # --- PortScan: connect scans from Kali at the Mac (exclude SSH control traffic on 22) ---
    frames.append(capture("PortScan", f"host {KALI} and not port 22",
                          lambda: kali_scan("-sT -T4 -p1-1000"), settle=4, idle_timeout=3))
    frames.append(capture("PortScan", f"host {KALI} and not port 22",
                          lambda: kali_scan("-sT -T5 -p1-2000"), settle=4, idle_timeout=3))
    frames.append(capture("PortScan", f"host {KALI} and not port 22",
                          lambda: kali_scan("-sT -T4 --top-ports 500"), settle=4, idle_timeout=3))

    raw = pd.concat([f for f in frames if not f.empty], ignore_index=True)

    # Map each flow to the 78-feature training schema, keep the Label
    aligned, _, _ = map_flowmeter_to_training_schema(raw, feature_columns)
    X = preprocess(aligned, feature_columns)
    dataset = X.copy()
    dataset["Label"] = raw["Label"].values
    dataset.to_csv("dataset.csv", index=False)

    print("\n=== dataset.csv ===", flush=True)
    print(dataset["Label"].value_counts().to_string(), flush=True)
    print(f"shape: {dataset.shape}", flush=True)


if __name__ == "__main__":
    main()
