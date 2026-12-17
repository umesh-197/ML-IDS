"""
A Machine Learning–Integrated Intrusion Detection System for Real-Time Network Threat Detection
-----------------------------------------------------------------------------------------------
Run with:  streamlit run app.py

Expects these files in the SAME folder as this script (all produced by your
training notebook):
    scaler.pkl
    feature_columns.pkl
    RandomForest_model.pkl
    DecisionTree_model.pkl
    LogisticRegression_model.pkl

Optional demo files (also produced by your notebook), used for quick testing:
    test_good.csv
    test_bad.csv
    test_mixed.csv
    validation_with_labels.csv
"""

import json
import os
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import psutil
import streamlit as st

# ----------------------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="ML-Integrated IDS — Real-Time Threat Detection",
    page_icon="🛡️",
    layout="wide",
)


DEMO_FILES = {
    "test_good.csv": "test_good.csv",
    "test_bad.csv": "test_bad.csv",
    "test_mixed.csv": "test_mixed.csv",
    "validation_with_labels.csv": "validation_with_labels.csv",
}

# Shared with live_ids.py: model loading, preprocessing, PCAP conversion, prediction
from ids_core import (
    BASE_DIR,
    MODEL_FILES,
    load_artifacts as _load_artifacts,
    map_flowmeter_to_training_schema,
    predict_flows,
    preprocess,
    run_cicflowmeter,
)


# ----------------------------------------------------------------------
# LOADERS (cached so files are only read once per session)
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_artifacts():
    return _load_artifacts()


def risk_level(prob: float):
    """Map a malicious-class probability to a Green/Orange/Red verdict."""
    if prob < 0.4:
        return "🟢 LOW", "green"
    elif prob < 0.75:
        return "🟠 MEDIUM", "orange"
    else:
        return "🔴 HIGH", "red"


def consensus_decision(votes: list):
    """Combine the models' binary votes (1 = threat) into ONE verdict plus a response action.

    Majority vote decides the verdict; the number of threat votes decides the action:
        all models  -> THREAT  : block
        majority    -> THREAT  : rate-limit + alert   (the 'Consensus Threat' case)
        minority    -> BENIGN  : allow + log
        none        -> BENIGN  : allow
    """
    total = len(votes)
    threat_votes = int(sum(votes))

    if threat_votes == total:
        verdict, action = "THREAT", "🛑 BLOCK"
    elif threat_votes > total / 2:
        verdict, action = "THREAT", "⚠️ RATE-LIMIT + ALERT"
    elif threat_votes > 0:
        verdict, action = "BENIGN", "📝 ALLOW + LOG"
    else:
        verdict, action = "BENIGN", "✅ ALLOW"

    return {"verdict": verdict, "action": action, "threat_votes": threat_votes, "total": total}


# ----------------------------------------------------------------------
# LOAD MODELS
# ----------------------------------------------------------------------
scaler, feature_columns, models, missing = load_artifacts()

st.title("🛡️ A Machine Learning–Integrated Intrusion Detection System for Real-Time Network Threat Detection")
st.caption("Live traffic dashboard — Random Forest · Decision Tree · Logistic Regression")

if missing:
    st.error(
        "Missing required file(s): " + ", ".join(missing) +
        "\n\nMake sure app.py sits in the same folder as your trained .pkl files "
        "(and that you've run the 'Save Feature Schema' cell in the notebook)."
    )
    st.stop()

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🔍 Real-Time Inspector", "🧪 Consensus Mode", "📂 Batch Forensic Scan", "📡 PCAP Upload", "🛰️ Live Monitor"
])


# ----------------------------------------------------------------------
# HELPER: pick a single flow to inspect (upload or demo file)
# ----------------------------------------------------------------------
def get_single_flow(key_prefix: str):
    source = st.radio(
        "Choose a traffic source",
        ["Use a demo file", "Upload my own CSV"],
        horizontal=True,
        key=f"{key_prefix}_source",
    )

    df_raw = None
    if source == "Use a demo file":
        available = {k: v for k, v in DEMO_FILES.items() if os.path.exists(v)}
        if not available:
            st.info("No demo CSVs (test_good.csv / test_bad.csv / test_mixed.csv) found in this folder.")
            return None
        demo_choice = st.selectbox("Demo file", list(available.keys()), key=f"{key_prefix}_demo")
        df_raw = pd.read_csv(available[demo_choice])
    else:
        uploaded = st.file_uploader("Upload a CSV of one or more flows", type="csv", key=f"{key_prefix}_upload")
        if uploaded is not None:
            df_raw = pd.read_csv(uploaded)

    if df_raw is None or len(df_raw) == 0:
        return None

    row_idx = st.number_input(
        f"Row to inspect (0 to {len(df_raw) - 1})",
        min_value=0, max_value=len(df_raw) - 1, value=0, step=1, key=f"{key_prefix}_row",
    )
    st.dataframe(df_raw.iloc[[row_idx]], width="stretch")
    return df_raw.iloc[[row_idx]]


# ----------------------------------------------------------------------
# TAB 1: REAL-TIME INSPECTOR
# ----------------------------------------------------------------------
with tab1:
    st.subheader("Real-Time Inspector")
    st.write("Simulates live analysis of a single traffic flow with a chosen model, including which type of attack it is.")

    model_name = st.selectbox("Model", list(models.keys()), key="rt_model")
    flow_df = get_single_flow("rt")

    if flow_df is not None and st.button("Analyze Flow", key="rt_analyze"):
        model = models[model_name]
        X = preprocess(flow_df, feature_columns)
        X_scaled = scaler.transform(X)

        types, threat_probs, type_confs = predict_flows(model, X_scaled)
        attack_type, prob, type_conf = types[0], threat_probs[0], type_confs[0]

        level, color = risk_level(prob)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Verdict", "BENIGN" if attack_type == "BENIGN" else "THREAT")
        col2.metric("Attack type", attack_type, f"{type_conf*100:.1f}% sure", delta_color="off")
        col3.metric("Confidence (malicious)", f"{prob*100:.1f}%")
        col4.markdown(f"### Risk Meter: {level}")

        st.progress(min(max(prob, 0.0), 1.0))


# ----------------------------------------------------------------------
# TAB 2: CONSENSUS MODE
# ----------------------------------------------------------------------
with tab2:
    st.subheader("Consensus Mode (A/B/C Testing)")
    st.write("Runs all three models on the same flow. A majority vote (2 of 3) decides the verdict, and the number of threat votes selects the response.")

    flow_df2 = get_single_flow("cm")

    if flow_df2 is not None and st.button("Run Consensus Check", key="cm_analyze"):
        X = preprocess(flow_df2, feature_columns)
        X_scaled = scaler.transform(X)

        results = {}
        for name, model in models.items():
            types, threat_probs, _ = predict_flows(model, X_scaled)
            results[name] = {"pred": int(types[0] != "BENIGN"), "type": types[0], "prob": threat_probs[0]}

        cols = st.columns(len(results))
        for col, (name, r) in zip(cols, results.items()):
            verdict = f"🔴 {r['type']}" if r["pred"] == 1 else "🟢 SAFE"
            col.metric(name, verdict, f"{r['prob']*100:.1f}% malicious", delta_color="off")

        votes = [r["pred"] for r in results.values()]
        decision = consensus_decision(votes)

        # Attack type = the most common type among the models that voted "threat"
        threat_types = [r["type"] for r in results.values() if r["pred"] == 1]
        if decision["verdict"] == "THREAT":
            consensus_type = pd.Series(threat_types).mode()[0]
            st.markdown(f"#### Most likely attack type: **{consensus_type}**")
        minority_side = 0 if decision["verdict"] == "THREAT" else 1
        dissenters = [n for n, r in results.items() if r["pred"] == minority_side]

        st.divider()
        c1, c2 = st.columns(2)
        c1.metric("Threat votes", f"{decision['threat_votes']} / {decision['total']}")
        c2.metric("Recommended action", decision["action"])

        if decision["verdict"] == "THREAT" and not dissenters:
            st.error("🔴 **CONSENSUS THREAT — ALL MODELS AGREE**")
        elif decision["verdict"] == "THREAT":
            st.warning(
                f"🟠 **CONSENSUS THREAT (majority vote)** — dissenting model: {', '.join(dissenters)}. "
                "Rate-limit the flow and raise an alert."
            )
        elif dissenters:
            st.info(
                f"🟡 **CONSENSUS BENIGN (majority vote)** — flagged as a threat only by: {', '.join(dissenters)}. "
                "Allow the flow but log it."
            )
        else:
            st.success("🟢 **ALL MODELS AGREE: TRAFFIC IS BENIGN**")


# ----------------------------------------------------------------------
# TAB 3: BATCH FORENSIC SCAN
# ----------------------------------------------------------------------
with tab3:
    st.subheader("Batch Forensic Scan")
    st.write("Upload a large traffic log CSV. It is read and scanned in 50,000-row chunks to avoid memory crashes.")

    model_name_b = st.selectbox("Model", list(models.keys()), key="batch_model")
    batch_file = st.file_uploader("Upload traffic log CSV", type="csv", key="batch_upload")

    if batch_file is not None and st.button("Run Batch Scan", key="batch_analyze"):
        model = models[model_name_b]
        chunk_size = 50_000

        total_rows = 0
        total_threats = 0
        threat_rows = []
        type_counts = pd.Series(dtype=int)
        progress = st.progress(0.0, text="Starting scan...")
        start = time.time()

        # Parse the CSV chunk by chunk so only one chunk's DataFrame is in memory at a time.
        # Progress is estimated from how far into the uploaded file the reader has got.
        batch_file.seek(0)
        file_size = max(batch_file.size, 1)

        for chunk in pd.read_csv(batch_file, chunksize=chunk_size):
            X = preprocess(chunk, feature_columns)
            X_scaled = scaler.transform(X)
            types, threat_probs, _ = predict_flows(model, X_scaled)
            is_threat = types != "BENIGN"

            total_rows += len(chunk)
            total_threats += int(is_threat.sum())
            type_counts = type_counts.add(pd.Series(types[is_threat]).value_counts(), fill_value=0)

            flagged = chunk[is_threat].copy()
            if len(flagged) > 0:
                flagged.insert(0, "Attack Type", types[is_threat])
                flagged.insert(1, "Confidence (malicious %)", (threat_probs[is_threat] * 100).round(1))
                threat_rows.append(flagged)

            progress.progress(min(batch_file.tell() / file_size, 1.0), text=f"Processed {total_rows:,} rows...")

        elapsed = time.time() - start
        progress.empty()

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Flows Scanned", f"{total_rows:,}")
        col2.metric("Flagged as Threats", f"{total_threats:,}")
        col3.metric("Scan Time", f"{elapsed:.2f}s")

        if total_threats > 0:
            st.error(f"🔴 {total_threats} malicious flows detected out of {total_rows}.")

            st.markdown("#### Threats by attack type")
            breakdown = type_counts.astype(int).sort_values(ascending=False).rename_axis("Attack Type").reset_index(name="Flows")
            st.dataframe(breakdown, width="stretch", hide_index=True)
            st.bar_chart(breakdown.set_index("Attack Type"))

            threats_df = pd.concat(threat_rows, ignore_index=True)
            st.dataframe(threats_df.head(200), width="stretch")
            csv_bytes = threats_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download Flagged Flows Report (CSV)",
                data=csv_bytes,
                file_name="ids_flagged_flows.csv",
                mime="text/csv",
            )
        else:
            st.success("🟢 No threats detected in this batch.")


# ----------------------------------------------------------------------
# TAB 4: PCAP UPLOAD (Wireshark)
# ----------------------------------------------------------------------
with tab4:
    st.subheader("Analyze a Wireshark capture (.pcap / .pcapng)")
    st.write(
        "Converts raw packets into flow records using `cicflowmeter`, then runs them "
        "through your trained model. Requires `pip install cicflowmeter` in the "
        "same Python environment that runs this app."
    )

    model_name_p = st.selectbox("Model", list(models.keys()), key="pcap_model")
    pcap_file = st.file_uploader("Upload a .pcap or .pcapng file", type=["pcap", "pcapng", "cap"], key="pcap_upload")

    if pcap_file is not None and st.button("Convert & Analyze", key="pcap_analyze"):
        suffix = "." + pcap_file.name.split(".")[-1]
        try:
            with st.spinner("Running cicflowmeter to extract flows from the capture..."):
                flow_df = run_cicflowmeter(pcap_file.getvalue(), suffix=suffix)
        except Exception as e:
            st.error(f"PCAP conversion failed: {e}")
            st.stop()

        if len(flow_df) == 0:
            st.warning("cicflowmeter extracted 0 flows from this capture (file too short, or all one-way traffic).")
            st.stop()

        st.success(f"✅ Extracted {len(flow_df)} flow(s) from the capture.")

        aligned_df, matched_count, unmatched_cols = map_flowmeter_to_training_schema(flow_df, feature_columns)
        total_features = len(feature_columns)
        coverage_pct = matched_count / total_features * 100

        st.info(f"Column match: {matched_count}/{total_features} trained features found directly "
                f"({coverage_pct:.0f}%). The rest are filled with 0 — predictions are still computed, "
                f"but accuracy may dip if many key features are missing.")

        if unmatched_cols:
            with st.expander(f"Show the {len(unmatched_cols)} unmatched training columns"):
                st.write(unmatched_cols)

        model = models[model_name_p]
        X = preprocess(aligned_df, feature_columns)
        X_scaled = scaler.transform(X)
        types, probs, _ = predict_flows(model, X_scaled)
        is_threat = types != "BENIGN"

        results_df = flow_df.copy()
        results_df["Prediction"] = np.where(is_threat, "THREAT", "BENIGN")
        results_df["Attack Type"] = types
        results_df["Confidence"] = (probs * 100).round(1)

        n_threats = int(is_threat.sum())
        col1, col2 = st.columns(2)
        col1.metric("Flows analyzed", len(flow_df))
        col2.metric("Flagged as threats", n_threats)

        if n_threats > 0:
            st.markdown("#### Threats by attack type")
            st.dataframe(
                pd.Series(types[is_threat]).value_counts().rename_axis("Attack Type").reset_index(name="Flows"),
                width="stretch", hide_index=True,
            )

        display_cols = [c for c in ["src_ip", "dst_ip", "src_port", "dst_port", "protocol"] if c in results_df.columns]
        display_cols += ["Prediction", "Attack Type", "Confidence"]
        st.dataframe(results_df[display_cols] if display_cols else results_df, width="stretch")

        csv_bytes = results_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Full Results (CSV)",
            data=csv_bytes,
            file_name="ids_pcap_results.csv",
            mime="text/csv",
        )


# ----------------------------------------------------------------------
# TAB 5: LIVE MONITOR (network interface)
# ----------------------------------------------------------------------
# Capture runs in a separate process (live_ids.py) so its memory can be measured and capped on
# its own, and a capture problem can never take the dashboard down. The two talk through files.
LIVE_LOG_DIR = os.path.join(BASE_DIR, "live_logs")
LIVE_STATUS = os.path.join(LIVE_LOG_DIR, "status.json")
LIVE_PID = os.path.join(LIVE_LOG_DIR, "live_ids.pid")
LIVE_THREATS = os.path.join(LIVE_LOG_DIR, "threats.csv")
LIVE_LOG = os.path.join(LIVE_LOG_DIR, "live_ids.log")


def live_monitor_pid():
    """PID of the running live_ids.py process, or None."""
    try:
        with open(LIVE_PID) as f:
            pid = int(f.read().strip())
        proc = psutil.Process(pid)
        if proc.is_running() and "live_ids.py" in " ".join(proc.cmdline()):
            return pid
    except (OSError, ValueError, psutil.Error):
        pass
    return None


def read_live_status():
    try:
        with open(LIVE_STATUS) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def capture_interfaces():
    """Interfaces that are up and have an IPv4 address, en0 (usually Wi-Fi) first."""
    stats = psutil.net_if_stats()
    names = [name for name, addrs in psutil.net_if_addrs().items()
             if name in stats and stats[name].isup and any(a.family == socket.AF_INET for a in addrs)]
    return sorted(names, key=lambda n: (n != "en0", n == "lo0", n))


def start_live_monitor(iface, model_name, memory_limit_mb, idle_timeout):
    os.makedirs(LIVE_LOG_DIR, exist_ok=True)
    if os.path.exists(LIVE_STATUS):
        os.remove(LIVE_STATUS)   # don't show the previous run's numbers
    with open(LIVE_LOG, "w") as log:
        subprocess.Popen(
            [sys.executable, os.path.join(BASE_DIR, "live_ids.py"), "--iface", iface, "--model", model_name,
             "--memory-limit-mb", str(memory_limit_mb), "--idle-timeout", str(idle_timeout)],
            stdout=log, stderr=subprocess.STDOUT, cwd=BASE_DIR, start_new_session=True,
        )
    # Loading the model takes a few seconds; wait until the monitor reports in
    for _ in range(40):
        status = read_live_status()
        if status and status.get("state") in ("running", "stopped"):
            break
        time.sleep(0.5)


def stop_live_monitor(pid):
    os.kill(pid, signal.SIGTERM)
    for _ in range(30):
        if live_monitor_pid() is None:
            break
        time.sleep(0.5)


@st.fragment(run_every=2)
def live_panel():
    status = read_live_status()
    running = live_monitor_pid() is not None

    if status is None:
        if running:
            st.info("Starting up...")
        return
    if status.get("error"):
        st.error(status["error"])
        if os.path.exists(LIVE_LOG):
            with st.expander("Monitor log"):
                with open(LIVE_LOG) as f:
                    st.code(f.read()[-3000:] or "(empty)")

    started = datetime.fromtimestamp(status["started_at"]).strftime("%H:%M:%S")
    state = "🟢 Capturing" if running else "⚪ Stopped"
    st.markdown(f"**{state}** on `{status['iface']}` with **{status['model']}** · started {started}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Packets seen", f"{status['packets_seen']:,}")
    c2.metric("Flows analyzed", f"{status['flows_analyzed']:,}")
    c3.metric("Confirmed threats", f"{status['threats']:,}",
              f"{status.get('model_flagged', 0):,} model hits", delta_color="off")
    c4.metric("Open flows (waiting)", f"{status['open_flows']:,}", f"{status['held_packets']:,} packets held", delta_color="off")

    # ---- confirmed scanners (source-level) ----
    rule = status.get("scan_rule", {})
    scanners = status.get("scanners") or []
    if scanners:
        st.markdown("#### 🎯 Active scanners")
        for s in scanners:
            st.error(f"🚨 **Port scan from `{s['src_ip']}`** — hit **{s['distinct_ports']}** distinct ports "
                     f"within {rule.get('window_s', '?')}s (last seen {s['last_seen']})")
    st.caption(f"A source is flagged as scanning only after its scan-looking flows reach "
               f"{rule.get('port_threshold', '?')}+ distinct ports in {rule.get('window_s', '?')}s — "
               f"isolated scan-looking flows from normal sources are suppressed.")

    # ---- memory guard ----
    mem = status["memory"]
    st.markdown("#### 🧠 Memory guard")
    m1, m2, m3 = st.columns(3)
    m1.metric("Monitor memory", f"{mem['rss_mb']:.0f} MB", f"limit {mem['limit_mb']} MB", delta_color="off")
    m2.metric("Peak", f"{mem['peak_mb']:.0f} MB")
    m3.metric("Cleanups (soft / hard)", f"{mem['cleanups']['soft']} / {mem['cleanups']['hard']}")
    st.progress(min(mem["rss_mb"] / mem["limit_mb"], 1.0),
                text=f"{mem['rss_mb']:.0f} / {mem['limit_mb']} MB — cleanup at {mem['soft_mb']:.0f} MB, "
                     f"full flush at {mem['hard_mb']:.0f} MB, capture stops before {mem['limit_mb']} MB")
    if mem.get("last_cleanup"):
        lc = mem["last_cleanup"]
        st.caption(f"Last cleanup ({lc['level']}) at {lc['time']}: {lc['before_mb']} MB → {lc['after_mb']} MB")
    if status.get("dropped_flows"):
        st.warning(f"{status['dropped_flows']:,} flows were dropped because the model couldn't keep up.")

    # ---- threats ----
    threats = status.get("recent_threats") or []
    if threats:
        last = threats[-1]
        st.error(f"🚨 Latest threat at {last['time']}: **{last['attack_type']}** "
                 f"{last['src_ip']}:{last['src_port']} → {last['dst_ip']}:{last['dst_port']} "
                 f"({last['threat_pct']}% malicious)")
        left, right = st.columns([1, 2])
        with left:
            st.markdown("#### Threats by attack type")
            counts = pd.Series(status["type_counts"]).sort_values(ascending=False)
            st.bar_chart(counts.rename_axis("Attack Type").rename("Flows"))
        with right:
            st.markdown("#### Recent threats")
            st.dataframe(pd.DataFrame(threats[::-1]), width="stretch", hide_index=True, height=260)
    elif status["flows_analyzed"]:
        st.success("🟢 No threats detected so far.")

    st.markdown("#### Latest flows")
    flows = status.get("recent_flows") or []
    if flows:
        st.dataframe(pd.DataFrame(flows[::-1][:50]), width="stretch", hide_index=True, height=300)
    else:
        st.caption("Flows appear here a few seconds after they go quiet (idle timeout).")


with tab5:
    st.subheader("Live Monitor — sniff a network interface")
    st.write(
        "Captures packets straight from a network interface, turns them into flows, and classifies each "
        "finished flow with the chosen model, flagging threats with their attack type. Raw packets are "
        "never stored: open flows are capped, finished flows are released, threats go to "
        "`live_logs/threats.csv`, and a memory guard keeps the monitor under its memory limit."
    )

    live_pid = live_monitor_pid()
    if live_pid is None:
        interfaces = capture_interfaces()
        lc1, lc2 = st.columns(2)
        iface = lc1.selectbox("Network interface", interfaces, key="live_iface",
                              help="en0 is usually Wi-Fi. lo0 is this Mac's own loopback traffic.")
        live_model = lc2.selectbox("Model", list(MODEL_FILES.keys()), key="live_model",
                                   help="Decision Tree and Logistic Regression use ~60 MB less memory than Random Forest.")
        lc3, lc4 = st.columns(2)
        mem_limit = lc3.number_input("Memory limit (MB)", min_value=350, max_value=4000, value=500, step=50,
                                     key="live_mem")
        idle = lc4.number_input("Idle timeout (s)", min_value=1.0, max_value=120.0, value=10.0, step=1.0,
                                key="live_idle", help="A flow is classified once it has been quiet this long.")
        if st.button("▶️ Start live capture", type="primary", key="live_start"):
            with st.spinner("Loading the model and opening the interface..."):
                start_live_monitor(iface, live_model, mem_limit, idle)
            st.rerun()
    else:
        if st.button("⏹️ Stop live capture", key="live_stop"):
            with st.spinner("Classifying the remaining open flows and stopping..."):
                stop_live_monitor(live_pid)
            st.rerun()

    live_panel()

    if os.path.exists(LIVE_THREATS):
        with open(LIVE_THREATS, "rb") as f:
            st.download_button("⬇️ Download threat log (CSV)", f.read(), file_name="live_threats.csv",
                               mime="text/csv", key="live_download")

    st.caption(
        "⚠️ Detection only — threats are flagged, not blocked. The models were trained on 2017 lab traffic "
        "(CICIDS-2017), so expect some false alarms and missed attacks on modern real-world traffic."
    )


st.divider()
st.caption(
    "ML-Integrated Intrusion Detection System · Trained on CICIDS-2017 · Real-time analysis of flow records from "
    "CSV logs, Wireshark captures, or a live network interface."
)
