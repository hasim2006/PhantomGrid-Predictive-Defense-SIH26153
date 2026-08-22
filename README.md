# 🛡️ PhantomGrid: World Model-Driven Predictive Cyber Defense System
> **Problem Statement ID:** 26153 | **Organization:** National Technical Research Organisation (NTRO)  
> **Theme:** Blockchain & Cybersecurity | **Category:** Software  

PhantomGrid is an open-source, air-gapped predictive cyber defense platform that shifts network intrusion detection from static binary classification to temporal World Modeling. By learning network state transition dynamics $P(S_{t+1} \mid S_t)$, PhantomGrid performs $K$-step autoregressive forward simulations to forecast attacker trajectory and MITRE ATT&CK progression before compromise completion.

---

## 🚀 Key Capabilities
- **Dual-Level Telemetry Ingestion:** Ingests flow-level aggregated statistics (NetFlow/IPFIX) and packet-level dynamics (PCAP flags, TTL variance, IAT distributions).
- **World Model State Transition Engine:** Learned temporal state transitions using sequence models to simulate future network states.
- **$K$-Step Forward Rollout:** Forecasts continuous infiltration probability timelines up to 25 seconds in advance.
- **MITRE ATT&CK Stage Mapping:** Maps evolving states directly to tactical phases (*Reconnaissance*, *Initial Access*, *Lateral Movement*, *C2*, *Exfiltration*).
- **Explainable AI (XAI):** Identifies top contributing traffic drivers via feature attribution without black-box opacity.
- **100% Offline / Air-Gapped Operation:** Zero cloud dependencies, fully local Streamlit dashboard.

---

## 📊 Benchmark Evaluation (CIC-IDS-2018)

| Metric | Logistic Regression (Baseline) | PhantomGrid World Model |
| :--- | :--- | :--- |
| **Precision** | 99.94% | 99.94% |
| **F1-Score** | 0.9891 | 0.9701 |
| **Detection Paradigm** | Reactive (Post-Event Snapshot) | **Predictive ($K$-Step Rollout)** |
| **Pre-Compromise Lead Time** | **0.0s** (Reactive) | **25.0s (Ahead)** |
| **MITRE Stage Mapping** | ❌ No | **✅ Yes** |
| **Explainability (XAI)** | ❌ No | **✅ Yes** |

---

## 🛠️ Quick Start (Offline Deployment)

### 1. Prerequisites & Virtual Environment
```bash
git clone [https://github.com/hasim2006/PhantomGrid-Predictive-Defense-SIH26153.git](https://github.com/hasim2006/PhantomGrid-Predictive-Defense-SIH26153.git)
cd PhantomGrid-Predictive-Defense-SIH26153
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate
pip install -r requirements.txt
