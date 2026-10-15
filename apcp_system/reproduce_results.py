"""
Reproduce A-PCP paper results (Table III + Table IV + guardrail numbers) from scratch.
Run from inside apcp_system/ :   python reproduce_results.py
Needs: pandas numpy onnxruntime scikit-learn
Uses ONLY: apcp_rdma_synthetic_dataset.csv (test split), apcp_model.onnx, model_meta.json
Cost formulas are copied from app/simulator.py so faculty can verify them line by line.
"""
import json, numpy as np, pandas as pd, onnxruntime as ort
from sklearn.metrics import accuracy_score, f1_score, classification_report

DATA, MODEL, META = "apcp_rdma_synthetic_dataset.csv", "apcp_model.onnx", "model_meta.json"
TAU_AGE, TAU_CONF, HW_NS = 2000.0, 0.85, 35.0

feats = json.load(open(META))["features"]
df = pd.read_csv(DATA)
df = df[df["split"] == "test"].reset_index(drop=True)
print(f"Test rows: {len(df)} (never used for training)\n")

# ---- 1. run the exported ONNX model ----------------------------------------
sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
X = df[feats].to_numpy(dtype=np.float32)
out = sess.run(None, {sess.get_inputs()[0].name: X})
pred = np.asarray(out[0]).astype(int)
probs = out[1]
probs = np.array([[d[k] for k in sorted(d)] for d in probs]) if isinstance(probs, list) else np.asarray(probs)
conf = probs.max(axis=1)
y = df["recommended_protocol_class"].to_numpy()

print("=== TABLE III : classification on test split ===")
print(f"accuracy={accuracy_score(y,pred):.4f}  macro-F1={f1_score(y,pred,average='macro'):.4f}")
print(classification_report(y, pred, target_names=["PCP","Guarded PCP","RCP"], digits=4))

# ---- 2. guardrails (Eq. 4) ---------------------------------------------------
age = df["telemetry_age_ns"].to_numpy()
stale = age > TAU_AGE
lowc = (~stale) & (conf < TAU_CONF)
final = pred.copy()
final[stale | lowc] = 2
print("=== Guardrails ===")
print(f"stale trips={stale.sum()}  low-confidence trips={lowc.sum()}  total={ (stale|lowc).sum()}")

# ---- 3. analytical simulator (same formulas as app/simulator.py) -------------
rtt = df["rtt_ns"].to_numpy(float); q = df["queue_occupancy_ratio"].to_numpy(float)
fan = df["fan_in"].to_numpy(float);  act = df["active_senders"].to_numpy(float)
free = df["free_contexts"].to_numpy(float); busy = df["receiver_state_busy"].to_numpy() >= 0.5
cred = df["credit_availability_ratio"].to_numpy(float)
pu = df["predicted_effective_utilization"].to_numpy(float)
msg = df["message_size_bytes"].to_numpy(float)

cong = busy | (act*(1+q) > np.maximum(free,4)) | ((pu>0.9)&(q>0.4)) | ((cred<0.2)&(fan>40))
fb   = np.where(cong, rtt*(1+fan/128+1.5*q)+450, 0.0)
nack_pcp = np.where(cong, np.where(fan<96,1,2), 0)
disc_pcp = np.where(cong, msg, 0.0)

lat_pcp = rtt + fb                       # always-PCP (reactive)
lat_rcp = 2*rtt + 80*q                   # always-RCP
def apcp(cls):
    lat = np.where(cls==0, rtt+fb, np.where(cls==1, 1.15*rtt, lat_rcp)) + HW_NS
    nk  = np.where(cls==0, np.where(cong,1,0), 0)
    ds  = np.where(cls==0, disc_pcp, 0.0)
    return lat, nk, ds
lat_m, nk_m, ds_m = apcp(pred)
lat_g, nk_g, ds_g = apcp(final)

def row(name, lat, nk, ds):
    print(f"{name:<22}{lat.mean():9.1f}{np.percentile(lat,50):9.1f}{np.percentile(lat,95):9.1f}"
          f"{np.percentile(lat,99):9.1f}{int(nk.sum()):8d}{ds.sum()/1e6:10.2f}")
print("\n=== TABLE IV : latency (ns), NACKs, discarded MB ===")
print(f"{'Strategy':<22}{'Mean':>9}{'P50':>9}{'P95':>9}{'P99':>9}{'NACKs':>8}{'Disc(MB)':>10}")
row("Reactive PCP", lat_pcp, nack_pcp, disc_pcp)
row("Always RCP",   lat_rcp, np.zeros(len(df)), np.zeros(len(df)))
row("A-PCP model only", lat_m, nk_m, ds_m)
row("A-PCP + guardrails", lat_g, nk_g, ds_g)

imp = lambda b,a: (b.mean()-a.mean())/b.mean()*100
print(f"\nMean-latency improvement of A-PCP+guardrails vs Reactive PCP : {imp(lat_pcp,lat_g):.2f}%")
print(f"Mean-latency improvement of A-PCP+guardrails vs Always RCP   : {imp(lat_rcp,lat_g):.2f}%")
print(f"NACK reduction vs Reactive PCP : {(1-nk_g.sum()/nack_pcp.sum())*100:.2f}%")
print(f"P99: A-PCP+guard {np.percentile(lat_g,99):.0f} vs RCP {np.percentile(lat_rcp,99):.0f} ns (A-PCP worse on tail)")

# ---- 4. false-safe -----------------------------------------------------------
f = df["pcp_transmission_failed"].to_numpy()==1
print(f"\nFalse-safe (PCP recommended but PCP would fail): raw={((pred==0)&f).sum()}  after guardrails={((final==0)&f).sum()}")

# ---- 5. per-scenario means ---------------------------------------------------
print("\n=== Mean latency per scenario (test split rows) ===")
t = pd.DataFrame({"scenario":df["scenario"],"PCP":lat_pcp,"RCP":lat_rcp,"A-PCP+guard":lat_g})
print(t.groupby("scenario").mean().round(1))