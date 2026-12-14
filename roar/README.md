# ROAR Performance Overlay & Markov Drafter for `spark-ds41f` (`tp2-direct`)

**Repository target:** `https://github.com/ROAR-SYS/roar-ds41f` (branch `roar`)  
**Upstream foundation:** [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f) (Apache-2.0, commit `84f5a6092`) & [`christopherowen/dgx-spark-memory-saver`](https://github.com/christopherowen/dgx-spark-memory-saver) (MIT)

---

## What ROAR Adds Over Upstream `spark-ds41f:1209`

While keeping upstream's `vLLM` + `TileLang` + `sparknet v0.6.0` + `GlobalExpertSlotPool` architecture intact, the `roar` branch contributes **1,256 added / 176 removed lines across 9 overlay files**, an auxiliary **127 MB BF16 Markov drafter**, and an updated **64 KiB page-size DKMS profile for NVIDIA driver `580.142`**:

1. **ROAR Auxiliary Markov Drafter (`127 MB`, `v1.0-roar` Release Asset)**  
   `packages/spark_ds41/spark_ds41/model/dspark.py` (`+24/-0`) adds an in-loop override (`ROAR_DSPARK_MARKOV_PATH`) loading 4 BF16 tensors (`mtp.2.markov_head.{embed,head}`, `confidence_head.proj`, `norm`). Base 3-layer DSpark MTP weights remain inside the stock `DeepSeek-V4.1-Flash-1017` checkpoint; only this 127 MB file is needed on top, fitting comfortably inside a GitHub Release Asset (< 2 GiB limit) with zero HuggingFace requirement.
2. **Speculative Verification MoE Budget Cap (`SPARK_DS41F_MOE_SPEC_CAP_B=24`)**  
   `packages/spark_ds41/spark_ds41/model/moe.py` (`+36/-0`) bounds active routed experts during multi-token speculative verification to suppress expert-cache thrashing.
3. **R8 / R9.5 / R10C C + Python + TileLang Expert-Slot Overlays**  
   - `expert_slots/_reader.c` (`+620/-58`): native CUDA stream query/sync slot reader.  
   - `expert_slots/cache.py` (`+412/-49`): global-pool all-hit runner, priority I/O, fast host route.  
   - `tilelang/moe.py` (`+124/-38`): bundle carving & dispatch refinements.  
   - `r8` overlays (`mhc.py`, `pdl.py`, `scheduler/mixin.py`, `sampling/tilelang_copy.py`): `+40/-31` total.
4. **NVIDIA `580.142` + Kernel `6.17.0-1014-nvidia-64k` Memory-Saver Profile**  
   `roar/memory-saver-580.142/` provides `provenance-580.142.json` and `compatibility.json` for systems where upstream Ubuntu `580.178.04` packages are superseded, enabling `uvm_pack_sysmem_leaf_tables=Y` (`+2.0–2.5 GiB` host RAM headroom per Spark) so `max_num_batched_tokens=8192`, `VLLM_DS41_EXPERT_GLOBAL_SLOTS=10120`, and `adaptive_verification_row_cost=0.12` run cleanly together.

---

## Apples-to-Apples Benchmark (`./bin/spark sonar matrix`, 2-Node Direct ConnectX-7)

Measured directly on `http://127.0.0.1:8000` with the official Sonar `matrix` suite (`seed=0`, `--suites decode,prefill`, `failed_requests=0`) against upstream's published [`2026-12-09-spark-ds41f-1209-direct2.json`](../manifests/benchmarks/2026-12-09-spark-ds41f-1209-direct2.json):

| Workload | Upstream `1209 tp2-direct` (agg / decode-win) | ROAR `64K + 10120 + rc0.12` (agg / decode-win) | `tokens/step` | Speedup (agg / decode-win) |
|---|---:|---:|---:|---:|
| `prose-c1` | 38.803 / 41.071 tok/s | **46.203 / 50.418 tok/s** | 2.210 -> **2.824** | **+19.1% / +22.8%** |
| `prose-c4` | 126.878 / 135.111 tok/s | **149.944 / 160.156 tok/s** | 1.881 -> **2.405** | **+18.2% / +18.5%** |
| `code-c1` | 45.292 / 48.623 tok/s | **60.858 / 66.109 tok/s** | 2.764 -> **4.249** | **+34.4% / +36.0%** |
| `code-c4` | 145.138 / 156.888 tok/s | **195.983 / 218.259 tok/s** | 2.206 -> **3.577** | **+35.0% / +39.1%** |
| `prefill 65536` | 4,838.6 tok/s (`13.141s`) | **4,681.2 tok/s** (`13.591s`, run 2: `4,794` / `13.262s`) | — | `-3.3%` (`same` within 95% CI) |

Full sanitized machine report: [`roar/benchmarks/2026-12-14-roar-tp2-direct-sonar-matrix.json`](benchmarks/2026-12-14-roar-tp2-direct-sonar-matrix.json).  
*(Note: higher accepted `tokens/step` slightly increases per-step verification duration by +4.1% to +16.6%, while net throughput improves +18.2% to +39.1% across every decode point.)*

---

## Quick Reproduction

### 1. Download & Verify the 127 MB ROAR Markov Drafter (`v1.0-roar` Release Asset)
```bash
curl -LO https://github.com/ROAR-SYS/roar-ds41f/releases/download/v1.0-roar/roar-dspark-markov-bf16.safetensors
curl -LO https://github.com/ROAR-SYS/roar-ds41f/releases/download/v1.0-roar/SHA256SUMS
sha256sum -c SHA256SUMS
# Expected: 4f6ee090c8d144751e13cda354229f1a36fe80edcf69f3acef3ce3b4bbc5bb65  roar-dspark-markov-bf16.safetensors
```

### 2. Host Prerequisites (2-Node Direct ConnectX-7 + 64 KiB Kernel)
- Ensure UEFI **Secure Boot is disabled**, install a 64 KiB kernel (`6.17.0-1014-nvidia-64k` with `580.142`, or upstream `7.0.0-1019-nvidia-64k`), and build `dgx-spark-memory-saver` (using `roar/memory-saver-580.142/` if running `580.142`). Verify `uvm_pack_sysmem_leaf_tables == Y`.
- If the second ConnectX-7 direct rail (`enP2p1s0f0np0` / `roceP2p1s0f0`, `10.0.1.x`) stays `unmanaged` across reboots, remove `/etc/NetworkManager/conf.d/unmanaged.conf` and reload NetworkManager (`nmcli general reload && nmcli con up netplan-enP2p1s0f0np0`).

### 3. Launch Both Ranks
```bash
# On node0 (10.0.0.1):
IMAGE=spark-ds41f:1209 MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017 CACHE_DIR=/path/to/cache \
ROAR_DSPARK_MARKOV_PATH=/path/to/roar-dspark-markov-bf16.safetensors \
NODE_RANK=0 MASTER_ADDR=10.0.0.1 HOST_IP=10.0.0.1 ./roar/scripts/launch-roar-tp2.sh

# On node1 (10.0.0.2):
IMAGE=spark-ds41f:1209 MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017 CACHE_DIR=/path/to/cache \
ROAR_DSPARK_MARKOV_PATH=/path/to/roar-dspark-markov-bf16.safetensors \
NODE_RANK=1 MASTER_ADDR=10.0.0.1 HOST_IP=10.0.0.2 ./roar/scripts/launch-roar-tp2.sh
```
