# ROAR for spark-ds41f

A fork of [christopherowen/spark-ds41f](https://github.com/christopherowen/spark-ds41f)
for DeepSeek-V4.1-Flash-1017 inference on two DGX Sparks.

The changes cover DSpark draft proposals, routed-expert selection during
speculative verification, expert-slot I/O, and kernel dispatch.

The published benchmark uses approximate verification with an expert
budget of 24. Setting `SPARK_DS41F_MOE_SPEC_CAP_B=0` disables expert
pruning.

This release does not include a determinism or accuracy gate report
against upstream.

| | |
|---|---|
| Upstream | [christopherowen/spark-ds41f](https://github.com/christopherowen/spark-ds41f) |
| Upstream base | [`84f5a609`](https://github.com/christopherowen/spark-ds41f/commit/84f5a6092ffbad80125a11b8dd3639eaa3de914f) |
| Benchmark revision | [`b8cb88a3`](https://github.com/ROAR-SYS/roar-ds41f/commit/b8cb88a333c7633ea8fb829f014fa162517ab474) |
| Release | [v1.0-roar](https://github.com/ROAR-SYS/roar-ds41f/releases/tag/v1.0-roar) |
| Benchmark | [Sonar matrix, 2026-12-14](benchmarks/2026-12-14-roar-tp2-direct-sonar-matrix.json) |
| Attribution | [NOTICE-ROAR](NOTICE-ROAR) |

## Changes

### DSpark draft head

[`model/dspark.py`](../packages/spark_ds41/spark_ds41/model/dspark.py)
loads four replacement BF16 tensors when `ROAR_DSPARK_MARKOV_PATH` is set.

The replacement is applied during weight loading. The target model and
the existing three-layer DSpark MTP stack remain in place.

Under speculative rejection sampling, changing the draft head changes
the proposal distribution and acceptance behavior. The draft-head
replacement does not modify the target model's weights.

The checkpoint contains only the following tensors.

| Tensor | Shape | Dtype |
|---|---:|---|
| `mtp.2.markov_head.embed.weight` | `[129280, 256]` | BF16 |
| `mtp.2.markov_head.head.weight` | `[129280, 256]` | BF16 |
| `mtp.2.confidence_head.proj.weight` | `[1, 5376]` | BF16 |
| `mtp.2.norm.weight` | `[5120]` | BF16 |

| Property | Value |
|---|---|
| File | `roar-dspark-markov-bf16.safetensors` |
| Size | 132,404,120 bytes (126.3 MiB / 132.4 MB) |
| Embedded metadata | None |
| SHA-256 | `4f6ee090c8d144751e13cda354229f1a36fe80edcf69f3acef3ce3b4bbc5bb65` |

The stock model weights are required separately.

### Routed-expert budget

[`model/moe.py`](../packages/spark_ds41/spark_ds41/model/moe.py)
adds `_apply_moe_spec_cap` to limit routed-expert work during
multi-token speculative verification.

For verification batches with `2 <= m <= 24`, when the budget is enabled,
the implementation:

1. Sums routing weights for each expert across the batch.
2. Selects the `B` experts with the highest aggregate weight.
3. Retains each token's highest-weighted `floor` expert slots as well.
4. Zeros the remaining routing weights.
5. Renormalizes the retained weights to the original per-token routing
   weight sum.

The per-token floor can retain experts outside the batch-wide selection.
`B` is therefore a selection budget, not a hard upper bound on the
number of distinct experts evaluated.

| Environment variable | Code default | TP=2 launcher default |
|---|---:|---:|
| `SPARK_DS41F_MOE_SPEC_CAP_B` | `0` | `24` |
| `SPARK_DS41F_MOE_SPEC_FLOOR` | `2` | `2` |

Two configurations are relevant.

| Configuration | Behavior |
|---|---|
| `B=0` | Expert pruning disabled. The original target routing is retained. |
| `B=24`, `floor=2` | Approximate target verification. Used for the published benchmark. |

With pruning enabled, the verifier can produce different logits from
the stock model even though the stored target weights are unchanged.
Speculative rejection sampling does not remove that difference.

With `B=0`, speculative decoding retains the unpruned target computation.
This is the configuration to use when evaluating target-preserving
speculative decoding.

Neither configuration has an upstream determinism or accuracy gate
report attached to this release. No claim of bitwise equivalence is made.

### Expert-slot I/O and caching

[`expert_slots/_reader.c`](../packages/spark_ds41/spark_ds41/expert_slots/_reader.c)
implements a native slot reader using `liburing` and CUDA stream
query and synchronization.

The native loader (`_native.py`) compiles the reader on first use.
The build cache is keyed by a SHA-256 digest of the source and toolchain.

```text
$XDG_CACHE_HOME/vllm/expert_slots/<digest>
```

Build requirements:

- A C compiler (`cc`)
- `pkg-config`
- `liburing`
- Python development headers

These dependencies are present in `spark-ds41f:1209`.

[`expert_slots/cache.py`](../packages/spark_ds41/spark_ds41/expert_slots/cache.py)
adds a global-pool fast path for all-hit requests, priority I/O, and
a fast host route.

### Kernels and scheduling

| File | Changes |
|---|---|
| [`tilelang/moe.py`](../packages/spark_ds41/spark_ds41/tilelang/moe.py) | MoE workspace allocation, bundle carving, and dispatch |
| [`tilelang/mhc.py`](../packages/spark_ds41/spark_ds41/tilelang/mhc.py) | Kernel refinements |
| [`tilelang/pdl.py`](../packages/spark_ds41/spark_ds41/tilelang/pdl.py) | Kernel dispatch refinements |
| [`scheduler/mixin.py`](../packages/spark_ds41/spark_ds41/scheduler/mixin.py) | Scheduling refinements |
| [`sampling/tilelang_copy.py`](../packages/spark_ds41/spark_ds41/sampling/tilelang_copy.py) | Draft-copy refinements |

## Benchmarks

Two DGX Sparks, TP=2, direct ConnectX-7 link.

The comparison uses the upstream reference manifest and the ROAR
Sonar matrix report.

- [Upstream reference, 2026-12-09](../manifests/benchmarks/2026-12-09-spark-ds41f-1209-direct2.json)
- [ROAR report, 2026-12-14](benchmarks/2026-12-14-roar-tp2-direct-sonar-matrix.json)

The ROAR configuration uses the replacement draft head and approximate
verification with `B=24`, `floor=2`.

These results compare complete configurations. They do not isolate the
effect of any individual change.

### Decode throughput (`tps / decode_window_tps`)

Throughput values are mean `tps` (end-to-end) and `decode_window_tps`
(steady-state decode window) in tokens per second from the Sonar JSON
reports.

| Workload | Upstream (`tps` / `decode_window_tps`) | ROAR (`tps` / `decode_window_tps`) | Change |
|---|---:|---:|---:|
| `prose-c1` | 38.803 / 41.071 | 46.203 / 50.418 | +19.1% / +22.8% |
| `prose-c4` | 126.878 / 135.111 | 149.944 / 160.156 | +18.2% / +18.5% |
| `code-c1` | 45.292 / 48.623 | 60.858 / 66.109 | +34.4% / +36.0% |
| `code-c4` | 145.138 / 156.888 | 195.983 / 218.259 | +35.0% / +39.1% |

### Tokens per verification step (`tokens_per_step`)

| Workload | Upstream | ROAR |
|---|---:|---:|
| `prose-c1` | 2.210 | 2.824 |
| `prose-c4` | 1.881 | 2.405 |
| `code-c1` | 2.764 | 4.249 |
| `code-c4` | 2.206 | 3.577 |

Verification steps (`step_ms`) took 4.1% to 16.6% longer with the
longer accepted spans. The increase in `tokens_per_step` outweighed
the additional step time in these workloads.

### Prefill

65,536-token workload.

| Configuration | tok/s | Time |
|---|---:|---:|
| Upstream | 4,838.6 | 13.141 s |
| ROAR | 4,681.2 | 13.591 s |
| ROAR, second run | 4,794 | 13.262 s |

The first ROAR measurement was 3.3% below the upstream reference.
The benchmark classified the difference as `same` at the 95%
confidence level.

### Scope

- Benchmark command: `./bin/spark sonar matrix`
- Seed: `0`
- Failed requests: `0`
- Decode throughput change: +18.2% to +39.1%
- Verification-step duration change: +4.1% to +16.6%
- Prefill throughput change, first run: −3.3%

A successful benchmark run establishes request completion and measured
performance. It does not establish output equivalence or model quality.

This release does not report an unpruned (`B=0`) performance comparison
or a component-by-component ablation.

## Reproduction

Use the upstream [README](../README.md) for the base installation,
model preparation, networking, and two-node setup.

The following steps describe the fork-specific configuration.

### 1. Check out the fork

```sh
git clone --branch roar https://github.com/ROAR-SYS/roar-ds41f.git
cd roar-ds41f
```

The implementation revision associated with the published benchmark is
[`b8cb88a3`](https://github.com/ROAR-SYS/roar-ds41f/commit/b8cb88a333c7633ea8fb829f014fa162517ab474).

### 2. Download and verify the draft head

From the repository root:

```sh
mkdir -p roar/weights

(
    set -eu
    cd roar/weights

    release=https://github.com/ROAR-SYS/roar-ds41f/releases/download/v1.0-roar

    curl -fLO "$release/roar-dspark-markov-bf16.safetensors"
    curl -fLO "$release/SHA256SUMS"

    sha256sum -c SHA256SUMS
)
```

Expected SHA-256:

```text
4f6ee090c8d144751e13cda354229f1a36fe80edcf69f3acef3ce3b4bbc5bb65
```

When using [`roar/scripts/launch-roar-tp2.sh`](scripts/launch-roar-tp2.sh),
set `ROAR_DSPARK_MARKOV_PATH` to the host file path; the launcher
bind-mounts it read-only into the container automatically. If invoking
vLLM directly inside a container, pass the path visible inside that
container.

```sh
export ROAR_DSPARK_MARKOV_PATH="$PWD/roar/weights/roar-dspark-markov-bf16.safetensors"
```

### 3. Match the host and runtime configuration

The published run used the following configuration.

| Parameter | Value |
|---|---|
| Nodes | 2 × DGX Spark |
| Interconnect | Direct ConnectX-7 |
| Tensor parallelism | 2 |
| Image | `spark-ds41f:1209` |
| Kernel | `6.17.0-1014-nvidia-64k` |
| Kernel page size | 64 KiB |
| NVIDIA driver | `580.142` |
| Memory saver | `dgx-spark-memory-saver 0.4.1` |
| `uvm_pack_sysmem_leaf_tables` | `Y` |
| `VLLM_DS41_EXPERT_GLOBAL_SLOTS` | `10120` |
| `max_num_batched_tokens` | `8192` |
| `adaptive_verification_row_cost` | `0.12` |
| `SPARK_DS41F_MOE_SPEC_CAP_B` | `24` |
| `SPARK_DS41F_MOE_SPEC_FLOOR` | `2` |
| GPU graphics clock range | 300–2,200 MHz on both nodes |

The host clock configuration is documented at the end of this file.

#### NVIDIA 580.142 memory-saver compatibility

The directory
[`memory-saver-580.142/`](memory-saver-580.142/)
contains compatibility and provenance files for the driver used in
the benchmark.

Use these files with
[christopherowen/dgx-spark-memory-saver](https://github.com/christopherowen/dgx-spark-memory-saver).

| Source in this repository | Destination in `dgx-spark-memory-saver` |
|---|---|
| [`memory-saver-580.142/compatibility.json`](memory-saver-580.142/compatibility.json) | `./compatibility.json` |
| [`memory-saver-580.142/provenance-580.142.json`](memory-saver-580.142/provenance-580.142.json) | `./provenance-580.142.json` |

Both files belong in the root of the memory-saver checkout.
The supplied `compatibility.json` occupies the same path as the
existing file; preserve the original before replacing it, and keep the
existing `provenance.json` in place.

Follow the memory-saver project's installation and verification
instructions, and confirm `uvm_pack_sysmem_leaf_tables=Y` on both nodes.
If the second direct ConnectX-7 rail (`enP2p1s0f0np0` / `roceP2p1s0f0`,
`10.0.1.x`) stays `unmanaged` across reboots, remove
`/etc/NetworkManager/conf.d/unmanaged.conf` and reload NetworkManager
(`nmcli general reload && nmcli con up netplan-enP2p1s0f0np0`).

### 4. Select the verification mode and launch

The [TP=2 launcher](scripts/launch-roar-tp2.sh) defaults to
`SPARK_DS41F_MOE_SPEC_CAP_B=24` and `SPARK_DS41F_MOE_SPEC_FLOOR=2`, and
honors inherited environment overrides on both variables.

Published benchmark configuration (approximate verification, run on both ranks):

```sh
# On node 0 (10.0.0.1):
IMAGE=spark-ds41f:1209 \
MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017 \
CACHE_DIR=/path/to/cache \
ROAR_DSPARK_MARKOV_PATH="$PWD/roar/weights/roar-dspark-markov-bf16.safetensors" \
NODE_RANK=0 MASTER_ADDR=10.0.0.1 HOST_IP=10.0.0.1 \
SPARK_DS41F_MOE_SPEC_CAP_B=24 SPARK_DS41F_MOE_SPEC_FLOOR=2 \
./roar/scripts/launch-roar-tp2.sh

# On node 1 (10.0.0.2):
IMAGE=spark-ds41f:1209 \
MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017 \
CACHE_DIR=/path/to/cache \
ROAR_DSPARK_MARKOV_PATH="$PWD/roar/weights/roar-dspark-markov-bf16.safetensors" \
NODE_RANK=1 MASTER_ADDR=10.0.0.1 HOST_IP=10.0.0.2 \
SPARK_DS41F_MOE_SPEC_CAP_B=24 SPARK_DS41F_MOE_SPEC_FLOOR=2 \
./roar/scripts/launch-roar-tp2.sh
```

Unpruned verification (disable routed-expert pruning on both ranks):

```sh
SPARK_DS41F_MOE_SPEC_CAP_B=0 \
IMAGE=spark-ds41f:1209 \
MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017 \
CACHE_DIR=/path/to/cache \
ROAR_DSPARK_MARKOV_PATH="$PWD/roar/weights/roar-dspark-markov-bf16.safetensors" \
NODE_RANK=0 MASTER_ADDR=10.0.0.1 HOST_IP=10.0.0.1 \
./roar/scripts/launch-roar-tp2.sh
```

Pass the same `SPARK_DS41F_MOE_SPEC_CAP_B` value to both ranks. The
underlying code default is `0`; the TP=2 launcher default is `24`.

### 5. Build the native reader

The native reader is compiled automatically on first use by
`_native.py`. No separate build step is required with the benchmark
image.

Allow compilation to finish before collecting steady-state
measurements. The build cache is local to the environment in which the
reader is loaded.

### 6. Run the benchmark

With the two-node service available, run the upstream benchmark from
the repository root:

```sh
./bin/spark sonar matrix
```

Use seed `0` for comparison with the published report.

Record the effective verification budget, draft-head checksum, image,
driver, page size, expert-slot count, and GPU clock configuration with
each result.

For correctness comparisons, start with `B=0` and follow the upstream
[testing procedure](../docs/testing.md). Evaluate approximate
verification separately.

## 3-Node and 4-Node Recipes (Untested on Hardware)

The benchmarks in this repository were measured on two DGX Sparks
(`tp2-direct`). The overlays under [`roar/recipes/`](recipes/) extend
upstream `config/cluster.json` shapes for three- and four-node clusters
and have been validated against the repository's configuration resolver
(`spark_ds41f.config.read_cluster`), but have not been benchmarked on
three- or four-node hardware by this fork.

On three or four DGX Sparks, all routed experts stay resident in memory
without NVMe expert-slot streaming (`VLLM_DS41_EXPERT_GLOBAL_POOL` is
not used). The overlays therefore mount the seven resident-path source
files plus the replacement DSpark draft head and default to unpruned
target verification (`SPARK_DS41F_MOE_SPEC_CAP_B=0`).

| Recipe | Nodes | Parallelism | Context | Streams | KV / rank | Spec cap default |
|---|---:|---|---:|---:|---:|---:|
| [`roar/recipes/tp3-triangle.json`](recipes/tp3-triangle.json) | 3 | TP=3 (switchless triangle) | 1,048,576 | 16 | 4.91 GiB | `B=0` (unpruned) |
| [`roar/recipes/tp3-switched.json`](recipes/tp3-switched.json) | 3 | TP=3 (switched) | 1,048,576 | 16 | 4.91 GiB | `B=0` (unpruned) |
| [`roar/recipes/tp4-ring.json`](recipes/tp4-ring.json) | 4 | TP=4 (switchless ring) | 1,048,576 | 32 | 16.50 GiB | `B=0` (unpruned) |
| [`roar/recipes/tp4-switched.json`](recipes/tp4-switched.json) | 4 | TP=4 (switched) | 1,048,576 | 32 | 16.50 GiB | `B=0` (unpruned) |
| [`roar/recipes/pp2-tp2-ring.json`](recipes/pp2-tp2-ring.json) | 4 | PP=2 × TP=2 (switchless ring) | 1,048,576 | 32 | 24.0 GiB | `B=0` (unpruned) |

### What is active on 3 and 4 nodes

- **Active**: replacement DSpark Markov draft head (`model/dspark.py` via
  `ROAR_DSPARK_MARKOV_PATH`, vocab-parallel across TP ranks), TileLang
  MoE workspace/dispatch and mHC/PDL refinements, scheduler error-type
  fix, and deterministic copy-drafter indexing (`sampling/tilelang_copy.py`).
- **Inactive / disabled**: NVMe expert-slot streaming (`expert_slots/_reader.c`,
  `expert_slots/cache.py`) is not used on resident shapes, and routed-expert
  pruning defaults to `SPARK_DS41F_MOE_SPEC_CAP_B=0`.

### Usage with upstream `./bin/spark`

1. Check out the `roar` branch and place the verified draft checkpoint at
   `roar/weights/roar-dspark-markov-bf16.safetensors` inside the checkout
   on every node (Step 2 above).
2. Prepare your 3- or 4-node cabling map using the upstream README
   (`./bin/spark topology ...` / `config/nodes*.local.json`).
3. Inspect the rendered `docker run` command for a node without starting
   containers (example for `tp4-ring`):

```sh
./bin/spark --cluster-config roar/recipes/tp4-ring.json render <node-name>
```

4. Start or stop the cluster with the upstream cluster controller:

```sh
./bin/spark --cluster-config roar/recipes/tp4-ring.json cluster start --apply
./bin/spark --cluster-config roar/recipes/tp4-ring.json cluster stop --apply
```

Substitute `tp3-triangle.json`, `tp3-switched.json`, `tp4-switched.json`,
or `pp2-tp2-ring.json` for your cabling. The NVIDIA `580.142`
memory-saver compatibility files and the 2,200 MHz GB10 thermal clock
cap below apply identically to each node in 3- and 4-node clusters.

## Host Thermal & Stability Profile (GB10 2,200 MHz Clock Cap)

Both benchmark nodes ran with the GPU graphics clock range locked to
300–2,200 MHz.

| Clock setting | MHz |
|---|---:|
| Stock maximum graphics clock | 3,003 |
| Default applications clock | 2,418 |
| Configured lower bound | 300 |
| Configured upper bound | 2,200 |

The upper bound was selected to prevent thermal throttling during
sustained dual-Spark serving. It was active on both nodes during the
published benchmark.

The cap is a host-level setting and applies beyond the inference
process. It is part of the measured configuration.

### systemd unit

Both nodes had the following unit installed at
`/etc/systemd/system/gb10-gpu-clock-cap.service`, enabled and active.

```ini
[Unit]
Description=GB10 GPU clock cap 300-2200 MHz (DeepSeek TP=2 recipe)
After=nvidia-persistenced.service

[Service]
Type=oneshot
ExecStart=/usr/bin/nvidia-smi -lgc 300,2200
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
```

After installing the unit on each host:

```sh
sudo systemctl daemon-reload
sudo systemctl enable --now gb10-gpu-clock-cap.service
```

Check the service state and GPU clock configuration:

```sh
systemctl status gb10-gpu-clock-cap.service
nvidia-smi -q -d CLOCK
```

The service is a one-shot unit. `RemainAfterExit=yes` retains its
active state after `nvidia-smi` exits.

### Companion host settings

Both nodes used the following settings.

| Setting | Configuration |
|---|---|
| NVIDIA persistence | `nvidia-persistenced --persistence-mode` |
| CPU frequency governor | `scaling_governor=performance` |
| Boot target | `multi-user.target` (headless) |
| Kernel memory policy | `spark-ds41f-kernel-memory.service` |
| NVMe interrupt coalescing | `nvidia-nvme-interrupt-coalescing.service` masked to `/dev/null` |

### Observed idle telemetry

| Metric | Observed value |
|---|---:|
| GPU temperature | 39 °C |
| GPU power | 8.3–8.8 W |
| `clocks_event_reasons.active` | `0x0` |

These readings were taken at idle. They do not establish sustained-load
temperature, power consumption, or the frequency of thermal throttling
under an uncapped configuration.

### Rollback

Run on each host to disable the service and reset the locked graphics
clocks:

```sh
sudo systemctl disable --now gb10-gpu-clock-cap && sudo nvidia-smi -rgc
```

This resets the GPU clock lock. The companion host settings remain
unchanged.
