# ROAR Final · DeepSeek-V4.1-Flash-1214

**Decode throughput on two directly connected DGX Sparks**

| Stock vLLM (2× DGX Spark TP=2) | ROAR Final (1214 profa+k32) |
| --- | --- |
| c1 long-form greedy · 256 tokens · 41.071 tok/s | **54.433 tok/s** (+32.5% across reports) · 48.237 first-seen / 59.869 repeated |
| c1 Korean prose · 64 tokens · unreported | **72.909 tok/s** · 96.840 repeated |
| c1 Korean reasoning · 256 tokens · unreported | **76.778 tok/s** · 106.300 repeated |
| c1 Code-JSON · 192 tokens · unreported | **87.646 tok/s** · 109.420 repeated |
| c4 English Sonar prose · 256 tokens/stream · 135.111 tok/s | Unreported for this profile |
| c4 Korean aggregate · 128 tokens/stream · unreported | **141.928 tok/s repeated** · 104.683 pooled / 82.923 first-seen |
| Process start to ready · unreported | **196.72 s** (seeded JIT cache) · S2 fast verification 0.30–0.43 s |

[Stock vLLM](../manifests/benchmarks/2026-12-09-spark-ds41f-1209-direct2.json) uses the upstream 1209 Spark patches, DSpark and 1017 weights. Its c1 result is English Sonar prose. ROAR averages two runs of 11 mixed greedy streams each, including one 192-token check per run. The c1 percentage compares published rates across different prompts, reuse and model revisions. It does not isolate runtime speedup.

Decode excludes the initial wait. ROAR pools tokens and decode times within each run, then averages the two rates. First-seen and repeated refer to prompt hashes within a run. They do not establish cache misses or hits. Both c4 rates are aggregate across four streams. [Measurements and definitions](benchmarks/2026-12-18-roar-1214-final-profa-k32-tp2-summary.json).

Including the initial wait, ROAR c1 long-form throughput averaged **47.074 tok/s**. Readiness was polled every three seconds after both container starts.

The two final runs matched **70/70** pinned greedy output hashes. Both final runs had zero steady-state swap-out on each rank. These checks cover a fixed sample. Expert verification is approximate (cap 24, floor 2).

## Run on two Sparks

Use one trusted workload per pair. The four-token index and 16 MiB token ring reuse completed text across requests in a worker. Keep the API on a trusted network. The launcher binds port 8000 on all interfaces and leaves any existing container in place.

**Prepare the image.** The fork retains upstream’s 1209 build tree. Build the 1214 base in a separate checkout of [the pinned upstream revision](https://github.com/christopherowen/spark-ds41f/tree/585cf27ce4ceaa7bc083a3b6899d7c99daf05406) using its node configuration and prerequisites. Run this from that checkout and make the same image available on both hosts.

```bash
bin/spark --cluster-config releases/spark-ds41f-1214/cluster.json \
  --shape tp2-direct build image --tag spark-ds41f:1214 --apply
```

**Pack each node’s local shard once.** From this fork’s root on each host, point `MODEL_DIR` to a complete, self-contained [1214 snapshot](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe) with 48 model files and tokenizer. Symlinks must resolve inside the container. Use Python 3.12 with NumPy and allow at least 140 GiB of additional local NVMe space per rank for the pack and its creation margin.

```bash
export NODE_RANK=0  # use 1 on the second host
export MODEL_DIR=/models/DeepSeek-V4.1-Flash-1214 CACHE_DIR=/mnt/nvme/roar
export S2_DIR="$CACHE_DIR/roar_w12_s2"
python3 roar/scripts/pack-roar-s2-fastboot.py --rank "$NODE_RANK" \
  --model "$MODEL_DIR" --output "$S2_DIR" --verify
```

The writer streams experts, rereads every layer and publishes a verified directory only on success. Use `--check` instead of `--verify` to recheck an existing pack. The launcher pins each manifest and mounts the pack read-only. Fast startup checks headers, sidecar data and two expert records per layer. Use `ROAR_S2_VERIFY_MODE=full` after storage changes or if corruption is suspected.

**Launch both ranks.** Use the same master address and port. Set the second host’s local address and match `ROCE_IFNAME`, `ROCE_HCA`, `ROCE_SUBNETS` and `ROCE_PEER_HCAS` to the direct links. The profile requires proactive memory compaction disabled on both hosts. The launcher checks this without changing host policy. The command below changes a host-wide setting until restored or rebooted. Record its previous value and restore it after shutdown. Set `ROAR_REQUIRE_P0=0` to opt out of the check outside the measured profile.

```bash
export MASTER_ADDR=10.0.0.1
export HOST_IP=10.0.0.1  # use 10.0.0.2 on rank 1
previous_compaction=$(sysctl -n vm.compaction_proactiveness)
sudo sysctl -w vm.compaction_proactiveness=0
./roar/scripts/launch-roar-tp2.sh
```

After both ranks are ready, check `curl -fsS http://127.0.0.1:8000/v1/models` on rank 0. After shutdown restore the setting on each host with `sudo sysctl -w "vm.compaction_proactiveness=$previous_compaction"`.

## What runs

- **1214 base.** The stock 1214 draft head uses five DSpark draft tokens, prefix caching and adaptive verification. The launcher selects the 65,000 BOS sink threshold (#1420), request-level `thinking_mode` (#1414), marginal verification with `SPARK_DS41F_UNCLAMP_DEAD_ROWS_TAU=0` (#1361), scheduler starvation fix (#1396), dense K64 prefill (#1418), SM121 dispatch and one-shot RoCE.
- **S2 FastBoot.** Lossless scale coding with raw exception tiles saves about 1.23 GiB per node at the original slot count. The measured profile spends the savings on 10,266 expert slots per rank.
- **ROAR-SuffixSkip.** An aligned BF16 ballot with two rows of eight elements coordinates head skipping over TP=2. Each rank contributes 16 bytes without a strided fallback.
- **ROAR-FRSpec-Smart.** Each rank screens 18,432 permuted core rows plus up to 2,048 live history rows in 640 tiles. Both ranks select matching CUDA graphs. Only eligible single-stream greedy Korean prose uses the compact path. Sampling, reasoning, detected code or JSON, structured requests and concurrent batches use all 64,640 draft rows per rank. The [order asset](assets/frspec_order_w16.npz) contains two checked int32 permutations.
- **Integration.** The [launcher](scripts/launch-roar-tp2.sh) mounts [Spark runtime files](overlays/spark_ds41/), [one-shot collectives](../packages/sparknet/sparknet/oneshot/) and [vLLM overrides](vllm_overlay/) read-only over the pinned image. The latter cover the renderer, tokenizer and GPU model runner. The runtime requires the image’s Python 3.14 layout. No benchmark probes or model weights are included.

## Optional adaptive clock

The [service](scripts/roar-gb10-thermal-clock.service) runs the [controller](scripts/roar-gb10-thermal-clock.py) from `/usr/local/bin` on a dedicated GB10 host. It conflicts with the fixed clock service. It requests a 2,500 MHz ceiling when cool, then 2,350 and 2,200 MHz at 82 and 86 °C, with hysteresis. The observed peak was 2,483 MHz. On exit it resets GPU clock locking. Installation and activation are separate from the launcher.

See [NOTICE-ROAR](NOTICE-ROAR) for component provenance and [LICENSE](../LICENSE) for terms.
