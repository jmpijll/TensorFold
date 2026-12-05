# Qwen4 CUDA final-row prefill on GB10

Cold prefill uses one active request on four admitted lanes. Each arm measures six public prompt slices per size after one warm-up. The arms ran in control, candidate, control order. The reduction compares the candidate median with the mean of the two control medians.

| Prompt tokens | Control before | Candidate | Control after | TTFT reduction | Control drift |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 10.353 s | 7.760 s | 10.053 s | 23.95% | 2.94% |
| 2,048 | 38.402 s | 29.556 s | 38.429 s | 23.06% | 0.07% |

All 12 measured prompts have matching input, output-text and full output-token hashes across the three arms. Each reply reports four completion tokens, the same length finish reason and zero cached prompt tokens.

- Measured on NVIDIA GB10 (SM121), 128 GB unified memory, aarch64 Linux, NVIDIA driver 580.196.07.
- Built with Zig 0.17.0, nvcc 13.0.88, `-Doptimize=fast -Dsm=121`. The candidate embeds the same SM121 kernel images as the control.
- The tested control source was `e02a3e4e1a647ae44c0b546cf9257e3ee153a85c`.
- The control binary SHA-256 was `76592cd45048a2e64c2b51b7fdecd3d4840c52a1672ed30b90f7f0ec29581617`.
- The candidate binary SHA-256 was `0d92a8772c797e688e9a5e450352fa6ebf6d41a839b6889bf7caf60374b3be1c`.
- Both arms used the checkpoint `TensorFold/Qwen4-35B-A3B-TFQ-Ultra-4.50bpw@76b5c11840f0abd833ff81c7cdd431837a848249`.
- Both arms served native CUDA with context 8,192, four lanes, 16 GiB configured reserve, prompt cache off, thinking off, drafts off. The pinned Qwen4 release assets supplied the tokenizer and template.
- The benchmark tokenized the README and runbook from the tested control commit and sliced the IDs at fixed offsets. The timed requests used greedy decoding with seed 1234 and ignored EOS.

Serve each arm with `--backend cuda --name qwen4-ultra --context 8192 --parallel 4 --prompt-cache-gib 0 --no-drafts --no-thinking`. Run the collector with the source checkout at the tested control revision as `--repo` and use the same input checkout for all arms.

```sh
python3 tools/bench_qwen4_prefill.py --repo ../tf-measured-base --url http://127.0.0.1:8899 --output arm.jsonl
python3 tools/bench_qwen4_prefill.py --compare control-before.jsonl candidate.jsonl control-after.jsonl
```

The publisher branch applies the measured CUDA patch on top of two later upstream changes restricted to the changelog and MLX standalone build-option help. The binary hashes above identify the builds used in the GPU window.

The upstream concurrent client ran 64 output tokens, three repeats, greedy decoding and one and four active streams. All 30 replies matched the full token hashes from the other build and from their own runs alone. The four-stream cells had measurable overlap.

| Prompt | Streams | Main aggregate tok/s | Candidate aggregate tok/s |
| --- | ---: | ---: | ---: |
| Code | 1 | 16.1 | 16.1 |
| Code | 4 | 32.7 | 33.6 |
| Chat | 1 | 16.1 | 16.1 |
| Chat | 4 | 27.1 | 28.9 |

The timing claim is limited to cold prefill on GB10. The upstream decode-oriented performance receipt and the 8K, 32K and 64K cold-prompt runs remain open for the draft.

Both builds retrieved the expected value from the same 4,111-token chat prompt with a 2 GiB prompt cache and copy drafts enabled. Each reused 16 prefix tokens and returned the same full output-token hash for 36 generated tokens. Both ended with a normal stop.
