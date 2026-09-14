# Streaming batch execution patch

Previously the client always requested streaming, and the custom streaming executor
looped over requests and completed one generate() call before starting the next.
Scheduler batch-size metrics consequently described queue releases, not model
tensor batches.

The patched streaming executor tokenizes compatible requests together and makes
one Hugging Face generate() call. A batch-aware streamer routes each token row
through its own text decoder into the corresponding request's SSE queue. The
existing asyncio.to_thread call keeps HTTP handling responsive while that static
batch runs.

## Scope and semantics

- This is static batching. New arrivals wait for the active batch to finish.
- Consecutive requests with equal max_tokens share a call. Different limits split
  the release into contiguous groups, preserving order. Use a uniform output
  limit when investigating scheduler batch-size policy.
- Decoder-only inputs use left padding; prompt usage excludes padding.
- Streaming uses greedy decoding, one beam and one sequence per request.
- Output usage counts generated token IDs, including EOS and excluding padding
  after EOS. TTFT is the first generated token callback; text delivery can lag
  because detokenization buffers partial words.
- Cancelled rows stop emitting text. Active static batches still run to completion;
  this patch does not reclaim individual rows or implement continuous batching.
- Terminal usage/done events are delivered at group completion, even for early
  EOS rows. TPOT uses that row's last generated token time.
- Generation errors terminate all affected streams. Result slots stay aligned
  when requests fail or are cancelled.
- Homogeneous non-streaming requests retain the existing generation path and its
  existing parameter/measurement limitations. This patch does not establish
  backend equivalence with vLLM or repair historical measurements.

## Verification

Run the focused tests separately from the existing tests that globally replace
transformers with MagicMock:

    python -m pytest -q tests/test_batch_streaming.py

They check model batch shape, left padding, row routing, EOS/padding counts,
mixed limits, mixed stream modes, cancellation, and generation exceptions.
An offline randomly initialized tiny GPT-2 exercises real HF generate() on CPU.

These tests were authored but not executed in the patch-authoring session:
only GitHub API access was available, with no Python or GPU runtime.

Before rerunning sweeps, execute the tests in the intended dependency environment
and perform a CUDA smoke run with a uniform output limit and at least two requests
per release. Inspect the tensor batch dimension, output correctness, and a
CPU/CUDA profiler trace. No utilization improvement or historical root-cause
percentage is claimed by this patch.
