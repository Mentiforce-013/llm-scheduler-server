# How streamed requests reach one model call

The original streaming executor consumed each request separately. Its scheduler histogram counted releases, so observing a release size of two gave no assurance that the model saw two rows. The [CPU tests](../tests/test_batch_streaming.py) now verify both the shape of the tensor passed to Transformers and the text delivered to each request.

## Execution

1. The scheduler releases a first-come, first-served group. Invalid and cancelled rows are removed while result positions stay aligned with the original requests.
2. The [batch processor](../batching_scheduler/engine/batch_processor.py) groups consecutive equal output limits. For example, limits of 1, 2 and 1 preserve order in three calls. Inputs are left-padded for decoder-only generation. A probe at 513 tokens detects prompts exceeding the 512-token cap.
3. A worker runs greedy generation. The [streamer](../batching_scheduler/engine/batch_streamer.py) ignores the initial prompt tensor, then dispatches each generated row to a separate text decoder. It counts EOS once, skips subsequent padding and excludes input padding from usage.
4. The HTTP event loop receives text through per-request queues. Each stream ends with usage, a finish reason and `[DONE]`. A model error emits an error event followed by `[DONE]`. JSON completions use the same generation path and token accounting.

The first generated token callback can precede visible text. Server time per output token uses the row’s last generated token time. Terminal events wait for group completion even when a row reaches EOS early. Cancelled rows stop emitting text, while the static batch continues to completion. Newly arrived work waits for the active release.

## Verification

Run `python -m pytest -q tests/test_batch_streaming.py tests/test_server.py` in the [server environment](../README.md#check-batching-on-cpu). A randomly initialized GPT-2 exercises real CPU generation. Additional tests cover unequal prompts, EOS, mixed output limits, cancellation, JSON responses, stream routing and upstream disconnects.

Before making a GPU performance claim, use a uniform output limit, confirm at least two rows in one model call, inspect a CUDA profiler trace and check per-request output. Compare the [release and model histograms](operations.md#reading-the-metrics) during the same interval. Historical runs need separate verification.
