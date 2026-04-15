"""05_background_job.py — Fire-and-forget job with polling.

invoke_async() dispatches the work and returns immediately with a job handle.
Call job.result() later — it blocks, retrying internally until the job is
done or the timeout elapses.

Use this for long-running workloads (video processing, fine-tuning, etc.)
where you don't want to hold an HTTP connection open.

Run:
    python 05_background_job.py
"""

import time

from zylora import Zylora

zy = Zylora()

# Dispatch — returns immediately with an AsyncJob handle
job = zy.invoke_async("my-heavy-fn", {"prompt": "Summarise the entire internet."})
print(f"Job dispatched: {job.job_id}")
print("Doing other work while the GPU runs…")
time.sleep(1)

# Block until done (polls internally, raises ZyloraTimeoutError after 5 min)
result = job.result(timeout=300.0, poll_interval=2.0)
print("\nResult:", result)
