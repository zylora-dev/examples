"""01_hello_gpu.py — Sync invocation (simplest possible call).

Replace "my-embed-fn" with the slug of a function you have deployed
on the Zylora platform.

Run:
    python 01_hello_gpu.py
"""

from zylora import Zylora

zy = Zylora()  # reads ZYLORA_API_KEY from environment

result = zy.invoke("my-embed-fn", {"text": "Hello, GPU world!"})

print(result)
