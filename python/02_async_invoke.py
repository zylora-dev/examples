"""02_async_invoke.py — Async invocation using asyncio.

Use ainvoke() inside any async context (FastAPI, async scripts, etc.).

Run:
    python 02_async_invoke.py
"""

import asyncio

from zylora import Zylora

zy = Zylora()


async def main() -> None:
    # Fan out two calls concurrently
    left, right = await asyncio.gather(
        zy.ainvoke("my-embed-fn", {"text": "left side"}),
        zy.ainvoke("my-embed-fn", {"text": "right side"}),
    )

    print("Left embedding (first 4 dims):", left[:4])
    print("Right embedding (first 4 dims):", right[:4])


if __name__ == "__main__":
    asyncio.run(main())
