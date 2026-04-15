# Zylora Examples

Code examples and quickstarts for the [Zylora](https://zylora.dev) serverless GPU platform.

## SDKs

| Language | Package | Docs |
|----------|---------|------|
| Python | [`zylora`](https://pypi.org/project/zylora/) | [Quickstart →](./python/) |
| TypeScript / Node.js | [`@zylora/sdk`](https://www.npmjs.com/package/@zylora/sdk) | Coming soon |

## Python Examples

```
python/
  01_hello_gpu.py         Basic sync invocation
  02_async_invoke.py      Async invocation with asyncio
  03_streaming.py         Token-by-token SSE streaming
  04_batch.py             Parallel batch / map invocation
  05_background_job.py    Fire-and-forget job with polling
```

Jump to → [python/README.md](./python/README.md)

## Prerequisites

All examples assume you have a Zylora account and an API key set as an environment variable:

```bash
export ZYLORA_API_KEY=zyl_...
```

Sign up at [zylora.dev](https://zylora.dev).
