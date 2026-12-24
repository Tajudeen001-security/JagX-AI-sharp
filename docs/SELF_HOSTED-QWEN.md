# Self-hosted Qwen4 deployment

## Selected base

Use the official [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) checkpoint as the first self-hosted multimodal base.

Verified model-card details:
- Apache-2.0 license.
- 35B language-model parameters with about 3B activated per token; additional n-gram embeddings and an MTP module.
- Image and video tokens and a vision encoder.
- Native 1,048,576-token context, but the serving context should be deliberately reduced to fit memory.
- Model card lists vLLM and SGLang support and provides an OpenAI-compatible Chat Completions example.
- BF16 safetensors are approximately 56.8 GB, before KV cache, runtime, vision and system overhead.

Do not confuse 3B active parameters with a 3B checkpoint. Do not try to run the BF16 checkpoint on a typical phone or 16–24 GB GPU.

## Initial deployment profile

Start with one A100 80 GB or higher-memory GPU, subject to a successful compatibility and memory test. The model card's own vLLM recipe is the source of truth for engine flags and version compatibility. Avoid copying flags from older Qwen model recipes.

Before creating a paid instance:
1. Check the current Hugging Face hardware catalog and regional availability.
2. Estimate the full run cost and set a hard budget.
3. Verify the exact vLLM recipe against the model revision.
4. Test a short load, health check, text prompt, and image prompt.
5. Shut the instance down immediately if it exceeds the agreed budget or memory envelope.

A single GPU profile is a starting point for validation, not a guarantee of throughput or production readiness. Large context windows increase KV-cache memory; set a conservative max model length initially (for example 16K) and scale only after measurement.

## vLLM launch concept

Use the official model-specific recipe at https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B as authoritative. A typical OpenAI-compatible server uses a command in this general shape:

~~~bash
vllm serve Qwen/Qwen4-35B-A3B   --host 0.0.0.0   --port 8001   --max-model-len 16384
~~~

This is a starting template, not a verified exact launch command for every vLLM version. Use the model-specific recipe for required architecture, trust-remote-code, tool parser, reasoning parser, media and MTP options.

Do not expose port 8001 publicly without TLS, authentication, network restrictions and rate limits. Keep the inference endpoint private behind the JagX API.

## Connect to JagX API

Set:

~~~dotenv
JAGX_DEFAULT_PROVIDER=qwen_local
JAGX_QWEN_LOCAL_BASE_URL=http://your-private-inference-host:8001/v1
JAGX_QWEN_LOCAL_API_KEY=your-inference-server-key
JAGX_QWEN_LOCAL_MODEL=Qwen/Qwen4-35B-A3B
~~~

The JagX API then calls `/chat/completions` on the self-hosted endpoint. The adapter supports text and uploaded images. It does not yet stream tokens or pass video payloads.

## Model versioning

Pin the exact base model revision and inference engine version for every evaluation. Record:
- model repository and immutable commit SHA;
- vLLM/SGLang version and container image digest;
- GPU type, VRAM, count and driver/CUDA versions;
- context and batching configuration;
- dataset and adapter revisions;
- latency, throughput, error rate, memory peak and cost.

Do not deploy a new adapter or base revision automatically. Run the regression benchmark and a human safety review first.
