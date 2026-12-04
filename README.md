# AutoRound Quantization

A practical collection of quantization recipes and validation scripts built around Intel AutoRound. This repository focuses on producing smaller, deployable checkpoints for text, vision-language, document-understanding, and MoE models, then checking them with Transformers or a local vLLM OpenAI-compatible server.

Published checkpoints are hosted under the Hugging Face organization [`OpenTensorLab`](https://huggingface.co/OpenTensorLab).

## What this repository is for

The notebooks here are experiment records and repeatable recipes. They cover the full path from a source model to a quantized checkpoint:

- Load a base model and tokenizer/processor from Hugging Face.
- Prepare a calibration dataset, including task-specific samples for OCR and document models.
- Apply AutoRound weight-only quantization, commonly W4A16.
- Export the result in multiple deployment formats.
- Upload the final checkpoint to Hugging Face Hub.
- Validate the exported model locally or through vLLM.

The repository is deliberately broad rather than a single runnable package. Different models need different calibration data, export constraints, and runtime arguments, so each model family keeps its own notebook and supporting scripts.

## Quantization methods

### AutoRound

AutoRound is an iterative weight-only quantization method. It tunes rounding decisions to reduce quantization error while keeping activations at higher precision. Most recipes in this repository use:

- **W4A16**: 4-bit weights with 16-bit activations.
- **W2A16**: used in lower-bit experiments where accuracy trade-offs are being studied.
- **Group-wise quantization**: commonly `group_size=128` or `group_size=32`, depending on the recipe.
- **Symmetric quantization**: used where it improves hardware compatibility and predictable inference behavior.

The exact settings are model-specific. Open the relevant notebook rather than assuming one universal configuration.

### Export formats

Depending on the notebook, exported checkpoints may include:

- **AutoRound / AutoGPTQ-compatible output** — the primary AutoRound export.
- **GPTQ output** — for GPTQ-compatible inference stacks.
- **LLM Compressor / compressed-tensors output** — for deployments that use that serialization path.
- **NVFP4 output** — used in selected FP4 experiments.

Not every model produces every format. The notebook for a model is the source of truth for which exports are generated and pushed.

## Model coverage

The repository contains recipes for a range of model families, including:

- Qwen text and vision-language models, including Qwen3, Qwen3.5, Qwen3.8, and Qwen4 experiments.
- Gemma, IBM Granite, LiquidAI, and other language or MoE models.
- Document and OCR-focused models such as DotsOCR, Docling/Granite Docling, LightOnOCR, and related pipelines.
- Specialized experiments involving custom calibration datasets, NVFP4, low-bit W2A16, and MTP-related model patches.

Each model directory contains the notebook or scripts for that specific experiment. Use the matching model family rather than copying settings blindly between architectures.

## Hugging Face organization

Published artifacts should use the organization namespace `OpenTensorLab`:

```text
OpenTensorLab/<model-name>
```

For example, a quantized model should be referenced as:

```python
model_id = "OpenTensorLab/example-model-W4A16-AutoRound"
```

If an older notebook still hard-codes the previous personal namespace, update that value locally before rerunning it. Historical output logs may also show the previous namespace; those logs describe past runs and do not define the current publishing target.

Authentication is done through Hugging Face credentials, typically with `huggingface-cli login` or an environment variable such as `HF_TOKEN`. Use a token with write access only when pushing checkpoints.

## Setup

### Prerequisites

- Python 3.10 or newer is recommended.
- A CUDA-capable GPU is strongly recommended for quantization.
- Sufficient GPU memory for the source model and calibration workload. Large MoE and vision-language models may require high-VRAM GPUs or careful memory settings.
- A Hugging Face account with access to any gated source models used by a recipe.

### Install dependencies

The repository includes a `requirements.txt` captured from a working environment:

```bash
pip install -r requirements.txt
```

If you prefer a smaller manual setup for basic AutoRound work, the core packages are:

```bash
pip install auto-round transformers accelerate safetensors huggingface-hub torch
```

For vLLM-based validation, install a vLLM build compatible with your CUDA, PyTorch, and model architecture. For document OCR validation, additional packages such as `openai`, `docling-core`, and image utilities may be required.

## Running a quantization recipe

1. Open the notebook for the model you want to quantize.
2. Confirm the source model ID, Hugging Face namespace, and local output paths.
3. Log in to Hugging Face if you will download gated models or push a checkpoint.
4. Run the setup and calibration cells.
5. Run the AutoRound tuning step.
6. Export only the formats needed for deployment.
7. Check the generated `config.json` and quantization metadata before publishing.
8. Upload to `OpenTensorLab/<model-name>`.
9. Validate the published checkpoint with the appropriate runtime.

Calibration data matters. Generic text samples may work for plain language models, but OCR, document parsing, and vision-language models need representative images or document layouts. Several notebooks include custom datasets for this reason.

## Validation scripts

In addition to notebooks, the repository includes small scripts for checking exported models.

### vLLM long-generation benchmark

The vLLM test script sends a streaming chat-completions request to an OpenAI-compatible vLLM server and reports:

- Time to first token.
- Decode throughput.
- End-to-end throughput.
- Median and p95 inter-token latency.

Run a vLLM server first, then point the script at the server URL and model ID.

### Document OCR validation

The Granite Docling test script sends page images to a local vLLM endpoint using the `<doclang>` prompt, saves raw DocLang XML, and converts the response to Markdown, HTML, and structured Docling JSON. It is useful for checking whether a quantized document model still produces parseable output.

### Vision-language inference checks

The sr-d3 script exercises structured `system_one`-style inference with text, a generated receipt image, and batched states. It also measures load time and latency using CUDA synchronization where available.

### MTP export patching

The MTP patching script repairs exported MoE checkpoints that need original BF16 MTP tensors preserved outside the quantized layers. It strips stale or quantized MTP keys, writes clean tensors to `model_extra_tensors.safetensors`, rebuilds the safetensors index, and updates quantization ignore/extra-config entries so loaders do not quantize the MTP layers.

Use this only for models whose export actually requires MTP preservation.

## Loading a quantized model with Transformers

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "OpenTensorLab/example-model-W4A16-AutoRound"

tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    trust_remote_code=True,
    device_map="auto",
    dtype="auto",
)

inputs = tokenizer("Explain W4A16 quantization.", return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=128)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

For vision-language or document models, use the appropriate `AutoModel` / processor class from the matching notebook. Causal-LM loading is not correct for every architecture in this repository.

## Loading a quantized model with vLLM

A typical vLLM server command looks like:

```bash
vllm serve OpenTensorLab/example-model-W4A16-AutoRound \
  --trust-remote-code \
  --dtype bfloat16 \
  --gpu-memory-utilization 0.9 \
  --max-model-len 32768
```

For GPTQ exports, vLLM usually detects the quantization method from the checkpoint config. For reasoning or tool-calling models, set the matching reasoning parser and tool-call parser if the model requires them.

Some experiments use FP8 KV cache, prefix caching, chunked prefill, or MTP speculative decoding. Those settings are architecture-specific and should be copied only from a validated configuration.

## Deployment guidance

- Use AutoRound/AutoGPTQ exports when you want close integration with AutoRound tooling.
- Use GPTQ exports when your inference stack has mature GPTQ support.
- Use LLM Compressor output when your serving path expects compressed-tensors.
- Use NVFP4 only on hardware and runtimes that support it.
- Keep the tokenizer/processor files together with the checkpoint.
- Pin model revisions for production deployments, especially when a repository downloads custom Python code from Hugging Face.
- Validate accuracy on representative prompts or documents after quantization; lower memory usage alone is not proof that a checkpoint is ready.

## Repository conventions

- Notebooks are the primary experiment entry points.
- Model-specific setup belongs with that model, not in a shared global config.
- Output checkpoints are generated locally first and then pushed to Hugging Face Hub.
- Historical logs are retained as evidence of past runs; they may contain old model IDs or namespaces.
- Sensitive credentials should never be committed. Use local login state or environment variables.

## License

Released under the Apache License 2.0.

## References

- [Intel AutoRound](https://github.com/intel/auto-round)
- [Hugging Face quantization documentation](https://huggingface.co/docs/transformers/quantization)
- [vLLM quantization documentation](https://docs.vllm.ai/en/latest/quantization/)
- [OpenTensorLab on Hugging Face](https://huggingface.co/OpenTensorLab)

---

Last updated: December 2026
