# CodeLlama & LoRA / QLoRA — Comprehensive Learning Guide

This README is an in-depth educational guide to decoder-only Transformer models in the LLaMA / CodeLlama family and practical fine-tuning using LoRA and QLoRA. It covers dataset requirements, preprocessing, tokenization, model architecture, parameter-efficient fine-tuning (LoRA), quantized LoRA (QLoRA), training pipeline, practical tips, and evaluation strategies.

Audience: researchers, engineers, and learners who want a deep but practical understanding of decoder-only transformers (LLaMA / CodeLlama) and how to fine-tune them efficiently using LoRA and QLoRA.

--

Table of contents

- Project overview
- Repository layout
- Prerequisites
- Dataset format and examples
- Data preprocessing (detailed)
- Tokenizer and tokenization considerations
- Decoder-only Transformer architecture (LLaMA / CodeLlama)
- LoRA: Concept, math, and implementation details
- QLoRA: 4-bit quantization + LoRA integration
- Full fine-tuning vs PEFT (tradeoffs)
- Training pipeline architecture and components
- Hyperparameters and training recipes
- Inference, generation, and safety
- Evaluation methodology
- Debugging, monitoring, and reproducibility
- Advanced & research directions
- Appendix: practical tips and checklists


Project overview
----------------
Decoder-only transformers (like LLaMA and CodeLlama) are autoregressive language models optimized for generation. CodeLlama is a variant trained on coding data and instruction-tuned for code and reasoning tasks. Full fine-tuning updates all model parameters; however, large models make full fine-tuning expensive. LoRA (Low-Rank Adaptation) and QLoRA (quantized LoRA) provide parameter-efficient, compute- and memory-friendly alternatives.

This guide explains core concepts and step-by-step practical instructions to fine-tune CodeLlama for downstream tasks (e.g., code generation, instruction following) using LoRA and QLoRA.


Repository layout
-----------------
- `lora.py` — training pipeline example integrating LoRA, tokenizer additions, dataset preparation, and Trainer usage.
- `data_preprocessing.py` (or similar) — preprocessing utilities used by the pipeline.
- `dataset/` — your training and evaluation data (JSON/JSONL format recommended).
- `README.md` — this document.


Prerequisites
-------------
- Python 3.8+
- PyTorch (appropriate CUDA build if using GPUs)
- Hugging Face Transformers (>=4.30 recommended)
- accelerate, bitsandbytes, peft, datasets, sentencepiece
- Optional: wandb or tensorboard for logging

Install example (conda/pip):
- pip install torch transformers accelerate bitsandbytes peft datasets sentencepiece evaluate

Note on hardware:
- QLoRA + LoRA workflows can run on a single GPU with 24–48GB VRAM using 4-bit quantization and offloading strategies, but multi-GPU or model parallelism may be required for very large models.


Dataset format and examples
---------------------------
Decoder-only models take text sequences for training. Typical dataset formats:
- Plain text / code files: newline-separated examples
- JSON/JSONL objects: {"prompt": "...", "completion": "..."}

For instruction-style fine-tuning use prompt-completion pairs where the model is trained to predict the completion conditioned on the prompt. Example JSONL entry:

{"prompt": "### Instruction:\nSummarize the code below.\n### Input:\ndef add(a,b): return a+b\n### Response:\n", "completion": "The function add returns the sum of a and b."}

Key dataset considerations:
- Keep prompts consistent (templates help)
- Use EOS token delimitation for prompt/completion boundaries
- For code generation tasks, retain original formatting and indentation
- Provide diverse examples to avoid overfitting to templates


Data preprocessing (detailed)
-----------------------------
Preprocessing ensures the model receives consistent, canonical inputs.

1. Data validation
   - Check required keys, types, and lengths
   - Remove duplicates and malformed records

2. Prompt / completion templating
   - Define templates for instruction-only, few-shot, or demonstration-based prompts
   - Use explicit separators (e.g., "### Instruction:\n", "### Response:\n") and end-of-sequence markers

3. Normalization
   - Preserve case for code; do not lowercase
   - Normalize whitespace, but keep code indentation
   - Replace control characters if present

4. Tokenization-aware truncation
   - Truncate the prompt (or demonstration context) first, not the completion
   - For generation tasks, allow more tokens for completions than prompts

5. Create training targets for causal LM
   - For decoder-only models, inputs are single sequences with both prompt and completion concatenated, but labels are normally the same sequence shifted right.
   - A common approach: mask prompt tokens in the loss by setting their label ids to -100 so only completion tokens contribute to the loss.

6. Dataset packaging
   - Use Hugging Face Datasets and Dataset.map to apply tokenization in batches
   - Cache tokenized datasets to avoid repeated tokenization


Tokenizer and tokenization considerations
----------------------------------------
CodeLlama/LLaMA typically use SentencePiece or similar BPE-like tokenizers. Key points:

- Use the tokenizer provided with the model to maintain vocabulary alignment.
- For code-specific tasks you may add tokens (indentation tokens, JSON delimiters). If adding tokens, resize embeddings via model.resize_token_embeddings(len(tokenizer)).
- Token length budgeting: plan prompt+completion token budgets (e.g., 2048 tokens). For long-context LLMs, allocate tokens for both context and generation.
- Padding: For causal LM training, pad on the left or right consistently (right padding is common); label padding must be set to -100 to ignore during loss.


Decoder-only Transformer architecture (LLaMA / CodeLlama)
---------------------------------------------------------
Decoder-only Transformers implement an autoregressive stack of transformer decoder blocks (no separate encoder). Key components:

- Token embeddings: Input tokens converted to vectors.
- Positional encodings / Rotary positional embeddings (RoPE): LLaMA uses RoPE-style relative position encoding.
- Self-attention: Causal (masked) multi-head self-attention to prevent attending to future tokens.
- MLP / FFN: Two-layer feed-forward network with activation (GEGLU/SiLU depending on variant).
- LayerNorm: Pre/post-norm depending on variant.
- Output head: Linear projection tied to input embedding matrix (optionally shared).

Important LLaMA/CodeLlama specifics:
- Uses RoPE (rotary) positional embeddings which generalize to longer contexts when tuned carefully.
- Token embedding sharing: input and output embeddings are typically tied.
- Implementation variants affect which module names to target for LoRA modifications (e.g., q_proj, k_proj, v_proj, o_proj, or in HF naming: 'q_proj', 'k_proj', 'v_proj', 'o_proj' or 'q_attn', 'v_attn'). Always inspect model.module to confirm names.


LoRA: Concept, math, and implementation details
----------------------------------------------
LoRA (Low-Rank Adaptation) is a parameter-efficient fine-tuning method that injects small trainable low-rank matrices into existing weight matrices, typically the query/key/value or feed-forward projections.

Mathematical intuition:
- Replace a frozen weight W (d x k) with W + 99999999999999 A B9999 where A (d x r) and B (r x k) are low-rank trainable matrices and r << min(d, k).
- During forward pass: x W^T -> x(W + BA)^T = x W^T + x A^T B^T. The extra term is low-rank, enabling expressive updates with few parameters.

Practical notes:
- LoRA hyperparameters: rank r (e.g., 4, 8, 16), alpha scaling, dropout.
- Typical targets: attention projection matrices (q_proj, v_proj, etc.) or feed-forward projections.
- LoRA allows very low memory fine-tuning because only the small A and B matrices are trainable; the base weights stay frozen.
- When saving models, you can save only LoRA weights (small) and load them on top of the base model at inference.

Implementation with PEFT/Transformers:
- Use `peft` library to wrap HF models with LoRA config (LoraConfig).
- Specify `target_modules` precisely based on the model's architecture and HF naming.
- After applying LoRA, call `.print_trainable_parameters()` to confirm trainable parameter count.


QLoRA: 4-bit quantization + LoRA integration
-------------------------------------------
QLoRA combines 4-bit quantization (via bitsandbytes) with LoRA to enable fine-tuning very large models on a single GPU. The base model weights are quantized to 4-bit and frozen; LoRA modules remain in full precision (or bf16/fp16), and are trained.

Key concepts:
1. Quantization strategy (nf4 / fp4): reduces memory footprint while preserving performance.
2. Double quantization: stores quantized values and scales in an efficient representation to improve range and reduce quantization error.
3. Offloading: use CPU/GPU memory offloading when model cannot fit on a single device.

Practical QLoRA steps:
- Use bitsandbytes' `bnb.QuantizationConfig` or `transformers` `from_pretrained(..., quantization_config=...)` to load the model in 4-bit.
- Wrap quantized model with LoRA via `peft.get_peft_model`.
- Train only the LoRA modules; base weights remain frozen and in 4-bit.
- Use `accelerate` for distributed and memory-efficient training, with options to offload optimizer states or activations.

Important tradeoffs:
- QLoRA enables much larger models on limited hardware but requires careful selection of quantization dtype and compute dtype (e.g., `torch.bfloat16` or `torch.float16` for LoRA and gradients).
- Some GPU/driver combinations may have issues with certain quantization settings; test small runs before large experiments.


Full fine-tuning vs PEFT (tradeoffs)
-----------------------------------
Full fine-tuning:
- Pros: Potentially highest task performance, straightforward inference (single checkpoint).
- Cons: Huge storage and compute; updating many parameters per task.

PEFT (LoRA/Adapters):
- Pros: Minimal trainable params, faster experiments, smaller checkpoints per task, easier multi-task switching.
- Cons: Slight potential drop in performance compared to full fine-tuning in some tasks; requires loading base model + adapter at inference time.

Recommendation: Start with LoRA/QLoRA for experiments and switch to full fine-tuning only if necessary and you have resources.


Training pipeline architecture and components
--------------------------------------------
A robust training pipeline contains the following components:

1. Data loader & tokenizer
   - Loads dataset, tokenizes using model tokenizer, prepares causal LM inputs and labels
2. Collator
   - Pads batches, sets label padding to -100, and implements any left/right padding choices
3. Model loader
   - Load with bitsandbytes quantization if QLoRA, or standard HF loading
4. PEFT wrapper
   - Apply LoRA via `peft.get_peft_model` with chosen target modules
5. Optimizer & scheduler
   - AdamW or 8-bit-compatible optimizer; use optimizer offloading if required
6. Accelerator
   - Use `accelerate` for device placement, mixed precision, and checkpointing
7. Training loop / Trainer
   - Hugging Face `Trainer` or custom loop that handles gradient accumulation, mixed precision (autocast), and logging
8. Checkpointing
   - Save LoRA weights frequently; optionally save full model periodically

Data flow summary:
- Raw dataset -> Template prompt + completion -> Tokenization -> Causal LM input/labels -> Batching -> Model (quantized base + LoRA) -> Compute loss on completion tokens -> Backprop through LoRA params -> Optimizer step -> Repeat


Hyperparameters and training recipes
------------------------------------
Common recipe for LoRA/QLoRA experiments:
- Base model: `codellama/CodeLlama-7b-Instruct-hf` or LLaMA variants
- Quantization: 4-bit (nf4) for QLoRA

LoRA config:
- r (rank): 4–16 (8 is common)
- lora_alpha: 16
- lora_dropout: 0.05
- target_modules: attention projections (q_proj, v_proj, k_proj, o_proj) or other names depending on model

Optimization:
- Optimizer: AdamW (or 8-bit AdamW from bitsandbytes)
- Learning rate: 1e-4 -- 5e-4 for LoRA; 5e-5--2e-4 for larger setups
- Batch size: per_device_batch_size small (1–4) with gradient accumulation to reach effective batches
- Gradient accumulation: 8–32 depending on memory
- Epochs: 1–10 depending on dataset size and overfitting risk
- Warmup steps: 100--1000
- Weight decay: 0.0–0.01 (LoRA often works well with low weight decay)

Precision & acceleration:
- Use fp16/bf16 for LoRA parameters and optimizer states if supported
- Use `torch.cuda.amp.autocast` to speed training
- Use `accelerate` for model offloading and checkpointing

Checkpointing:
- Save LoRA adapter weights (small) frequently
- Optionally save the full quantized model once a satisfactory adapter is found


Inference, generation, and safety
--------------------------------
Generation parameters that matter:
- max_new_tokens: controls completion length
- temperature, top_k, top_p: control diversity
- repetition_penalty, no_repeat_ngram_size: discourage repetition
- num_beams: use beam search for deterministic results

Safety and guardrails:
- For code generation, validate generated code for syntax before execution
- Use content filters for user-facing applications
- Rate-limit or sandbox any generated code execution

Loading LoRA adapters for inference:
- Load the base model (quantized version if QLoRA was used)
- Load LoRA weights via PEFT's `PeftModel.from_pretrained` and attach them to the base
- Set model to eval and use appropriate device/precision


Evaluation methodology
----------------------
Standard automatic metrics:
- Perplexity on held-out data (causal LM loss)
- Exact match/EM for tasks with ground-truth completions
- BLEU / ROUGE for text overlap

Task-specific evaluations:
- Code tasks: unit tests or execution-based correctness
- Instruction tasks: human evaluation or proxies (semantic similarity, success rate)

Robustness metrics:
- Rate of syntax errors for code outputs
- Toxicity / safety checks for harmful content
- Calibration: predicted vs actual token probabilities


Debugging, monitoring, and reproducibility
-----------------------------------------
- Fix random seeds across numpy, random, and torch; note non-deterministic GPU ops
- Log hyperparameters, dataset versions, and commit hashes
- Validate tokenization output length distributions before training
- Monitor training/validation loss and LoRA parameter norms
- Use small quick experiments to verify pipeline before scaling


Advanced & research directions
------------------------------
- Adapter composition: stacking multiple LoRA adapters for multi-tasking
- Merge LoRA adapters into base weights for deployment (requires caution)
- Combining LoRA with other PEFT methods (prefix-tuning, adapters)
- Explore 8-bit optimizers and advanced quantization strategies for better numeric stability
- Continual learning using small LoRA adapters per task with a shared base model


Appendix: practical tips and checklists
--------------------------------------
Before training:
- [ ] Inspect model module names to set `target_modules` correctly
- [ ] Verify tokenizer and add any domain tokens if needed
- [ ] Ensure dataset templates are correct and token budgets are reasonable
- [ ] Run a 1–2 batch dry run for forward/backward pass

During training:
- [ ] Monitor loss and exact-match metrics
- [ ] Check generated samples periodically for quality and validity
- [ ] Save LoRA checkpoints frequently and test loading

After training:
- [ ] Validate adapter on unseen examples
- [ ] Optionally merge adapter weights into base and run final evaluation
- [ ] Document hyperparameters & results for reproducibility


Concluding notes
----------------
LoRA and QLoRA make it realistic to fine-tune very large decoder-only transformers like CodeLlama on limited hardware. The combination of careful preprocessing, prompt/template design, tokenizer management, and well-chosen LoRA/QLoRA hyperparameters is key to practical success.

If you want, I can:
- Add a runnable `train_lora.py` that uses `accelerate`, `bitsandbytes`, and `peft` for QLoRA experiments.
- Create a sample dataset template and tokenization script for instruction-style fine-tuning.
- Produce a short checklist / minimal working example to get a LoRA adapter trained in under an hour on a single GPU.

Which would you like next?
