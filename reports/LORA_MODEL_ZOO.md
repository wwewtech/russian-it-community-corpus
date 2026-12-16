# Russian IT Community LoRA Model Zoo

**Official release catalog: 2 verified full-epoch LoRA adapter(s).**

| # | Adapter | Base model | Size (MiB) | SHA-256 |
| ---: | --- | --- | ---: | --- |
| 1 | `smollm2_1.7b_instruct` | `HuggingFaceTB/SmolLM2-1.7B-Instruct` | 24.02 | `a17948bd3d9e336b67c82f45651ec1512702f9308a8a4373b2a57bd122664832` |
| 2 | `smollm2_135m_instruct` | `HuggingFaceTB/SmolLM2-135M-Instruct` | 7.06 | `71ded09bdd8322d27a164fe42fc1d279fc921e7beedb5485535c5642b9c530e4` |

## Quickstart: verified full-epoch adapter

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

subfolder = "smollm2_1.7b_instruct"
model_id = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
base_revision = "31b70e2e869a7173562077fd711b654946d38674"
adapter_hub = "wwewtech/russian-it-community-lora"
adapter_revision = "931233ce3e15ab3204c21c15e52b3d5ec853c25a"

tokenizer = AutoTokenizer.from_pretrained(adapter_hub, subfolder=subfolder, revision=adapter_revision)
base = AutoModelForCausalLM.from_pretrained(model_id, revision=base_revision, torch_dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(base, adapter_hub, subfolder=subfolder, revision=adapter_revision)
messages = [{"role": "user", "content": "Как настроить Nginx reverse proxy в Docker?"}]
inputs = tokenizer(
    tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True), return_tensors="pt"
).to(model.device)
outputs = model.generate(**inputs, max_new_tokens=256)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```
```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

subfolder = "smollm2_135m_instruct"
model_id = "HuggingFaceTB/SmolLM2-135M-Instruct"
base_revision = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
adapter_hub = "wwewtech/russian-it-community-lora"
adapter_revision = "931233ce3e15ab3204c21c15e52b3d5ec853c25a"

tokenizer = AutoTokenizer.from_pretrained(adapter_hub, subfolder=subfolder, revision=adapter_revision)
base = AutoModelForCausalLM.from_pretrained(model_id, revision=base_revision, torch_dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(base, adapter_hub, subfolder=subfolder, revision=adapter_revision)
messages = [{"role": "user", "content": "Как настроить Nginx reverse proxy в Docker?"}]
inputs = tokenizer(
    tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True), return_tensors="pt"
).to(model.device)
outputs = model.generate(**inputs, max_new_tokens=256)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## Historical HF artifacts (not production releases)

Legacy folders remain for reproducibility and are NOT deleted by this catalog update. The presence of `adapter_model.safetensors` alone does not certify a final adapter.

| Status | Count |
| --- | ---: |
| Full-corpus, full-epoch final adapters | 2 |
| Time-boxed pilot adapters (NOT final) | 5 |
| Legacy adapters without training provenance (NOT final) | 51 |
| Nested legacy checkpoints under `models/` (NOT final) | 3 |
| Other partial/altered artifacts (NOT final) | 0 |

Hub audit revision: `931233ce3e15ab3204c21c15e52b3d5ec853c25a`.
