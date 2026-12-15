# LoRA adapter

Only `adapter_config.json` is versioned here. The trained weights (`adapter_model.safetensors`, 74 MB) are published on the Hugging Face Hub: [SamuelSousa/qlora-invoice-extraction-ptbr](https://huggingface.co/SamuelSousa/qlora-invoice-extraction-ptbr).

- To regenerate them, run `notebooks/finetuning_qlora_extracao.ipynb` on Colab (about 26 minutes of training on a T4). The last cell downloads them in `results.zip`.
- To load them, together with the base model `Qwen/Qwen2.5-1.5B-Instruct`:

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", device_map="auto")
model = PeftModel.from_pretrained(base, "SamuelSousa/qlora-invoice-extraction-ptbr")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
```
