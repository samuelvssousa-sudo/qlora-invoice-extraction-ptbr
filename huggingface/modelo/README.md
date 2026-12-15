---
license: mit
language:
- pt
base_model: Qwen/Qwen2.5-1.5B-Instruct
library_name: peft
pipeline_tag: text-generation
tags:
- qlora
- lora
- peft
- information-extraction
- structured-output
- json
- nfse
- invoices
- brazil
datasets:
- SamuelSousa/qlora-invoice-extraction-ptbr
---

# QLoRA adapter: Brazilian service invoice & receipt extraction (NFS-e → JSON)

LoRA adapter for `Qwen/Qwen2.5-1.5B-Instruct`, fine-tuned with **QLoRA** (4-bit NF4) on a free Google Colab T4 in 26 minutes. It turns Brazilian service invoices (NFS-e) and receipts written as free text into a strict 11-field JSON record.

| 100 held-out test documents | Base model | **This adapter** |
|---|---:|---:|
| Exact match (all 11 fields correct) | 14% | **87%** |
| Exact match on layouts never seen in training | 20% | **74%** |
| Output follows the JSON schema | 49% | **99%** |
| Field-level accuracy | 74.7% | **98.7%** |
| Hallucinated fields | 54 | **1** |

Same prompt, same 4-bit model, same documents: the only difference is the fine-tuning.

**Code, notebook, evaluation and full write-up:** https://github.com/SamuelSousa/qlora-invoice-extraction-ptbr

## Usage

```python
import json, torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id = "Qwen/Qwen2.5-1.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(base_id)
model = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.float16, device_map="auto")
model = PeftModel.from_pretrained(model, "SamuelSousa/qlora-invoice-extraction-ptbr")

# Use exactly the instruction the adapter was trained with
INSTRUCTION = (
    "Você extrai dados de recibos e notas fiscais de serviço brasileiros. "
    "Leia o documento e responda SOMENTE com um objeto JSON, sem texto antes ou depois, com exatamente estes campos:\n"
    '- "tipo_documento": "nfse" ou "recibo"\n'
    '- "numero": número do documento como texto, ou null\n'
    '- "data_emissao": data no formato AAAA-MM-DD, ou null\n'
    '- "prestador_nome": quem prestou o serviço, ou null\n'
    '- "prestador_cnpj": CNPJ do prestador só com os 14 dígitos, ou null\n'
    '- "tomador_nome": quem contratou/pagou, ou null\n'
    '- "descricao_servico": descrição do serviço, ou null\n'
    '- "valor_servicos": valor bruto como número (ex.: 1234.56), ou null\n'
    '- "retencoes": valor retido como número, ou null se não houver\n'
    '- "valor_liquido": valor líquido como número, ou null\n'
    '- "forma_pagamento": "pix", "boleto", "transferencia", "cartao", "dinheiro" ou null\n'
    "Use null quando a informação não estiver no documento. Nunca invente valores."
)

document = """RECIBO Nº 7781
Recebi de Padaria Pão Quente Ltda. a quantia de R$ 2.350,00 referente a manutenção do forno industrial.
Pagamento via PIX. Ribeirão Preto, 05/12/2026."""

messages = [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": f"Documento:\n{document}"}]
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(model.device)
out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
print(json.loads(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)))
```

## Output schema

`tipo_documento` (`nfse` | `recibo`), `numero`, `data_emissao` (YYYY-MM-DD), `prestador_nome`, `prestador_cnpj` (14 digits), `tomador_nome`, `descricao_servico`, `valor_servicos`, `retencoes`, `valor_liquido` (numbers), `forma_pagamento` (`pix` | `boleto` | `transferencia` | `cartao` | `dinheiro`). Any field missing from the document is `null`.

## Training

| Setting | Value |
|---|---|
| Base model | Qwen/Qwen2.5-1.5B-Instruct, 4-bit NF4 with double quantization |
| LoRA | r = 16, α = 32, dropout 0.05, on q, k, v, o, gate, up and down projections |
| Trainable parameters | 18.5 M (about 1.2%) |
| Data | 1,600 synthetic documents in 6 layouts ([dataset](https://huggingface.co/datasets/SamuelSousa/qlora-invoice-extraction-ptbr)) |
| Optimization | 1 epoch, lr 2e-4 with cosine schedule, effective batch 16, paged AdamW 8-bit |
| Loss | Only on the JSON answer; prompt tokens masked |
| Hardware | Google Colab free tier, Tesla T4, 26 min |

## Limitations

- **Trained on synthetic data.** Real documents are more varied, so validate on your own documents before any production use.
- **Known shortcut on "RPS" documents.** On RPS (*Recibo Provisório de Serviços*) printouts, a layout never seen in training, the model often labels the document `recibo` instead of `nfse`. This happens because "RECIBO" appeared only in receipts during training.
- **Brazil only.** Built for Brazilian Portuguese documents with BRL amounts and CNPJ.
- **Always validate the output.** Check the JSON and the arithmetic before posting anything to accounting.
