---
license: mit
language:
- pt
pretty_name: Brazilian service invoice & receipt extraction (synthetic)
size_categories:
- 1K<n<10K
task_categories:
- text-generation
tags:
- information-extraction
- structured-output
- json
- nfse
- invoices
- brazil
- synthetic
configs:
- config_name: default
  data_files:
  - split: train
    path: treino.parquet
  - split: validation
    path: validacao.parquet
  - split: test
    path: teste.parquet
---

# Brazilian service invoice & receipt extraction (synthetic)

2,100 synthetic Brazilian service invoices (NFS-e) and receipts, written as free text, each paired with an exact 11-field JSON label. The dataset was built to fine-tune and evaluate small LLMs on structured extraction.

| Split | Documents | Layouts |
|---|---:|---|
| train | 1,600 | 6 |
| validation | 200 | the same 6 |
| test | 300 | 6 seen + **4 held out** (never in train or validation) |

## Why it is built this way

- **Correct labels by construction.** The structured record is sampled first, and the document text is written from it.
- **Derivability check.** Every non-null label is verified to be recoverable from the text, otherwise generation fails.
- **Held-out layouts.** The test split includes 4 layouts that never appear in training: a pipe table, a legacy city-hall RPS printout, a freelancer declaration and a bilingual invoice. They measure generalization, not template memorization.
- **Realistic variation:**
  - 6 date formats and 5 currency formats;
  - masked and unmasked CNPJ;
  - OCR noise;
  - missing fields (labeled `null`).

## Columns

| Column | Description |
|---|---|
| `id` | Document id |
| `modelo_documento` | Layout name |
| `modelo_visto_no_treino` | Whether the layout appears in training |
| `texto` | The document text (model input) |
| `saida_json` | The 11-field JSON label (model target) |
| `n_campos_nulos` | Number of `null` fields in the label |
| `conjunto_rapido` | Marks a fixed 100-document test subset (50 seen layouts, 50 held out) |

```python
from datasets import load_dataset
ds = load_dataset("SamuelSousa/qlora-invoice-extraction-ptbr")
```

All names, companies and CNPJs are fictitious; the CNPJs are valid in format only. Generator, training notebook and evaluation: https://github.com/SamuelSousa/qlora-invoice-extraction-ptbr

**Used to train:** [SamuelSousa/qlora-invoice-extraction-ptbr](https://huggingface.co/SSamuelSousa/qlora-invoice-extraction-ptbr), where exact match goes from 14% (base model) to 87% (fine-tuned).
