# Fine-tuning a 1.5B LLM with QLoRA to extract Brazilian service invoices into JSON

**English** · [Português](README.pt-BR.md)

[![Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Model-qlora--invoice--extraction--ptbr-yellow)](https://huggingface.co/SamuelSousa/qlora-invoice-extraction-ptbr) [![Dataset on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-2.1k%20documents-yellow)](https://huggingface.co/datasets/SamuelSousa/qlora-invoice-extraction-ptbr) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A small open model (`Qwen2.5-1.5B-Instruct`), fine-tuned with **QLoRA on a free Google Colab T4 in 26 minutes**, turns Brazilian service invoices (NFS-e) and receipts written as free text into a strict 11-field JSON record. **Exact-match accuracy goes from 14% to 87%**, and hallucinated fields drop from 54 to 1.

![Base vs fine-tuned results](docs/img/results_en.png)

| Metric (100 held-out test documents) | Base model | **Fine-tuned (QLoRA)** |
|---|---:|---:|
| **Exact match: all 11 fields correct** | 14% | **87%** |
| Exact match, layouts seen in training | 8% | **100%** |
| Exact match, **layouts never seen in training** | 20% | **74%** |
| Output follows the JSON schema | 49% | **99%** |
| Field-level accuracy | 74.7% | **98.7%** |
| Hallucinated fields (value where the answer is `null`) | 54 | **1** |
| Gross − withholdings = net (amounts add up) | 82% | **100%** |

Both runs use the same prompt, the same 4-bit quantized model, the same greedy decoding and the same documents. **The only difference is the fine-tuning.**

## Key finding: the problem was format, not knowledge

The base model already *understood* the documents: it got about 75% of individual fields right. What it lacked was **the output contract and the domain conventions**, and a detailed prompt alone did not impose them:

- it wrapped all 100 answers in Markdown code fences;
- it returned numbers as strings, including the literal string `"null"`;
- it wrote `"boleto bancário"` instead of the allowed enum value `"boleto"`;
- it **swapped payer and payee in 25 of 100 documents**, which reverses the direction of a payment in accounting;
- in 5 documents it degenerated into repetition until it hit the token limit.

Teaching a fixed format and a set of conventions to a model, at scale, is exactly what fine-tuning is for. Retrieval (RAG) would not help, because no knowledge is missing.

### Before and after (test document `tv-00024`, a WhatsApp-style message)

```
oi, tudo certo? mensagem para Ponto Certo Comércio Soluções ME
passando o recibo do serviço (projeto estrutural de residência unifamiliar)
data: 27/02/25
valor 29.381,18 reais
pagamento: cartão de crédito
Horizonte Engenharia S.A. - cnpj 05664196000132
```

| Field | Base model | Fine-tuned |
|---|---|---|
| `numero` | `"nao fornecido"` (hallucinated) | `null` ✓ |
| `data_emissao` | `"25/02/25"` (wrong day, wrong format) | `"2025-02-27"` ✓ |
| `valor_servicos` | `"29381.18"` (string) | `29381.18` ✓ |
| `valor_liquido` | `"null"` (string) | `29381.18` ✓ |
| JSON | inside code fences, never closed | valid, identical to the ground truth ✓ |

## What makes this evaluation trustworthy

- **Ground truth by construction.** The generator samples the structured record first and only then writes the document from it, so labels are never wrong.
- **Derivability check.** Every non-null label must be recoverable from the document text, otherwise generation fails. This caught template bugs before any training happened.
- **Held-out layouts.** 4 of the 10 document layouts appear **only** in the test set:
  - a pipe table;
  - a legacy city-hall "RPS" printout;
  - a freelancer's long-form declaration;
  - a bilingual invoice.

  This separates "learned to extract" from "memorized the template".
- **A fair baseline.** Same prompt, same quantization, same decoding and same documents as the fine-tuned run.
- **Strict scoring.** A response without parseable JSON gets zero credit on every field, even where the expected value is `null`. The scoring script was itself tested against perfect, typical-failure and empty predictions before use.
- **Reproducible.** Fixed seeds. Re-running the evaluation outside Colab reproduces the reported numbers exactly.

## The failure that remains, and why it is useful

9 of the fine-tuned model's 14 field errors are the same mistake. On the held-out **"RPS – *Recibo* Provisório de Serviços"** layout, it classifies the document as a receipt (`recibo`) instead of a service invoice. In the training data, the word *"RECIBO"* appeared in **0 of 791** invoices, so the model learned the shortcut *"RECIBO" → receipt*.

That is a dataset gap, not a limitation of the technique, and catching this kind of shortcut is exactly why the held-out layouts exist. The fix is listed under [next steps](#limitations-and-next-steps).

## How it works

**Task.** Free-text document → JSON with 11 fields:

```json
{"tipo_documento": "nfse|recibo", "numero": "...", "data_emissao": "YYYY-MM-DD",
 "prestador_nome": "...", "prestador_cnpj": "14 digits", "tomador_nome": "...",
 "descricao_servico": "...", "valor_servicos": 1500.00, "retencoes": 82.50,
 "valor_liquido": 1417.50, "forma_pagamento": "pix|boleto|transferencia|cartao|dinheiro"}
```
Any field missing from the document must be `null`.

**Dataset** (`data/*.parquet`, synthetic, fictitious names and valid-format CNPJs)

| Split | Documents | Layouts |
|---|---:|---|
| Train | 1,600 | 6 |
| Validation | 200 | the same 6 |
| Test | 300 | 6 seen + 4 held out |
| Test, fast subset used in Colab | 100 | 50 from seen layouts, 50 from held-out layouts |

Variation that matters in real documents:
- 6 date formats and 5 currency formats;
- masked and unmasked CNPJ (the Brazilian company tax ID);
- OCR noise;
- missing fields.

**Training**

| Setting | Value |
|---|---|
| Base model | `Qwen/Qwen2.5-1.5B-Instruct` (Apache-2.0) |
| Quantization | 4-bit NF4, double quantization, fp16 compute |
| LoRA | r = 16, α = 32, dropout 0.05, on all 7 projection layers (attention + MLP) |
| Trainable parameters | 18.5 M (about 1.2% of the model) |
| Optimization | 1 epoch, lr 2e-4 with cosine schedule, effective batch 16, `paged_adamw_8bit`, gradient checkpointing |
| Loss masking | Loss only on the JSON answer; prompt and document tokens are masked (`-100`) |
| Hardware and time | Google Colab free tier, Tesla T4, 26 min |
| Adapter size | 74 MB |

## Use the trained adapter

The LoRA adapter is published on the Hugging Face Hub: **[SamuelSousa/qlora-invoice-extraction-ptbr](https://huggingface.co/SamuelSousa/qlora-invoice-extraction-ptbr)**.

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", device_map="auto")
model = PeftModel.from_pretrained(base, "SamuelSousa/qlora-invoice-extraction-ptbr")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
```
The model card has a complete example with the exact instruction the adapter was trained with. The dataset is also on the Hub: [SamuelSousa/qlora-invoice-extraction-ptbr](https://huggingface.co/datasets/SamuelSousa/qlora-invoice-extraction-ptbr) (`load_dataset("SamuelSousa/qlora-invoice-extraction-ptbr")`).

## Reproduce

**Train and evaluate (Google Colab, about 45 min):**
1. Upload `notebooks/finetuning_qlora_extracao.ipynb` to Colab.
2. Select *Runtime → Change runtime type → T4 GPU*, then *Run all*.
3. When prompted, upload the three files from `data/`.
4. The last cell downloads `results.zip` with the metrics, predictions, loss curve and LoRA adapter.

The notebook is self-contained: no extra modules and no Drive setup.

**Regenerate the data and re-score (any machine, no GPU):**
```bash
pip install pandas pyarrow
python generator/gerar_dataset.py
python evaluation/avaliar.py --predicoes results/predicoes_base.jsonl results/predicoes_finetuned.jsonl
```

## Repository structure

```
data/           train / validation / test splits (.parquet)
generator/      synthetic data generator with derivability checks
notebooks/      Colab notebook: baseline → QLoRA training → evaluation
evaluation/     scoring script: 9 metrics, per field and per layout
results/        predictions (base and fine-tuned), metrics, loss curve, training config
docs/           baseline write-up and technical rationale (Portuguese), charts
```

Code, comments and field names are in Portuguese because the domain is Brazil-specific (NFS-e, CNPJ, Pix).

## Limitations and next steps

| Limitation | Next step |
|---|---|
| "RECIBO → receipt" shortcut on the held-out RPS layout | Add invoices that mention "recibo" to the training data, and define RPS in the prompt |
| Synthetic, fairly regular documents (validation loss 0.003) | Pilot on anonymized real documents |
| 74% exact match on never-seen layouts | More layout diversity in training |
| Zero-shot baseline only | Measure a few-shot prompt baseline and a large API model as reference points |
| 100-document test subset (1 document = 1 point) | Run the full 300-document test set |

## Documentation

- [Baseline write-up](docs/baseline.pt-BR.md): how the base model fails, with real outputs (Portuguese)
- [Technical rationale (PDF)](docs/justificativa_fine_tuning.pt-BR.pdf): why fine-tuning was the right call, compared with rules, prompting, a large API model and RAG (Portuguese)

## License

[MIT](LICENSE). The dataset is synthetic; all names and CNPJs are fictitious.
