# Invoice Intelligence: Document Key-Value Extraction

Turns PDF invoices into clean, structured JSON using a **vision LLM on OCI Generative AI**.
Each page is rendered as an image and read directly by the model, so it works on scanned
and digital invoices alike, with no separate OCR step or per-template rules.

![Architecture](docs/architecture.png)

## Why

Accounts-payable teams still key invoice data into ERPs by hand. It's slow, error-prone and
hard to scale, especially for invoices with many line items and usage-based charges.
This tool extracts the header, line items, charges, meter readings and totals automatically,
ready to load into downstream systems.

## What it extracts

| Section | Fields |
|---|---|
| Header | Invoice number, account number, invoice date, amount due, customer and supplier (name, tax ID, address) |
| Line items | Model, serial number, description, location, customer reference |
| Charges | Charge type, period, amount |
| Meter readings | Meter number, start/finish reading, volume, rate, charge |
| Totals | Subtotal, tax, total amount due |

The schema targets metered equipment and service invoices (e.g. printer or device leases). Edit
`JSON_SCHEMA` in `invoice_extractor.py` to adapt it to another invoice type.

## How it works

1. **Input:** the PDF is read from an OCI Object Storage bucket
2. **Render:** PyMuPDF converts each page to a 300 DPI image, so small print stays readable
3. **Extract:** each page image and a JSON-schema prompt go to **Llama 3.2 90B Vision** on OCI Generative AI (temperature 0)
4. **Parse:** `extract_json_from_text` recovers the JSON even if the model wraps it in extra text
5. **Output:** results for all pages are combined into one JSON file and uploaded to an output bucket (created automatically if missing)

## Design decisions

- **Vision model instead of OCR + rules.** The model reads layout, tables and labels directly, so no per-supplier templates are needed.
- **Schema-driven prompt.** The exact JSON schema is embedded in the prompt, with rules for numbers (no currency symbols or commas) and empty strings when unsure, rather than guesses.
- **Page by page.** Each page is processed independently, which keeps requests small and makes multi-page invoices traceable by page number.
- **No keys on the server.** Authentication uses OCI Instance Principals, so no API keys are stored on the VM.

## Sample output

See [`docs/sample_output.json`](docs/sample_output.json). It was produced from a fictional invoice.

```json
{
  "InvoiceHeader": { "InvoiceNumber": "INV-204517", "InvoiceDate": "2026-03-31", "AmountDue": "659.23", "...": "..." },
  "LineItems": [ { "Model": "MFP-C3500", "Charges": [ ... ], "MeterReadings": [ ... ] } ],
  "Totals": { "Subtotal": "599.30", "Tax": "59.93", "TotalAmountDue": "659.23" }
}
```

## Tech stack

Python · OCI Generative AI (Llama 3.2 90B Vision) · PyMuPDF · OCI Object Storage · OCI Compute · Instance Principals

## Setup

Run on an OCI Compute VM that belongs to a dynamic group with policies to use Generative AI
and to read/write Object Storage in the compartment.

```bash
pip install -r requirements.txt

# optional overrides (defaults shown)
export SOURCE_BUCKET=invoice-input
export OUTPUT_BUCKET=invoice-output
export OCI_REGION=us-chicago-1
export MODEL_ID=meta.llama-3.2-90b-vision-instruct

python invoice_extractor.py
# prompts for: Object Storage namespace, PDF file name in the bucket
```

## Limitations and next steps

- Retry with a stricter prompt, or an OCR-text-to-JSON fallback, when a page doesn't return valid JSON
- Validation checks (e.g. line-item charges add up to the subtotal; subtotal + tax = total)
- Merging line items that continue across pages
- Event-driven trigger (Object Storage upload → OCI Function) instead of a manual run
- A REST API wrapper so other systems can call it directly
