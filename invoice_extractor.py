"""
invoice_extractor.py
Invoice key-value extraction using OCI Generative AI (vision model) + PyMuPDF.

Flow: PDF in Object Storage -> page images (300 DPI) -> vision LLM with a JSON
schema prompt -> tolerant JSON parsing -> combined JSON uploaded to Object Storage.

AUTH: Instance Principals (run on an OCI Compute VM in a dynamic group that is
allowed to use Generative AI and read/write Object Storage). No API keys needed.

Configuration via environment variables (defaults shown):
  SOURCE_BUCKET   invoice-input
  OUTPUT_BUCKET   invoice-output
  OCI_REGION      us-chicago-1
  MODEL_ID        meta.llama-3.2-90b-vision-instruct
"""

import os
import re
import json
import base64
import fitz  # PyMuPDF
import oci
from datetime import datetime
from typing import Optional
from oci.auth.signers import InstancePrincipalsSecurityTokenSigner

# ---------------------------
# CONFIGURATION
# ---------------------------
SOURCE_BUCKET = os.environ.get("SOURCE_BUCKET", "invoice-input")
OUTPUT_BUCKET = os.environ.get("OUTPUT_BUCKET", "invoice-output")
IMAGE_OUTPUT_FOLDER = "pdf_images"

os.makedirs(IMAGE_OUTPUT_FOLDER, exist_ok=True)

REGION = os.environ.get("OCI_REGION", "us-chicago-1")
MODEL_ID = os.environ.get("MODEL_ID", "meta.llama-3.2-90b-vision-instruct")
MAX_TOKENS = 2048

# ---------------------------
# JSON SCHEMA + PROMPT
# ---------------------------
# Schema for metered equipment / service invoices (header, line items with
# charges and meter readings, totals). Adapt the fields to your invoice type.
JSON_SCHEMA = {
    "InvoiceHeader": {
        "InvoiceNumber": "",
        "AccountNumber": "",
        "InvoiceDate": "",
        "AmountDue": "",
        "Customer": {"Name": "", "Address": ""},
        "Supplier": {"Name": "", "TaxId": "", "Address": ""}
    },
    "LineItems": [
        {
            "Model": "",
            "SerialNumber": "",
            "Description": "",
            "Location": "",
            "CustomerReferenceNumber": "",
            "Charges": [
                {"ChargeType": "", "Period": "", "Amount": ""}
            ],
            "MeterReadings": [
                {
                    "MeterNumber": "",
                    "Description": "",
                    "Start": "",
                    "Finish": "",
                    "TotalVolume": "",
                    "ActualRate": "",
                    "ChargeAmount": ""
                }
            ]
        }
    ],
    "Totals": {
        "Subtotal": "",
        "Tax": "",
        "TotalAmountDue": ""
    }
}

PROMPT_STRICT_JSON = f"""
You are reading a tax invoice page. Extract header and line-items.
Respond ONLY with valid JSON. Use this schema:

{json.dumps(JSON_SCHEMA, indent=2)}

Rules: no currency symbols/commas, return digits only for numeric fields.
Return empty strings if unsure.
"""

# ---------------------------
# HELPERS
# ---------------------------
def extract_json_from_text(text: str) -> Optional[dict]:
    """Parse JSON even if the model wraps it in prose or code fences."""
    if not text:
        return None
    t = text.strip()
    try:
        return json.loads(t)
    except Exception:
        matches = re.findall(r"\{(?:[^{}]|\{[^{}]*\})*\}", t, re.DOTALL)
        if matches:
            try:
                return json.loads(max(matches, key=len))
            except Exception:
                return None
    return None


def ensure_output_bucket(os_client, namespace, input_bucket, output_bucket):
    """Create the output bucket (in the input bucket's compartment) if missing."""
    input_details = os_client.get_bucket(namespace, input_bucket).data
    comp_id = input_details.compartment_id

    try:
        os_client.get_bucket(namespace, output_bucket)
        return comp_id
    except oci.exceptions.ServiceError as e:
        if e.status == 404:
            from oci.object_storage.models import CreateBucketDetails
            os_client.create_bucket(
                namespace,
                CreateBucketDetails(name=output_bucket, compartment_id=comp_id)
            )
            print(f"✔ Created bucket '{output_bucket}'")
            return comp_id
        else:
            raise


# ---------------------------
# MAIN
# ---------------------------
def main():
    print("\n=== Invoice Intelligence: PDF Extractor (Instance Principal) ===")

    namespace = input("Enter Object Storage namespace: ").strip()
    pdf_name = input("Enter PDF file name in bucket: ").strip()

    # ---------------------------
    # INSTANCE PRINCIPAL AUTH
    # ---------------------------
    try:
        signer = InstancePrincipalsSecurityTokenSigner()
        print("✔ Using Instance Principals authentication")
    except Exception as e:
        print("❌ Instance Principal failed:", e)
        return

    # Clients
    os_client = oci.object_storage.ObjectStorageClient(
        config={"region": REGION},
        signer=signer
    )

    from oci.generative_ai_inference import GenerativeAiInferenceClient
    from oci.generative_ai_inference.models import (
        ChatDetails, OnDemandServingMode,
        GenericChatRequest, UserMessage,
        ImageContent, ImageUrl, TextContent
    )

    genai_client = GenerativeAiInferenceClient(
        config={"region": REGION},
        signer=signer,
        timeout=(15, 300)
    )

    # Ensure output bucket
    compartment_id = ensure_output_bucket(
        os_client, namespace, SOURCE_BUCKET, OUTPUT_BUCKET
    )

    # Download PDF
    print(f"📥 Downloading {pdf_name}...")
    obj = os_client.get_object(namespace, SOURCE_BUCKET, pdf_name)
    local_pdf = f"temp_{os.path.basename(pdf_name)}"
    with open(local_pdf, "wb") as f:
        f.write(obj.data.content)

    # Convert PDF -> images (300 DPI for legible small print)
    doc = fitz.open(local_pdf)
    page_images = []
    for i, page in enumerate(doc):
        pix = page.get_pixmap(matrix=fitz.Matrix(300 / 72, 300 / 72))
        img_path = os.path.join(IMAGE_OUTPUT_FOLDER, f"page_{i + 1}.png")
        pix.save(img_path)
        page_images.append(img_path)
    doc.close()

    print(f"🎯 Total pages: {len(page_images)}")

    results = []

    for i, img_path in enumerate(page_images):
        print(f"🤖 Processing page {i + 1}")

        with open(img_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")

        user_msg = UserMessage(content=[
            ImageContent(image_url=ImageUrl(
                url=f"data:image/png;base64,{b64}"
            )),
            TextContent(text=PROMPT_STRICT_JSON)
        ])

        chat_req = GenericChatRequest(
            messages=[user_msg],
            max_tokens=MAX_TOKENS,
            temperature=0.0
        )

        chat_details = ChatDetails(
            serving_mode=OnDemandServingMode(model_id=MODEL_ID),
            compartment_id=compartment_id,
            chat_request=chat_req
        )

        response = genai_client.chat(chat_details)

        raw_text = response.data.chat_response.choices[0].message.content[0].text
        parsed = extract_json_from_text(raw_text)

        results.append({
            "page": i + 1,
            "extracted": parsed if parsed else raw_text
        })

    # Save combined result
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"combined_invoice_{ts}.json"

    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)

    # Upload result
    with open(output_file, "rb") as f:
        os_client.put_object(namespace, OUTPUT_BUCKET, output_file, f)

    os.remove(local_pdf)
    print(f"\n🎉 Done! Uploaded {output_file} to bucket {OUTPUT_BUCKET}")


if __name__ == "__main__":
    main()
