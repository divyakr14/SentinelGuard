"""SOTA: cheque fraud screening with a Vision-Language Model on AWS Bedrock.

Requires: pip install boto3, AWS credentials, and Bedrock model access for the chosen model.
"""
import base64
import json
import sys

PROMPT = ("You are a bank cheque fraud analyst. Inspect this cheque image. Return JSON with keys: "
          "payee, amount_numeric, amount_words, date, signature_present (bool), amount_mismatch (bool), "
          "alterations_suspected (bool), risk_score (0-1), reasons (list of strings).")


def analyse_cheque(image_path: str, model_id: str = "anthropic.claude-3-5-sonnet-20241022-v2:0",
                   region: str = "us-east-1") -> dict:
    import boto3
    img = base64.b64encode(open(image_path, "rb").read()).decode()
    media = "image/png" if image_path.lower().endswith("png") else "image/jpeg"
    body = {"anthropic_version": "bedrock-2023-05-31", "max_tokens": 800,
            "messages": [{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": media, "data": img}},
                {"type": "text", "text": PROMPT}]}]}
    resp = boto3.client("bedrock-runtime", region_name=region).invoke_model(modelId=model_id, body=json.dumps(body))
    text = json.loads(resp["body"].read())["content"][0]["text"]
    try:
        return json.loads(text[text.index("{"): text.rindex("}") + 1])
    except ValueError:
        return {"raw": text}


if __name__ == "__main__":
    print(json.dumps(analyse_cheque(sys.argv[1]), indent=2))
