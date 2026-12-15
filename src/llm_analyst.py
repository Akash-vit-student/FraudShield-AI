import os
import json
from dotenv import load_dotenv
from google import genai

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


def analyse_transaction(transaction):

    if not API_KEY:
        raise ValueError("Gemini API key is missing.")

    client = genai.Client(api_key=API_KEY)

    prompt = f"""
    You are FraudShield AI, a payment fraud analyst.

    Analyse the following synthetic transaction and
    explain the supplied risk assessment.

    Transaction details:
    {json.dumps(transaction, indent=4)}

    Provide:
    1. Transaction summary
    2. Potential risk factors
    3. Explanation of the supplied risk score
    4. Recommended investigation steps

    Use simple and professional English.
    Do not invent missing information.
    Do not change the supplied risk score or decision.
    Do not claim that fraud has been confirmed.
    """

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    return response.text


if __name__ == "__main__":

    sample_transaction = {
        "transaction_id": "TXN1001",
        "transaction_type": "TRANSFER",
        "amount": 85000,
        "currency": "INR",
        "previous_balance": 85000,
        "risk_score": 95,
        "decision": "BLOCK"
    }

    print("=" * 50)
    print("FRAUDSHIELD AI - GENERATIVE AI ANALYST")
    print("=" * 50)

    try:
        result = analyse_transaction(sample_transaction)
        print(result)
        print("=" * 50)
        print("SUCCESS: Gemini AI integration working!")

    except Exception as error:
        print("ERROR:", type(error).__name__)
        print("Check API access, model availability and quota.")