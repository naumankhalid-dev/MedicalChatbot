# Step 0: Load environment variables
from dotenv import load_dotenv

load_dotenv()

# Step 1: Setup GROQ API key
import os

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if GROQ_API_KEY is None:
    raise ValueError("GROQ_API_KEY not found. Check your .env file")

# Step 2: Convert image to required format
import base64


def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


# Step 3: Setup Multimodal LLM
from groq import Groq

# Vision-capable model (FREE on Groq)
MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"


def analyze_image_with_query(query, image_path):
    encoded_image = encode_image(image_path)

    client = Groq(api_key=GROQ_API_KEY)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": query},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{encoded_image}"},
                },
            ],
        }
    ]

    response = client.chat.completions.create(model=MODEL, messages=messages)

    return response.choices[0].message.content


# ✅ Test run (optional)
if __name__ == "__main__":
    result = analyze_image_with_query(
        query="Is there something wrong with my face?", image_path="acne.jpg"
    )
    print(result)
