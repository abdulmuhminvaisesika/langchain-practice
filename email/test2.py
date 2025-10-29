import requests

# Config
BASE_URL = "https://studio.slingo.ai/be/v1"
API_KEY = "dataset-8qXEqWKZOfxYLEwApMAGcLQI"
DATASET_ID = "255c8751-b7b3-475e-8fa1-ad04346872fd"
DOCUMENT_ID = "14aa9748-6e7f-4bad-8121-a66db7428709"

# Endpoint
url = f"{BASE_URL}/datasets/{DATASET_ID}/documents/{DOCUMENT_ID}/upload-file"

# Headers
headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json"
}

# API Call
response = requests.get(url, headers=headers)

if response.status_code == 200:
    data = response.json()
    print("✅ File Info Retrieved")
    print("File Name:", data.get("name"))
    print("File Type:", data.get("extension"))
    print("Preview URL:", data.get("url"))
    print("Download URL:", data.get("download_url"))
else:
    print("❌ Error:", response.status_code, response.text)
