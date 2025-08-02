import os
import requests
from PIL import Image
from io import BytesIO
from pathlib import Path


HF_API_KEY = "hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
MODEL_ID = "nlpconnect/vit-gpt2-image-captioning"
API_URL = f"https://api-inference.huggingface.co/models/{MODEL_ID}"

HEADERS = {"Authorization": f"Bearer {HF_API_KEY}"}

def query_image_caption(image_path):
    with open(image_path, "rb") as f:
        img_bytes = f.read()
    response = requests.post(API_URL, headers=HEADERS, data=img_bytes)
    response.raise_for_status()
    result = response.json()
    return result[0]["generated_text"]

def is_image_file(file_path):
    valid_ext = {".png", ".jpg", ".jpeg", ".bmp"}
    return file_path.suffix.lower() in valid_ext

def main():
    folder = input("Enter the image folder path: ").strip()
    folder_path = Path(folder)

    if not folder_path.exists() or not folder_path.is_dir():
        print("Invalid folder path.")
        return

    output_file = folder_path / "captions_summary.txt"
    with open(output_file, "w", encoding="utf-8") as out:
        for file in folder_path.iterdir():
            if is_image_file(file):
                print(f"Processing: {file.name}")
                try:
                    caption = query_image_caption(file)
                    out.write(f"{file.name}: {caption}\n")
                except Exception as e:
                    print(f"Failed to process {file.name}: {e}")
    print(f"Captions saved to {output_file}")

if __name__ == "__main__":
    main()
