
from PIL import Image
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer
import torch
import random

# Synthetic data (replace with actual image loading and processing)
# For demonstration, we'll use placeholder images and captions
image_paths = ["image1.jpg", "image2.jpg", "image3.jpg"]  # Replace with actual paths
# Create dummy image files (optional, for a fully runnable example)
for path in image_paths:
    try:
        img = Image.new('RGB', (100, 100), color = 'white')
        img.save(path)
    except FileNotFoundError:
        print("Warning: Could not create dummy image files. Ensure write permissions.")
        break

# Sample humorous captions (expand this list significantly)
humorous_captions = [
    "Me trying to adult.",
    "My brain has too many tabs open.",
    "Is it Friday yet?",
    "I need a six-month vacation, twice a year.",
    "Reality called, so I hung up.",
    "I'm not lazy, I'm on energy-saving mode.",
    "Sarcasm falls out of my mouth like stupidity falls out of yours.",
    "I followed my heart, and it led me to the fridge.",
    "I'm not sure what's tighter, my jeans or my budget.",
    "My therapist told me to embrace my mistakes. So, I'm hugging myself right now.",
]

# Load pre-trained model and processor
model_name = "nlpconnect/vit-gpt2-image-captioning" #A smaller model
model = VisionEncoderDecoderModel.from_pretrained(model_name)
feature_extractor = ViTImageProcessor.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

model.eval()
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

max_length = 16
num_beams = 4
gen_kwargs = {"max_length": max_length, "num_beams": num_beams}

def predict_caption(image_path):
    """Generates a caption for a given image."""
    try:
        image = Image.open(image_path)
    except FileNotFoundError:
        return "Error: Image not found."
    except Exception as e:
        return f"Error: Could not open image. {e}"

    if image.mode != "RGB":
        image = image.convert(mode="RGB")

    pixel_values = feature_extractor(images=[image], return_tensors="pt").pixel_values
    pixel_values = pixel_values.to(device)

    output_ids = model.generate(pixel_values, **gen_kwargs)

    preds = tokenizer.batch_decode(output_ids, skip_special_tokens=True)
    return preds[0].strip()

def memeify(image_path):
    """Combines a generated caption with a humorous caption."""
    generated_caption = predict_caption(image_path)
    humorous_caption = random.choice(humorous_captions)
    return f"{generated_caption}. {humorous_caption}"

# Example usage (replace with your image paths)
for image_path in image_paths:
    meme_caption = memeify(image_path)
    print(f"Image: {image_path}\nMeme Caption: {meme_caption}\n")