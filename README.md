# Product Classification AI - Streamlit Frontend

A beautiful web interface for the product classification AI model that can identify different types of products including phones, watches, smart watches, steel watches, and water bottles.

## Features

- 🎨 Modern and intuitive user interface
- 📤 Easy image upload functionality
- 🤖 Real-time AI predictions
- 📊 Confidence score visualization for all categories
- 🎯 High accuracy product classification

## Supported Products

- 📱 Phone
- ⌚ Smart Watch
- 🕰️ Steel Watch
- ⌚ Watch
- 🍶 Water Bottle

## Prerequisites

- Python 3.7 or higher
- The trained model file: `product_resnet.pth` (must be in the same directory)

## Installation

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

1. Make sure `product_resnet.pth` is in the same directory as `app.py`

2. Run the Streamlit app:
```bash
streamlit run app.py
```

3. Your browser will automatically open with the application (usually at http://localhost:8501)

4. Upload an image of a product and see the AI prediction!

## How It Works

The application uses a ResNet18 deep learning model trained on product images. When you upload an image:

1. The image is preprocessed (resized to 224x224 and normalized)
2. The model analyzes the image
3. Returns the predicted product category with confidence scores
4. Displays detailed confidence percentages for all categories

## Model Details

- **Architecture**: ResNet18 (pre-trained on ImageNet, fine-tuned for product classification)
- **Input Size**: 224x224 pixels
- **Output Classes**: 5 product categories
- **Framework**: PyTorch

## Notes

- For best results, upload clear images with the product clearly visible
- Supported image formats: JPG, JPEG, PNG
- The model works on CPU, no GPU required for inference

## Troubleshooting

If you encounter any issues:

1. Make sure all dependencies are installed: `pip install -r requirements.txt`
2. Verify that `product_resnet.pth` is in the same directory as `app.py`
3. Check that your Python version is 3.7 or higher
4. If the app doesn't open automatically, navigate to http://localhost:8501 in your browser

---

Made with ❤️ using Streamlit and PyTorch

