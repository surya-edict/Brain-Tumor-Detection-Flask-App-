# Brain Tumor Detection (End-to-End)

## Introduction

This project is a **Flask web application** for detecting brain tumors from MRI images using a deep learning model built with **PyTorch**. Users can upload MRI images through the app, and the model will classify them as one of four categories: **None**, **Meningioma**, **Glioma**, and **Pitutary**. The goal of this project is to provide an intuitive interface for medical professionals to quickly identify potential brain tumors.

## Project Overview

This end-to-end project consists of:
1. **Model Building**: Uses a **ResNet50** model using **PyTorch** to classify the MRI images.
2. **Flask Web Application**: Develop a Flask app for user interaction, allowing image uploads for tumor detection.
3. **Prediction**: Provide real-time predictions through the Flask web app.

## Model Download and Directory Structure

### Pretrained Model:
You can download the pretrained model from the following link:
[Brain Tumor Detection Model](https://drive.google.com/file/d/1LJG_ITCWWtriLC5NPrWxIDwekWbhU_Rj/view?usp=sharing)

### Directory Structure:
```
Brain-Tumor-Detection/
│
├── models/                 # Directory for the pretrained model
│   ├── bt_resnet50_model.pt # Pretrained PyTorch model (download required)
│   └── README.md
│
├── static/                 # CSS, JS, and images for the Flask web app
├── templates/              # HTML templates for the Flask app
├── Brain-Tumor-Test-Images/ # Sample images for testing
├── app.py                  # Main Flask application
├── README.md                   # Project documentation
└── requirements.txt            # List of required Python packages
```

## Setup Instructions

### Step 1: Create a Virtual Environment

Create a virtual environment to isolate the dependencies for this project.

```bash
# For Windows
python -m venv venv
venv\Scripts\activate

# For macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 2: Install Required Libraries

Install the dependencies listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

### Step 3: Download the Pretrained Model

Download the pretrained model from [this link](https://drive.google.com/file/d/1LJG_ITCWWtriLC5NPrWxIDwekWbhU_Rj/view?usp=sharing) and place it in the `models/` directory as `bt_resnet50_model.pt`.

### Step 4: Running the Flask App

To start the Flask web app, run the `app.py` file:

```bash
python app.py
```

The app will be hosted at `http://127.0.0.1:5000/`. You can open the URL in your browser and upload MRI images to receive predictions.

## Flask Web Application Features

- **Image Upload**: Users can upload MRI images through the web interface.
- **Tumor Detection**: The uploaded image is fed into the model to predict the type of tumor.
- **Result Display**: The result is displayed on the same page.

## Model Architecture

The model used in this project is a **ResNet50** (Residual Network) built using **PyTorch**, initialized with ImageNet weights and fine-tuned for brain tumor classification.

## Data Preprocessing

To ensure the model performs optimally, the following preprocessing steps are applied:
- **Resizing**: Images are resized to 512x512 pixels.
- **Conversion to Tensor**: Images are converted to PyTorch tensors.

## Future Enhancements

- **Integration with Cloud Platforms**: Deploy the app on Heroku or AWS for wider accessibility.
- **Mobile Application**: Develop a mobile app to upload MRI images and get predictions on the go.
