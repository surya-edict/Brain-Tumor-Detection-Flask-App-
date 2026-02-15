import unittest
import os
from PIL import Image
import io
from app import get_prediction, preprocess_image, LABELS

class TestBrainTumorApp(unittest.TestCase):
    def test_prediction_output(self):
        # Use a test image
        img_path = 'Brain-Tumor-Test-Images/1.jpg'
        if not os.path.exists(img_path):
            self.skipTest(f"Test image not found at {img_path}")

        with open(img_path, 'rb') as f:
            img_bytes = f.read()

        try:
            class_id, class_name = get_prediction(img_bytes)
            print(f"Prediction: ID={class_id}, Name={class_name}")

            self.assertIsInstance(class_id, str)
            self.assertIsInstance(class_name, str)
            self.assertIn(class_name, LABELS)
        except RuntimeError as e:
            self.fail(f"Prediction failed with error: {e}")

    def test_preprocess(self):
         img_path = 'Brain-Tumor-Test-Images/1.jpg'
         if not os.path.exists(img_path):
            self.skipTest(f"Test image not found at {img_path}")

         with open(img_path, 'rb') as f:
            img_bytes = f.read()

         tensor = preprocess_image(img_bytes)
         print(f"Tensor shape: {tensor.shape}")
         self.assertEqual(len(tensor.shape), 4) # [Batch, C, H, W]

    def test_grayscale_image(self):
        # Create a dummy grayscale image
        img = Image.new('L', (100, 100))
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        img_bytes = buf.getvalue()

        # This should convert to 3 channels if implemented correctly
        try:
             tensor = preprocess_image(img_bytes)
             print(f"Grayscale Tensor shape: {tensor.shape}")
             # Expect 3 channels for ResNet
             self.assertEqual(tensor.shape[1], 3)
        except Exception as e:
             self.fail(f"Grayscale image processing failed or incorrect shape: {e}")

if __name__ == '__main__':
    unittest.main()
