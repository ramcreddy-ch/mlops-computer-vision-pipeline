"""
Image Preprocessing Module

Standard image preprocessing for CV models.
"""

import numpy as np
from PIL import Image
from pathlib import Path
from typing import Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ImagePreprocessor:
    """
    Preprocesses images for model input.
    
    Handles:
    - Resizing
    - Normalization
    - Augmentation
    """
    
    def __init__(
        self,
        target_size: Tuple[int, int] = (224, 224),
        normalize: bool = True,
        mean: Tuple[float, ...] = (0.485, 0.456, 0.406),
        std: Tuple[float, ...] = (0.229, 0.224, 0.225),
    ):
        self.target_size = target_size
        self.normalize = normalize
        self.mean = np.array(mean)
        self.std = np.array(std)
    
    def load_image(self, path: str) -> Image.Image:
        """Load image from path."""
        return Image.open(path).convert("RGB")
    
    def resize(self, image: Image.Image) -> Image.Image:
        """Resize image to target size."""
        return image.resize(self.target_size, Image.Resampling.BILINEAR)
    
    def to_array(self, image: Image.Image) -> np.ndarray:
        """Convert PIL image to numpy array."""
        return np.array(image, dtype=np.float32) / 255.0
    
    def normalize_array(self, array: np.ndarray) -> np.ndarray:
        """Apply ImageNet normalization."""
        return (array - self.mean) / self.std
    
    def preprocess(self, image_path: str) -> np.ndarray:
        """
        Full preprocessing pipeline.
        
        Args:
            image_path: Path to image file
        
        Returns:
            Preprocessed array ready for model
        """
        image = self.load_image(image_path)
        image = self.resize(image)
        array = self.to_array(image)
        
        if self.normalize:
            array = self.normalize_array(array)
        
        # CHW format for PyTorch
        array = array.transpose(2, 0, 1)
        
        return array
    
    def preprocess_batch(
        self,
        image_paths: list[str]
    ) -> np.ndarray:
        """Preprocess a batch of images."""
        batch = [self.preprocess(path) for path in image_paths]
        return np.stack(batch)


if __name__ == "__main__":
    preprocessor = ImagePreprocessor()
    # Demo with random image
    print(f"Target size: {preprocessor.target_size}")
