import logging
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizer

from batching_scheduler.utils.config import ServerConfig

logger = logging.getLogger(__name__)


class ModelManager:
    """
    Manages the lifecycle of the Hugging Face model and tokenizer.

    This class handles the downloading, loading, and configuration of the
    ML model and its tokenizer.
    """

    def __init__(self, config: ServerConfig):
        self.config = config
        self.model: Optional[PreTrainedModel] = None
        self.tokenizer: Optional[PreTrainedTokenizer] = None

    def load_model(self):
        """
        Downloads and loads the model and tokenizer from Hugging Face Hub.
        """
        logger.info(f"Loading model: {self.config.model_name}...")
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.tokenizer_name or self.config.model_name,
            revision=self.config.tokenizer_revision,
            trust_remote_code=self.config.trust_remote_code,
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            revision=self.config.model_revision,
            trust_remote_code=self.config.trust_remote_code,
            dtype=torch.float32 if self.config.device.startswith("cpu") else torch.float16,
        )

        # Move model to the specified device
        if self.model:
            self.model.to(self.config.device)
            logger.info(f"Model loaded successfully on device: {self.config.device}")
        else:
            raise RuntimeError("Failed to load the model.")

    def get_model(self) -> PreTrainedModel:
        """Returns the loaded model instance."""
        if not self.model:
            raise RuntimeError("Model has not been loaded. Call load_model() first.")
        return self.model

    def get_tokenizer(self) -> PreTrainedTokenizer:
        """Returns the loaded tokenizer instance."""
        if not self.tokenizer:
            raise RuntimeError("Tokenizer has not been loaded. Call load_model() first.")
        return self.tokenizer

