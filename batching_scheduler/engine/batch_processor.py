import torch
from typing import List, Dict, Any
from transformers import PreTrainedModel, PreTrainedTokenizer

from batching_scheduler.engine.model_manager import ModelManager
from batching_scheduler.server.request import Request


class BatchProcessor:
    """
    Handles the processing of a batch of requests.

    This class is responsible for tokenization, model inference, and
    detokenization for a given batch.
    """

    def __init__(self, model_manager: ModelManager):
        self.model_manager = model_manager
        self.model: PreTrainedModel = model_manager.get_model()
        self.tokenizer: PreTrainedTokenizer = model_manager.get_tokenizer()
        self.device = self.model.device

        # Ensure tokenizer has a padding token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def process_batch(self, batch: List[Request]) -> List[Dict[str, Any]]:
        """
        Processes a batch of inference requests.

        Args:
            batch: A list of request objects. Each request is expected
                   to have a "prompt" key in its `request_data`.

        Returns:
            A list of response dictionaries, each containing the generated text.
        """
        prompts = [req.request_data["prompt"] for req in batch]

        # Tokenize and pad the batch
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,  # A reasonable max length
        )

        # Move inputs to the same device as the model
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Generate outputs
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=50,  # Configurable generation parameter
                pad_token_id=self.tokenizer.pad_token_id,
            )

        # Decode and format the results
        decoded_outputs = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)

        results = []
        for i, output_text in enumerate(decoded_outputs):
            # Remove the original prompt from the output
            generated_text = output_text[len(prompts[i]):]
            results.append({"generated_text": generated_text.strip()})

        return results
