from typing import Any, Dict, List
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model, TaskType


def apply_lora_to_decoder(
    model: nn.Module,
    r: int = 16,
    alpha: int = 32,
    dropout: float = 0.05,
    target_modules: List[str] = None
) -> nn.Module:
    """Apply PEFT LoRA adapter to the Seq2Seq LM decoder.
    
    Args:
        model: Hugging Face Seq2Seq model (e.g. T5ForConditionalGeneration).
        r: LoRA attention rank.
        alpha: LoRA scaling parameter.
        dropout: LoRA dropout probability.
        target_modules: List of module names to target (e.g. ['q', 'v'] or ['q', 'v', 'k', 'o']).
        
    Returns:
        PEFT wrapped model with LoRA parameters trainable.
    """
    if target_modules is None:
        target_modules = ["q", "v"]

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=target_modules,
        bias="none",
    )
    
    peft_model = get_peft_model(model, lora_config)
    peft_model.print_trainable_parameters()
    return peft_model
