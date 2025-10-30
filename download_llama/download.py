from transformers import AutoModelForCausalLM, AutoTokenizer
# - AutoModelForCausalLM: Used to load a model architecture suitable for causal language modeling (text generation).
# - AutoTokenizer: Used to load the tokenizer associated with the model.

from huggingface_hub import hf_hub_download
# to download individual files from a Hugging Face repository.

from logging_config import logger
import os


def download(model_name, save_directory):
    logger.info(f"Downloading {model_name}...")

    save_directory = save_directory

    os.makedirs(save_directory, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name,
                                              local_files_only=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        local_files_only=False,
        trust_remote_code=True
    )
    # Loads the Causal Language Model itself.
    # 'trust_remote_code=True' is used when the model requires custom code (e.g., in its configuration) to be executed, which is often the case for newer or less conventional architectures.

    model.save_pretrained(save_directory) # Saves the downloaded model's weights and configuration files to the specified local directory.
    tokenizer.save_pretrained(save_directory) # Saves the downloaded tokenizer's files to the specified local directory.

    logger.info(f"{model_name} downloaded.")

    return None


def download_llama_3_1_8b(model_name, save_directory):
    model_files = [
        "config.json",
        "generation_config.json",
        'model-00001-of-00004.safetensors',
        'model-00002-of-00004.safetensors',
        'model-00003-of-00004.safetensors',
        'model-00004-of-00004.safetensors',
        'model.safetensors.index.json',
        'special_tokens_map.json',
        'tokenizer.json',
        "tokenizer_config.json"
    ]
    # Defines an explicit list of all the individual files that constitute the Llama 3.1 8B model and its tokenizer. This approach is used when direct loading via 'from_pretrained' is difficult or when only specific files are needed.

    for file in model_files:
        hf_hub_download(repo_id=model_name, filename=file, local_dir=save_directory)
    # Downloads each specific file from the Hugging Face repository (repo_id=model_name) and places it directly into the local directory (local_dir=save_directory).

    return None
