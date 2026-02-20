"""
DeepSeek 1.3B Fine-Tuning Script for AWS SageMaker (v3)
Optimized for ml.g5.xlarge (1x A10G 24GB GPU)
"""

# Ensure compatible versions are installed
import subprocess
import sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
    "transformers>=4.36.0", "peft>=0.7.0", "bitsandbytes>=0.41.0",
    "datasets>=2.16.0", "accelerate>=0.25.0", "scipy", "trl"])

import os
import json
import argparse
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

def parse_args():
    parser = argparse.ArgumentParser()

    # SageMaker environment variables
    parser.add_argument('--model_dir', type=str, default=os.environ.get('SM_MODEL_DIR', '/opt/ml/model'))
    parser.add_argument('--train_dir', type=str, default=os.environ.get('SM_CHANNEL_TRAIN', '/opt/ml/input/data/train'))
    parser.add_argument('--output_dir', type=str, default='/opt/ml/output')

    # Training hyperparameters
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--learning_rate', type=float, default=2e-4)
    parser.add_argument('--max_seq_length', type=int, default=2048)
    parser.add_argument('--lora_r', type=int, default=16)
    parser.add_argument('--lora_alpha', type=int, default=32)

    return parser.parse_args()

def load_training_data(data_dir):
    """Load training data from S3"""
    data_path = os.path.join(data_dir, 'training_data.json')

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Training data not found at {data_path}")

    dataset = load_dataset('json', data_files=data_path, split='train')
    return dataset

def create_prompt(instruction, response):
    """Format training examples"""
    return f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Response:
{response}"""

def main():
    args = parse_args()

    print("=" * 60)
    print("🚀 DeepSeek 1.3B Fine-Tuning on AWS SageMaker (Fixed)")
    print("=" * 60)
    print(f"Model output: {args.model_dir}")
    print(f"Training data: {args.train_dir}")
    print(f"Batch size: {args.batch_size}")
    print(f"Epochs: {args.epochs}")
    print(f"Learning rate: {args.learning_rate}")
    print("=" * 60)

    # Load model and tokenizer
    print("\n📥 Loading DeepSeek Coder 1.3B...")
    model_name = "deepseek-ai/deepseek-coder-1.3b-instruct"

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Configure 4-bit quantization PROPERLY
    print("\n⚙️ Configuring 4-bit quantization...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4"
    )

    # Load model with quantization config
    print("\n📥 Loading model with quantization...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        quantization_config=bnb_config,  # Pass config object, not dict
        device_map="auto",
        torch_dtype=torch.float16
    )

    # Prepare for training
    model = prepare_model_for_kbit_training(model)

    # Configure LoRA
    print("\n🔧 Adding LoRA adapters...")
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                       "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Load training data
    print("\n📊 Loading training data...")
    dataset = load_training_data(args.train_dir)

    # Format dataset
    def format_function(examples):
        texts = []
        for i in range(len(examples['instruction'])):
            text = create_prompt(
                examples['instruction'][i],
                examples['output'][i]
            )
            texts.append(text)
        return tokenizer(texts, truncation=True, max_length=args.max_seq_length, padding="max_length")

    print("\n🔄 Formatting dataset...")
    tokenized_dataset = dataset.map(
        format_function,
        batched=True,
        remove_columns=dataset.column_names
    )

    print(f"📈 Training on {len(tokenized_dataset)} examples")

    # Training arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        learning_rate=args.learning_rate,
        fp16=True,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        optim="paged_adamw_8bit",
        warmup_steps=10,
        lr_scheduler_type="cosine",
        report_to="none",
        gradient_checkpointing=True,
        max_grad_norm=0.3
    )

    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False
    )

    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
    )

    # Train
    print("\n🏋️  Starting training...")
    print("-" * 60)
    trainer.train()

    # Save model
    print("\n💾 Saving model...")
    model.save_pretrained(args.model_dir)
    tokenizer.save_pretrained(args.model_dir)

    # Try to merge and save full model (may fail due to memory)
    try:
        print("\n📦 Attempting to merge LoRA weights...")
        merged_model = model.merge_and_unload()
        merged_model.save_pretrained(os.path.join(args.model_dir, "merged"))
        tokenizer.save_pretrained(os.path.join(args.model_dir, "merged"))
        print("✅ Merged model saved successfully!")
    except Exception as e:
        print(f"⚠️ Could not merge model (normal for large models): {e}")
        print("LoRA adapters saved separately - can be merged later on a larger machine")

    print("\n✅ Training complete!")
    print(f"Model saved to: {args.model_dir}")

if __name__ == "__main__":
    main()