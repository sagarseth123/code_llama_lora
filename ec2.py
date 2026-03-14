import torch
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    BitsAndBytesConfig
)
from peft import get_peft_model, LoraConfig
import bitsandbytes as bnb
import evaluate
import numpy as np
# from data_preprocessing import DataPreprocessor
import json
import os




#  data_preprocessing.py
"""
Data preprocessing for CodeLlama fine-tuning

Key concepts:
1. Tokenization: Converting text to numerical tokens
2. Input formatting: Structuring prompts for instruction-following
3. Sequence length handling: Managing input/output length limits
4. Data validation: Ensuring quality and consistency
"""

import os

# --- Custom Causal LM Data Collator ---
from dataclasses import dataclass
from typing import List, Dict, Any

@dataclass
class CausalLMCollator:
    """Pads variable length input_ids and labels for causal LM training.
    Assumes labels already have -100 where loss should be ignored (e.g. prompt tokens).
    """
    tokenizer: AutoTokenizer
    pad_to_multiple_of: int | None = 8
    label_pad_token_id: int = -100

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        # Extract lists
        input_ids = [f["input_ids"] for f in features]
        labels = [f["labels"] for f in features]

        max_len = max(len(x) for x in input_ids)
        if self.pad_to_multiple_of:
            if max_len % self.pad_to_multiple_of != 0:
                max_len = ((max_len // self.pad_to_multiple_of) + 1) * self.pad_to_multiple_of

        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0

        padded_inputs = []
        padded_labels = []
        attention_masks = []
        for inp, lab in zip(input_ids, labels):
            pad_len = max_len - len(inp)
            padded_inputs.append(inp + [pad_id] * pad_len)
            # For labels: pad with label_pad_token_id
            padded_labels.append(lab + [self.label_pad_token_id] * pad_len)
            attention_masks.append([1] * len(inp) + [0] * pad_len)

        import torch
        batch = {
            "input_ids": torch.tensor(padded_inputs, dtype=torch.long),
            "labels": torch.tensor(padded_labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_masks, dtype=torch.long)
        }
        return batch
import multiprocessing

# Fix for macOS multiprocessing issues
if __name__ == "__main__":
    multiprocessing.set_start_method('spawn', force=True)

import json
import pandas as pd
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer
import re

class DataPreprocessor:
    def __init__(self, model_name="codellama/CodeLlama-7b-Instruct-hf", max_input_length=318, max_target_length=256):
        """
        Initialize the preprocessor
        
        Args:
            model_name: The model to use for tokenization
            max_input_length: Maximum length for input sequences
            max_target_length: Maximum length for target sequences
        
        Why these parameters:
        - model_name: Different models have different tokenizers
        - max_input/target_length: T5 models have attention limitations
        """
        print("🔧 INITIALIZING DATA PREPROCESSOR")
        print(f"   📦 Loading tokenizer for model: {model_name}")
        print(f"   📏 Max input length: {max_input_length} tokens")
        print(f"   📏 Max target length: {max_target_length} tokens")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.max_input_length = max_input_length
        self.max_target_length = max_target_length
        
        # Add JSON-specific tokens to preserve structure
        json_tokens = ['{', '}', '[', ']', '"query":', '"bool":', '"must":', '"filter":', '"range":', '"term":', '"match":']
        num_added = self.tokenizer.add_tokens(json_tokens)
        print(f"   🔧 Added {num_added} JSON structure tokens to vocabulary")
        
        print(f"   ✅ Tokenizer loaded! Vocab size: {len(self.tokenizer)}")
        print(f"   🔤 Special tokens: PAD={self.tokenizer.pad_token}, EOS={self.tokenizer.eos_token}")
        print("   💡 DATA FLOW: Raw text → Tokenizer → Numerical tokens for model")
        
    def load_data(self, train_path, test_path):
        """
        Load and initial validation of data
        
        Why we validate:
        - Ensure data consistency
        - Catch potential issues early
        - Understand data distribution
        """
        print("\n📁 LOADING DATASET FILES")
        print(f"   📄 Training data path: {train_path}")
        print(f"   📄 Test data path: {test_path}")
        
        with open(train_path, 'r') as f:
            train_data = json.load(f)
        
        with open(test_path, 'r') as f:
            test_data = json.load(f)
            
        print(f"   ✅ Training samples loaded: {len(train_data)}")
        print(f"   ✅ Test samples loaded: {len(test_data)}")
        
        # Show sample structure
        if train_data:
            sample = train_data[0]
            print(f"\n   🔍 SAMPLE DATA STRUCTURE:")
            print(f"      📝 NLQ: {sample['NLQ'][:100]}...")
            print(f"      🏷️  Domain: {sample['domain']}")
            print(f"      🗺️  Mapping exists: {'mapping' in sample}")
            print(f"      🔍 Query type: {type(sample['query'])}")
        
        # Analyze data structure
        self._analyze_data(train_data)
        
        print("   💡 DATA FLOW: JSON files → Python dictionaries → Ready for processing")
        return train_data, test_data
    
    def _analyze_data(self, data):
        """
        Analyze the dataset structure and statistics
        
        Why this matters:
        - Understand domain distribution
        - Check for data imbalances
        - Identify potential preprocessing needs
        """
        print("\n📊 ANALYZING DATASET STATISTICS")
        
        domains = {}
        nlq_lengths = []
        query_lengths = []
        
        for item in data:
            domain = item.get('domain', 'unknown')
            domains[domain] = domains.get(domain, 0) + 1
            
            nlq_lengths.append(len(item['NLQ'].split()))
            query_lengths.append(len(str(item['query']).split()))
        
        print("\n=== 📈 DATASET ANALYSIS RESULTS ===")
        print(f"   🌍 Unique domains: {len(domains)}")
        print(f"   📏 Average NLQ length: {sum(nlq_lengths)/len(nlq_lengths):.2f} words")
        print(f"   📏 Average query length: {sum(query_lengths)/len(query_lengths):.2f} words")
        print(f"   📐 Max NLQ length: {max(nlq_lengths)} words")
        print(f"   📐 Max query length: {max(query_lengths)} words")
        
        print("\n   🏆 TOP 5 DOMAINS BY FREQUENCY:")
        for domain, count in sorted(domains.items(), key=lambda x: x[1], reverse=True)[:5]:
            percentage = (count / len(data)) * 100
            print(f"      🔹 {domain}: {count} samples ({percentage:.1f}%)")
        
        # Check for potential issues
        long_nlqs = sum(1 for length in nlq_lengths if length > 50)
        long_queries = sum(1 for length in query_lengths if length > 50)
        
        print(f"\n   ⚠️  POTENTIAL ISSUES:")
        print(f"      📝 Long NLQs (>50 words): {long_nlqs} samples")
        print(f"      🔍 Long queries (>50 words): {long_queries} samples")
        print("   💡 DATA FLOW: Raw data → Statistical analysis → Insights for preprocessing")
    
    def create_prompt(self, nlq, domain, mapping_meta):
        """
        Create instruction-following prompts for codelama
        
        Why this format:
        - CodeLlama is trained on instruction-following tasks
        - Clear task description improves performance
        - Context helps with domain-specific translations
        """
        prompt = f"""Convert the following natural language query to an Elasticsearch query.

Domain: {domain}
Context: {mapping_meta if mapping_meta else 'General data query'}

Natural Language Query: {nlq}

Elasticsearch Query:"""
        
        # Print sample prompts for first few calls (debugging)
        if not hasattr(self, '_prompt_samples_shown'):
            self._prompt_samples_shown = 0
        
        if self._prompt_samples_shown < 2:
            print(f"\n   🔧 SAMPLE PROMPT #{self._prompt_samples_shown + 1}:")
            print(f"      📝 Input NLQ: {nlq[:80]}...")
            print(f"      🏷️  Domain: {domain}")
            print(f"      📄 Prompt length: {len(prompt)} characters")
            print("      💡 DATA FLOW: NLQ + Domain + Context → Structured instruction prompt")
            self._prompt_samples_shown += 1
        
        return prompt
    
    def validate_and_format_json(self, query_obj):
        """
        Validate and format query object to ensure proper JSON structure
        
        This function ensures that:
        1. JSON structure is preserved with proper braces
        2. String formatting is consistent
        3. No syntax errors in the output
        """
        try:
            if isinstance(query_obj, str):
                # Try to parse string as JSON
                try:
                    parsed = json.loads(query_obj)
                    return json.dumps(parsed, separators=(',', ':'))
                except json.JSONDecodeError:
                    # Try to evaluate as Python dict
                    try:
                        parsed = eval(query_obj)
                        return json.dumps(parsed, separators=(',', ':'))
                    except:
                        return query_obj
            else:
                # Convert dict/object to JSON string
                return json.dumps(query_obj, separators=(',', ':'))
        except Exception as e:
            print(f"   ⚠️  JSON formatting error: {e}")
            return str(query_obj)
    
    def preprocess_function(self, examples):
        """
        Tokenize and prepare data for training
        
        Key concepts:
        1. Truncation: Handle sequences longer than max_length
        2. Padding: Ensure consistent batch sizes
        3. Attention masks: Tell model which tokens to pay attention to
        
        Why these settings:
        - truncation=True: Prevents memory issues with long sequences
        - padding=False: We'll pad dynamically during training (more efficient)
        - return_tensors="pt": Return PyTorch tensors
        """
        print(f"\n🔄 PREPROCESSING BATCH OF {len(examples['NLQ'])} EXAMPLES (causal LM formatting)")
        
        input_id_seqs = []
        label_id_seqs = []
        prompt_lengths = []
        target_lengths = []
        
        eos_id = self.tokenizer.eos_token_id
        
        for i in range(len(examples['NLQ'])):
            # 1. Build prompt
            prompt = self.create_prompt(
                examples['NLQ'][i],
                examples['domain'][i],
                examples['mapping_meta'][i]
            )
            # 2. Format target JSON
            target_text = self.validate_and_format_json(examples['query'][i])
            
            # 3. Tokenize separately WITHOUT padding, keep control over lengths
            prompt_ids = self.tokenizer.encode(
                prompt,
                add_special_tokens=False,
                truncation=True,
                max_length=self.max_input_length
            )
            target_ids = self.tokenizer.encode(
                target_text,
                add_special_tokens=False,
                truncation=True,
                max_length=self.max_target_length
            )
            
            # 4. Concatenate for causal LM; add EOS if available and not already present
            suffix = []
            if eos_id is not None:
                if len(target_ids) == 0 or target_ids[-1] != eos_id:
                    suffix = [eos_id]
            input_ids = prompt_ids + target_ids + suffix
            
            # 5. Labels: mask prompt tokens with -100 so loss only on target
            labels = [-100] * len(prompt_ids) + target_ids + suffix
            
            input_id_seqs.append(input_ids)
            label_id_seqs.append(labels)
            prompt_lengths.append(len(prompt_ids))
            target_lengths.append(len(target_ids))
        
        # Debug stats
        if input_id_seqs:
            print("   📊 LENGTH STATS (tokens):")
            print(f"      � Prompt min/max/avg: {min(prompt_lengths)}/{max(prompt_lengths)}/{sum(prompt_lengths)/len(prompt_lengths):.1f}")
            print(f"      � Target min/max/avg: {min(target_lengths)}/{max(target_lengths)}/{sum(target_lengths)/len(target_lengths):.1f}")
            total_lengths = [len(s) for s in input_id_seqs]
            print(f"      🔹 Combined min/max/avg: {min(total_lengths)}/{max(total_lengths)}/{sum(total_lengths)/len(total_lengths):.1f}")
            print("   💡 DATA FLOW: prompt + target → concat → mask prompt in labels → causal LM ready")
        
        return {"input_ids": input_id_seqs, "labels": label_id_seqs}
    
    def prepare_datasets(self, train_data, test_data):
        """
        Convert data to Hugging Face Dataset format
        
        Why Hugging Face Datasets:
        - Efficient data loading and caching
        - Automatic batching and shuffling
        - Memory mapping for large datasets
        - Seamless integration with transformers
        """
        print("\n🗂️  PREPARING HUGGING FACE DATASETS")
        
        # Convert to format expected by datasets library
        def convert_format(data):
            formatted = {
                'NLQ': [],
                'domain': [],
                'mapping_meta': [],
                'query': []
            }
            
            for item in data:
                formatted['NLQ'].append(item['NLQ'])
                formatted['domain'].append(item['domain'])
                formatted['mapping_meta'].append(str(item['mapping']))
                
                # Convert all queries to consistent string format to avoid PyArrow type conflicts
                query = item['query']
                try:
                    if isinstance(query, str):
                        # Try to parse and re-format as JSON string
                        try:
                            parsed = json.loads(query)
                            query_str = json.dumps(parsed, separators=(',', ':'))
                        except json.JSONDecodeError:
                            # Try to evaluate as Python dict and convert to JSON
                            try:
                                parsed = eval(query)
                                query_str = json.dumps(parsed, separators=(',', ':'))
                            except:
                                # Keep as string if all parsing fails
                                query_str = str(query)
                    elif isinstance(query, (dict, list)):
                        # Convert dict/list to JSON string
                        query_str = json.dumps(query, separators=(',', ':'))
                    else:
                        # Convert any other type to string
                        query_str = str(query)
                    
                    formatted['query'].append(query_str)
                except Exception as e:
                    print(f"   ⚠️  Error processing query {len(formatted['query'])}: {e}")
                    # Fallback to string representation
                    formatted['query'].append(str(query))
            
            return formatted
        
        print("   🔄 Converting training data format...")
        train_formatted = convert_format(train_data)
        print("   🔄 Converting test data format...")
        test_formatted = convert_format(test_data)
        
        print(f"   ✅ Training data formatted: {len(train_formatted['NLQ'])} samples")
        print(f"   ✅ Test data formatted: {len(test_formatted['NLQ'])} samples")
        
        # Debug: Check data types to ensure consistency
        print("   🔍 Checking data type consistency...")
        train_query_types = set(type(q).__name__ for q in train_formatted['query'][:10])
        test_query_types = set(type(q).__name__ for q in test_formatted['query'][:10])
        print(f"      📊 Training query types (sample): {train_query_types}")
        print(f"      📊 Test query types (sample): {test_query_types}")
        
        # Show sample query formats
        if train_formatted['query']:
            print(f"      🔍 Sample training query: {train_formatted['query'][0][:100]}...")
        if test_formatted['query']:
            print(f"      🔍 Sample test query: {test_formatted['query'][0][:100]}...")
        
        # Create datasets
        print("   📦 Creating Hugging Face Dataset objects...")
        train_dataset = Dataset.from_dict(train_formatted)
        test_dataset = Dataset.from_dict(test_formatted)
        
        print(f"   📊 Dataset info:")
        print(f"      📝 Training dataset columns: {train_dataset.column_names}")
        print(f"      📝 Training dataset features: {train_dataset.features}")
        
        # Apply preprocessing
        print("   🔄 Applying tokenization preprocessing to training data...")
        train_dataset = train_dataset.map(
            self.preprocess_function,
            batched=True,
            remove_columns=train_dataset.column_names,
            desc="Preprocessing training data"
        )
        
        print("   🔄 Applying tokenization preprocessing to test data...")
        test_dataset = test_dataset.map(
            self.preprocess_function,
            batched=True,
            remove_columns=test_dataset.column_names,
            desc="Preprocessing test data"
        )
        
        print(f"   ✅ Preprocessing complete!")
        print(f"      📊 Final training dataset: {len(train_dataset)} samples")
        print(f"      📊 Final test dataset: {len(test_dataset)} samples")
        print(f"      🔤 Features: {train_dataset.features}")
        
        datasets = DatasetDict({
            'train': train_dataset,
            'test': test_dataset
        })
        
        print("   💡 DATA FLOW: Raw dictionaries → HF Dataset → Tokenized → Ready for training")
        return datasets

# Usage example
if __name__ == "__main__":
    print("🔍 RUNNING DATA PREPROCESSING DEMO")
    print("   💡 This section demonstrates the data preprocessing pipeline")
    preprocessor = DataPreprocessor(model_name="codellama/CodeLlama-7b-Instruct-hf")
    train_data, test_data = preprocessor.load_data(
        "../dataset/train_pairs.json",
        "../dataset/test_pairs.json"
    )
    datasets = preprocessor.prepare_datasets(train_data, test_data)
    
    print(f"\n📊 PREPROCESSING RESULTS:")
    print(f"   📦 Processed datasets: {datasets}")
    print(f"   📈 Training samples: {len(datasets['train'])}")
    print(f"   📈 Test samples: {len(datasets['test'])}")
    print("   💡 Data is now ready for model training!")



###########################################################################################
# 🚀 MAIN TRAINING PIPELINE STARTS HERE
# This section contains the core model training and evaluation logic
###########################################################################################

# import os
# Force CPU-only training to avoid MPS memory issues
# os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
# os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"  # Disable MPS memory allocation
# os.environ["TOKENIZERS_PARALLELISM"] = "false"



# model_training.py
"""
CodeLlama Fine-tuning Implementation

Key concepts explained:
1. Model Architecture: Encoder-Decoder Transformer
2. Training Strategy: Full fine-tuning vs Parameter-efficient methods
3. Optimization: Learning rate, batch size, gradient accumulation
4. Regularization: Weight decay, dropout, early stopping
"""

import torch
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    BitsAndBytesConfig
)
from peft import get_peft_model, LoraConfig
import bitsandbytes as bnb
import evaluate
import numpy as np
# from data_preprocessing import DataPreprocessor
import json
import os

class CodeLlama:
    def __init__(self, model_name="codellama/CodeLlama-7b-Instruct-hf", output_dir="./code_llama_finetuned"):
        """
        Initialize the trainer
        
        Args:
            model_name: Pre-trained model to fine-tune
            output_dir: Directory to save the fine-tuned model
        
        Model choices explained:
        - codellama-7b (7B): Better performance, moderate compute
        - codellama-13b (13B): Best performance, high compute requirements
        - codellama-34b (34B): State-of-the-art, very high compute
        """
        print("\n🤖 INITIALIZING CODELLAMA TRAINER")
        print(f"   📦 Model: {model_name}")
        print(f"   📁 Output directory: {output_dir}")
        
        self.model_name = model_name
        self.output_dir = output_dir
        
        # Load tokenizer and model
        print(f"   🔤 Loading tokenizer for {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Add JSON-specific tokens to preserve structure
        json_tokens = ['{', '}', '[', ']', '"query":', '"bool":', '"must":', '"filter":', '"range":', '"term":', '"match":']
        num_added = self.tokenizer.add_tokens(json_tokens)
        self.tokenizer.add_special_tokens({'pad_token': '[PAD]'})  # Ensure pad token exists
        print(f"   🔧 Added {num_added} JSON structure tokens to vocabulary")
        print(f"   ✅ Tokenizer loaded! Vocab size: {len(self.tokenizer)}")
        
        print(f"   🧠 Loading pre-trained model {model_name}...")
        # Model loading with specific settings for macOS compatibility
        self.model_name = model_name
        # self.model = AutoModelForSeq2SeqLM.from_pretrained(
        #     model_name,
        #     torch_dtype=torch.float32,  # Use float32 for better compatibility
        #     device_map=None         # Let PyTorch handle device placement
        # )

        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,              # Enables 4-bit quantization
            bnb_4bit_quant_type="nf4",      # "nf4" (Normalized Float 4) for best accuracy
            bnb_4bit_use_double_quant=True, # Second quantization for better compression
            bnb_4bit_compute_dtype="float16" # Computation dtype (float16 is default)
        )
        
        # 2. Load Model in 4-bit
        model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            # load_in_4bit=True,
            quantization_config=quant_config,
            device_map="auto"
        )

        # 3. Setup LoRA
        lora_config = LoraConfig(
            r=8,                # LoRA rank
            lora_alpha=16,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],  # example: modify depending on CodeLlama internals
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM"
        )

        self.model = get_peft_model(model, lora_config)

        # Resize token embeddings to accommodate new JSON tokens
        if num_added > 0:
            print(f"   🔧 Resizing model embeddings to accommodate {num_added} new tokens...")
            self.model.resize_token_embeddings(len(self.tokenizer))
            print(f"   ✅ Model embeddings resized! New vocab size: {len(self.tokenizer)}")
        
        # Move to CPU only - disable MPS completely to avoid memory issues
        # print("   � Forcing CPU-only training for memory stability")
        # self.model = self.model.to('cpu')
        
        # Print model info
        param_count = self.model.num_parameters()
        print(f"   ✅ Model loaded! Parameters: {param_count:,}")
        print(f"   🔧 Model dtype: {next(self.model.parameters()).dtype}")
        print(f"   💾 Device: {next(self.model.parameters()).device}")
        
        # Load evaluation metrics
        print("   📊 Loading evaluation metrics...")
        self._load_metrics()
        print("   💡 DATA FLOW: Pre-trained model → Fine-tuning → Domain-specific model")
        
    def _load_metrics(self):
        """
        Load evaluation metrics
        
        Metrics explained:
        1. ROUGE: Measures overlap between generated and reference text
           - ROUGE-1: Unigram overlap
           - ROUGE-2: Bigram overlap  
           - ROUGE-L: Longest common subsequence
        
        2. BLEU: Measures precision of n-grams
           - Good for structured text generation
        
        3. Exact Match: Percentage of perfect matches
           - Critical for query generation tasks
        """
        print("   📊 Loading ROUGE metric...")
        self.rouge_metric = evaluate.load("rouge")
        print("   📊 Loading BLEU metric...")
        self.bleu_metric = evaluate.load("bleu")
        print("   ✅ Evaluation metrics loaded successfully!")
        print("   💡 METRICS: ROUGE (overlap) + BLEU (precision) + Exact Match (accuracy)")
        
    def compute_metrics(self, eval_pred):
        """
        Compute evaluation metrics during training
        
        Why these metrics:
        - ROUGE: Standard for text generation evaluation
        - BLEU: Good for structured/code generation
        - Exact Match: Most important for query generation
        - Length stats: Understand generation patterns
        """
        print("\n📊 COMPUTING EVALUATION METRICS")
        
        predictions, labels = eval_pred
        print(f"   📝 Processing {len(predictions)} predictions...")
        
        # Decode predictions and labels
        print("   🔤 Decoding predictions...")
        decoded_preds = self.tokenizer.batch_decode(predictions, skip_special_tokens=True)
        
        # Replace -100 in labels (used for padding)
        print("   🔤 Decoding target labels...")
        labels = np.where(labels != -100, labels, self.tokenizer.pad_token_id)
        decoded_labels = self.tokenizer.batch_decode(labels, skip_special_tokens=True)
        
        # Clean up text
        decoded_preds = [pred.strip() for pred in decoded_preds]
        decoded_labels = [label.strip() for label in decoded_labels]
        
        print(f"   🔍 Sample prediction: {decoded_preds[0][:100]}...")
        print(f"   🔍 Sample target: {decoded_labels[0][:100]}...")
        
        # Compute ROUGE scores
        print("   📊 Computing ROUGE scores...")
        rouge_result = self.rouge_metric.compute(
            predictions=decoded_preds,
            references=decoded_labels,
            use_stemmer=True
        )
        
        # Compute BLEU score
        print("   📊 Computing BLEU score...")
        # BLEU expects references as list of lists
        bleu_result = self.bleu_metric.compute(
            predictions=decoded_preds,
            references=[[label] for label in decoded_labels]
        )
        
        # Compute exact match
        print("   📊 Computing exact match...")
        exact_matches = 0
        json_valid_predictions = 0
        
        for pred, label in zip(decoded_preds, decoded_labels):
            # Normalize both prediction and label JSON formatting
            try:
                pred_normalized = json.dumps(json.loads(pred), separators=(',', ':'))
                label_normalized = json.dumps(json.loads(label), separators=(',', ':'))
                
                if pred_normalized == label_normalized:
                    exact_matches += 1
                json_valid_predictions += 1
            except json.JSONDecodeError:
                # Fall back to string comparison if JSON parsing fails
                if pred.strip() == label.strip():
                    exact_matches += 1
        
        exact_match_score = exact_matches / len(decoded_preds)
        json_validity_score = json_valid_predictions / len(decoded_preds)
        
        # Compute average lengths
        pred_lens = [len(pred.split()) for pred in decoded_preds]
        label_lens = [len(label.split()) for label in decoded_labels]
        
        result = {
            "rouge1": rouge_result["rouge1"],
            "rouge2": rouge_result["rouge2"], 
            "rougeL": rouge_result["rougeL"],
            "bleu": bleu_result["bleu"],
            "exact_match": exact_match_score,
            "json_validity": json_validity_score,
            "gen_len": np.mean(pred_lens),
            "target_len": np.mean(label_lens)
        }
        
        print(f"   ✅ EVALUATION RESULTS:")
        print(f"      🎯 Exact Match: {exact_match_score:.4f}")
        print(f"      🔧 JSON Validity: {json_validity_score:.4f}")
        print(f"      📊 ROUGE-1: {rouge_result['rouge1']:.4f}")
        print(f"      📊 BLEU: {bleu_result['bleu']:.4f}")
        print("   💡 DATA FLOW: Model predictions → Decode → Compare with targets → Metrics")
        
        return result
    
    def setup_training_args(self):
        """
        Configure training arguments
        
        Key parameters explained:
        
        1. Learning Rate (5e-5):
           - Lower than from-scratch training (1e-3 to 1e-4)
           - Pre-trained models need gentle fine-tuning
           - Too high: Catastrophic forgetting
           - Too low: Slow convergence
        
        2. Batch Size (8):
           - Depends on GPU memory
           - Effective batch size = per_device_batch_size * gradient_accumulation_steps * num_gpus
           - Larger batches: More stable gradients, faster training
        
        3. Gradient Accumulation (4):
           - Simulates larger batch sizes
           - Useful when GPU memory is limited
           - Effective batch size = 8 * 4 = 32
        
        4. Weight Decay (0.01):
           - L2 regularization to prevent overfitting
           - Standard value for transformer models
        
        5. Warm-up Steps (500):
           - Gradually increase learning rate from 0
           - Helps training stability
           - Typical: 5-10% of total training steps
        
        6. Evaluation Strategy (steps):
           - Evaluate every eval_steps to monitor progress
           - 'epoch' alternative: evaluate after each epoch
        
        7. Save Strategy:
           - Save checkpoints regularly for recovery
           - Keep best model based on evaluation metric
        """
        print("\n⚙️  CONFIGURING TRAINING ARGUMENTS")
        print(f"   📊 Training epochs: 10")
        print(f"   📦 Batch size per device: 1")
        print(f"   🔄 Gradient accumulation steps: 4")
        print(f"   📈 Effective batch size: 1 × 4 = 4")
        print(f"   🎯 Learning rate: 5e-5")
        print(f"   ⚖️  Weight decay: 0.01")
        print(f"   🔥 Warmup steps: 500")
        print(f"   💾 Mixed precision: {torch.cuda.is_available()}")
        
        args = TrainingArguments(
            output_dir=self.output_dir,
            
            # Training dynamics
            num_train_epochs=30,              # Reduced for testing
            per_device_train_batch_size=2,   # Adjust based on GPU memory
            per_device_eval_batch_size=2,
            gradient_accumulation_steps=8,   # Effective batch size = 1*2 = 2

            # Optimization
            learning_rate=5e-5,              # Conservative for fine-tuning
            weight_decay=0.01,               # L2 regularization
            warmup_steps=100,                # Reduced warmup steps
            
            # Mixed precision training (disabled for MPS compatibility)
            # fp16=False,                      # Disable mixed precision on macOS
            bf16=True,                      # Disable bf16 on macOS
            dataloader_pin_memory=False,     # Disable pin memory for MPS
            
            # Evaluation and saving - memory optimized
            eval_strategy="steps",
            eval_steps=1000,                 # Evaluate less frequently to save memory
            save_strategy="steps",
            save_steps=1000,
            save_total_limit=1,              # Keep only 1 checkpoint to save disk space
            load_best_model_at_end=False,    # Disable to save memory
            
            # Memory optimization flags
            prediction_loss_only=True,       # Don't return predictions during eval
            eval_accumulation_steps=1,       # Move eval predictions to CPU immediately
            
            # Logging
            logging_dir=f"{self.output_dir}/logs",
            logging_steps=100,
            report_to=[],                    # Disable reporting for simplicity
            
            # Reproducibility
            seed=42,
            data_seed=42,
            
            # Memory optimization - disable multiprocessing for macOS compatibility
            dataloader_num_workers=0,        # Disable parallel data loading for macOS
            remove_unused_columns=True,      # Remove unused columns to save memory
        )
        
        print("   ✅ Training arguments configured!")
        print("   💡 DATA FLOW: Model + Data + Training Args → Training Loop → Fine-tuned Model")
        return args
    
    def train(self, datasets):
        """
        Execute the training process
        
        Training process explained:
        1. Data Collation: Batch preparation with padding
        2. Forward Pass: Model prediction
        3. Loss Calculation: Compare predictions with targets
        4. Backward Pass: Compute gradients
        5. Optimization: Update model parameters
        6. Evaluation: Monitor performance on validation set
        """
        print("\n🚀 SETTING UP TRAINING PIPELINE")
        
        # Data collator for dynamic padding
        # Why dynamic padding:
        # - More memory efficient than static padding
        # - Batches sequences of similar length together
        # - Reduces computation on padding tokens
        print("   📦 Setting up causal LM data collator for dynamic padding...")
        data_collator = CausalLMCollator(
            tokenizer=self.tokenizer,
            pad_to_multiple_of=8,
            label_pad_token_id=-100
        )
        print("   ✅ Causal LM data collator configured!")
        
        # Training arguments
        print("   ⚙️  Loading training arguments...")
        training_args = self.setup_training_args()
        
        # Prepare evaluation dataset (smaller subset for memory efficiency)
        eval_dataset = datasets["test"].select(range(50))  # Reduced from 200 to 50
        print(f"   📊 Using {len(eval_dataset)} samples for evaluation (small subset for memory efficiency)")
        
        # Create trainer (temporarily disable metrics for memory efficiency)
        print("   🎯 Creating Hugging Face Trainer...")
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=datasets["train"],
            eval_dataset=eval_dataset,
            tokenizer=self.tokenizer,
            data_collator=data_collator,
            compute_metrics=self.compute_metrics,  # Disable during training to save memory
            # callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
        )
        print("   ✅ Trainer created successfully!")
        
        # Training execution
        print("\n🔥 STARTING TRAINING PROCESS")
        print(f"   📊 Training samples: {len(datasets['train'])}")
        print(f"   📊 Evaluation samples: {len(eval_dataset)}")
        print(f"   🧠 Model parameters: {self.model.num_parameters():,}")
        
        # Calculate training steps
        total_steps = len(datasets['train']) // (training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps) * training_args.num_train_epochs
        print(f"   📈 Estimated total training steps: {total_steps}")
        print(f"   📈 Evaluation every {training_args.eval_steps} steps")
        print(f"   📈 Saving checkpoints every {training_args.save_steps} steps")
        
        print("\n   💡 TRAINING DATA FLOW:")
        print("      1. 📦 Batch Creation: Select samples → Pad to same length")
        print("      2. 🔀 Forward Pass: Input tokens → Model → Predictions")
        print("      3. 📊 Loss Calculation: Compare predictions vs targets")
        print("      4. ⬅️  Backward Pass: Calculate gradients")
        print("      5. ⚡ Parameter Update: Apply gradients to model weights")
        print("      6. 🔄 Repeat for all batches...")
        
        # Train the model
        print("\n   🚀 Beginning training loop...")
        train_result = trainer.train()
        
        # Save the final model
        print("\n💾 SAVING FINAL MODEL")
        trainer.save_model()
        self.tokenizer.save_pretrained(self.output_dir)
        print(f"   ✅ Model saved to: {self.output_dir}")
        
        # Print training results
        print("\n🎉 === TRAINING COMPLETED ===")
        print(f"   📉 Final train loss: {train_result.training_loss:.4f}")
        print(f"   ⏱️  Training time: {train_result.metrics['train_runtime']:.2f} seconds")
        print(f"   ⚡ Steps per second: {train_result.metrics['train_steps_per_second']:.2f}")
        print("   💡 DATA FLOW: Raw data → Preprocessed → Training → Fine-tuned model")
        
        return trainer
    
    def evaluate_model(self, trainer, datasets):
        """
        Comprehensive model evaluation
        
        Evaluation dimensions:
        1. Automatic Metrics: ROUGE, BLEU, Exact Match
        2. Qualitative Analysis: Manual inspection of outputs
        3. Domain-specific Performance: Per-domain analysis
        4. Error Analysis: Understanding failure modes
        """
        print("\n📊 === COMPREHENSIVE MODEL EVALUATION ===")
        
        # Automatic evaluation
        print("   🔍 Running automatic evaluation on test set...")
        eval_results = trainer.evaluate()
        
        print("\n   📈 EVALUATION METRICS RESULTS:")
        for key, value in eval_results.items():
            if key.startswith('eval_'):
                metric_name = key[5:]  # Remove 'eval_' prefix
                if isinstance(value, float):
                    print(f"      📊 {metric_name}: {value:.4f}")
                else:
                    print(f"      📊 {metric_name}: {value}")
        
        # Generate sample predictions for qualitative analysis
        print("\n   🔍 Generating sample predictions for qualitative analysis...")
        self._generate_sample_predictions(trainer, datasets["test"])
        
        print("   💡 DATA FLOW: Test data → Model inference → Metrics calculation → Performance insights")
    
    def _generate_sample_predictions(self, trainer, test_dataset, num_samples=5):
        """
        Generate sample predictions for manual inspection
        
        Why manual inspection:
        - Automatic metrics don't capture semantic correctness
        - Understanding model behavior and failure modes
        - Identifying areas for improvement
        """
        print(f"\n🔍 === SAMPLE PREDICTIONS FOR MANUAL INSPECTION ===")
        print(f"   📝 Generating {num_samples} sample predictions...")
        
        # Get first few samples
        sample_indices = range(min(num_samples, len(test_dataset)))
        
        for i in sample_indices:
            print(f"\n   --- 📄 SAMPLE {i+1} ---")
            
            # Get input and target
            input_ids = torch.tensor([test_dataset[i]["input_ids"]])
            labels = test_dataset[i]["labels"]
            
            print(f"      🔤 Input tokens: {len(test_dataset[i]['input_ids'])} tokens")
            print(f"      🔤 Target tokens: {len([l for l in labels if l != -100])} tokens")
            
            # Generate prediction
            device = next(self.model.parameters()).device
            input_ids = input_ids.to(device)
            
            print("      🤖 Generating prediction with beam search...")
            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids,
                    max_length=512,
                    num_beams=4,           # Beam search for better quality
                    early_stopping=True,
                    no_repeat_ngram_size=2  # Avoid repetition
                )
            
            # Decode texts
            input_text = self.tokenizer.decode(input_ids[0], skip_special_tokens=True)
            prediction = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Clean up labels and decode
            labels_clean = [l for l in labels if l != -100]
            target = self.tokenizer.decode(labels_clean, skip_special_tokens=True)
            
            # Show results
            print(f"      📥 INPUT PROMPT: {input_text[:200]}...")
            print(f"      🎯 TARGET OUTPUT: {target}")
            print(f"      🤖 MODEL PREDICTION: {prediction}")
            
            # Check both exact match and JSON semantic match
            exact_match = prediction.strip() == target.strip()
            json_semantic_match = False
            
            try:
                pred_json = json.loads(prediction)
                target_json = json.loads(target)
                json_semantic_match = pred_json == target_json
                print(f"      📊 RESULT: {'✅ EXACT MATCH' if exact_match else ('🔧 JSON SEMANTIC MATCH' if json_semantic_match else '❌ NO MATCH')}")
                if not exact_match and json_semantic_match:
                    print(f"      💡 NOTE: Semantically correct JSON but different formatting")
            except json.JSONDecodeError as e:
                print(f"      📊 RESULT: {'✅ EXACT MATCH' if exact_match else '❌ NO MATCH'}")
                if not exact_match:
                    print(f"      ⚠️  JSON PARSE ERROR: {e}")
            
            # Additional analysis
            if not exact_match and not json_semantic_match:
                print(f"      🔍 ANALYSIS:")
                print(f"         📏 Target length: {len(target.split())} words")
                print(f"         📏 Prediction length: {len(prediction.split())} words")
                
        print("\n   💡 DATA FLOW: Test input → Model generation → Comparison with target → Quality assessment")

def main():
    """
    Main training pipeline
    
    Pipeline steps:
    1. Data preprocessing and validation
    2. Model initialization
    3. Training configuration
    4. Training execution
    5. Model evaluation
    6. Model saving and deployment preparation
    """
    print("🚀 ===============================================")
    print("🚀   CODELLAMA FINE-TUNING PIPELINE STARTING")
    print("🚀 ===============================================")
    
    # Step 1: Prepare data
    print("\n🔧 === STEP 1: DATA PREPARATION ===")
    print("   🎯 GOAL: Load, analyze, and preprocess the training data")
    preprocessor = DataPreprocessor(model_name="codellama/CodeLlama-7b-Instruct-hf")
    train_data, test_data = preprocessor.load_data(
        "../dataset/train_pairs.json",
        "../dataset/test_pairs.json"
    )
    datasets = preprocessor.prepare_datasets(train_data, test_data)
    print("   ✅ STEP 1 COMPLETED: Data is preprocessed and ready for training")
    
    # Step 2: Initialize trainer
    print("\n🤖 === STEP 2: MODEL INITIALIZATION ===")
    print("   🎯 GOAL: Load pre-trained CodeLlama model and setup training infrastructure")
    trainer_instance = CodeLlama(
        model_name="codellama/CodeLlama-7b-Instruct-hf",
        output_dir="./code_llama_finetuned"
    )
    print("   ✅ STEP 2 COMPLETED: Model and trainer are initialized")
    
    # Step 3: Train model
    print("\n🔥 === STEP 3: MODEL TRAINING ===")
    print("   🎯 GOAL: Fine-tune the model on Natural Language to Elasticsearch Query task")
    trainer = trainer_instance.train(datasets)
    print("   ✅ STEP 3 COMPLETED: Model training finished")
    
    # Step 4: Evaluate model
    print("\n📊 === STEP 4: MODEL EVALUATION ===")
    print("   🎯 GOAL: Assess model performance and generate sample predictions")
    trainer_instance.evaluate_model(trainer, datasets)
    print("   ✅ STEP 4 COMPLETED: Model evaluation finished")
    
    print("\n🎉 ===============================================")
    print("🎉   TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
    print("🎉 ===============================================")
    print(f"   📁 Model saved to: {trainer_instance.output_dir}")
    print("   🚀 You can now use the fine-tuned model for inference!")
    print("\n   💡 COMPLETE DATA FLOW SUMMARY:")
    print("      1. 📄 Raw JSON → Structured data")
    print("      2. 📝 NLQ + Domain → Instruction prompts")
    print("      3. 🔤 Text → Tokenized sequences")
    print("      4. 🧠 Pre-trained model → Fine-tuned model")
    print("      5. 📊 Evaluation → Performance metrics")
    print("      6. 💾 Trained model → Saved for deployment")

if __name__ == "__main__":
    main()



