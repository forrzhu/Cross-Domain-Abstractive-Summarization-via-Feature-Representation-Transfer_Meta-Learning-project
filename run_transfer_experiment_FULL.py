import os
import glob
import pandas as pd
import numpy as np
import torch
import logging
import sys
from datetime import datetime
import evaluate
from datasets import Dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForSeq2SeqLM, 
    Seq2SeqTrainingArguments, 
    Seq2SeqTrainer, 
    DataCollatorForSeq2Seq
)

# =================配置区域=================
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_FILE = f"experiment_results_FULL_{timestamp}.txt" # 文件名加上FULL标识

MODEL_CHECKPOINT = "./t5-small-local"
BBC_ROOT = "./BBC News Summary"       
TASK_CSV = "TASK.csv"                   

# 训练参数
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 2e-4
MAX_INPUT_LEN = 512
MAX_TARGET_LEN = 128
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# =================日志设置=================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s',
    handlers=[
        logging.FileHandler(OUTPUT_FILE, mode='w', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

def log_and_print(msg):
    logger.info(msg)

# =================数据加载函数 (已移除限制)=================

def load_medical_data(path, limit=None): # limit 默认为 None，即读取全部
    log_and_print(f"正在加载源域数据 (Medical): {path}")
    try:
        df = pd.read_csv(path, header=1, encoding='utf-8-sig')
        
        if 'Introduction' not in df.columns:
            if 'Unnamed: 1' in df.columns:
                df.rename(columns={'Unnamed: 1': 'Introduction'}, inplace=True)
            else:
                if len(df.columns) > 1:
                    df.rename(columns={df.columns[1]: 'Introduction'}, inplace=True)

        # 只有当 limit 是数字时才进行切片
        if limit is not None:
            df = df.iloc[:limit]
            
        df = df.dropna(subset=['Introduction'])
        df['Introduction'] = df['Introduction'].astype(str)
        
        data = []
        for _, row in df.iterrows():
            full_text = row['Introduction']
            if len(full_text) < 10: continue
            
            summary = full_text.split('.')[0] 
            if len(summary) < 5: 
                summary = full_text[:100] 
                
            data.append({"input_text": "summarize: " + full_text, "target_text": summary})
        
        if len(data) == 0:
            raise ValueError("没有提取到有效数据")

        log_and_print(f"成功加载 {len(data)} 条医药数据 (ALL)")
        return Dataset.from_pandas(pd.DataFrame(data)).train_test_split(test_size=0.1)
    except Exception as e:
        log_and_print(f"错误: 加载医药数据失败 - {e}")
        sys.exit(1)

def load_bbc_data(root_path, limit_per_cat=None): # limit_per_cat 默认为 None
    log_and_print(f"正在加载目标域数据 (BBC): {root_path}")
    categories = ['business', 'entertainment', 'politics', 'sport', 'tech']
    data = []
    
    if not os.path.exists(root_path):
        log_and_print(f"错误: BBC 路径不存在 {root_path}")
        return None

    for cat in categories:
        art_path = os.path.join(root_path, "News Articles", cat)
        sum_path = os.path.join(root_path, "Summaries", cat)
        
        if not os.path.exists(art_path):
             art_path = os.path.join(root_path, "News_Articles", cat)

        files = glob.glob(os.path.join(art_path, "*.txt"))
        files.sort()
        
        cat_count = 0
        for f in files:
            # 只有设置了限制才检查
            if limit_per_cat is not None and cat_count >= limit_per_cat: 
                break
                
            filename = os.path.basename(f)
            sum_file = os.path.join(sum_path, filename)
            
            if os.path.exists(sum_file):
                try:
                    with open(f, 'r', encoding='latin-1') as art_f:
                        article = art_f.read().replace('\n', ' ')
                    with open(sum_file, 'r', encoding='latin-1') as sum_f:
                        summary = sum_f.read().replace('\n', ' ')
                    data.append({"input_text": "summarize: " + article, "target_text": summary})
                    cat_count += 1
                except:
                    pass
        log_and_print(f"  - {cat}: 加载了 {cat_count} 篇")
    
    log_and_print(f"BBC 测试集共加载 {len(data)} 条数据 (FULL SET)")
    return Dataset.from_pandas(pd.DataFrame(data))

# =================核心处理流程=================

def main():
    log_and_print(f"=== 实验开始 (全量数据版) ===")
    log_and_print(f"使用设备: {DEVICE}")

    # 1. 初始化 Tokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT)
    except Exception as e:
        log_and_print(f"加载模型失败: {e}")
        return

    def preprocess_function(examples):
        model_inputs = tokenizer(examples["input_text"], max_length=MAX_INPUT_LEN, truncation=True)
        labels = tokenizer(text_target=examples["target_text"], max_length=MAX_TARGET_LEN, truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    # 2. 准备数据 (不传 limit 参数，默认读取所有)
    dataset_med = load_medical_data(TASK_CSV) 
    dataset_bbc = load_bbc_data(BBC_ROOT) 
    
    if dataset_bbc is None or len(dataset_bbc) == 0:
        log_and_print("无法进行实验：目标数据加载失败")
        return

    log_and_print("正在进行数据预处理 (Tokenization)...")
    tokenized_med = dataset_med.map(preprocess_function, batched=True)
    tokenized_bbc = dataset_bbc.map(preprocess_function, batched=True)

    # 3. 定义评估指标
    try:
        metric = evaluate.load("rouge")
    except Exception as e:
        log_and_print(f"加载 ROUGE 失败: {e}")
        return

    def compute_metrics(eval_pred): 
        predictions, labels = eval_pred
        
        # === 修复点开始 ===
        # 同样需要处理 predictions 里的 -100
        # 将 predictions 中的 -100 替换为 pad_token_id (通常是 0)
        predictions = np.where(predictions != -100, predictions, tokenizer.pad_token_id)
        # === 修复点结束 ===
        
        decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
        
        # 处理 labels
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        
        result = metric.compute(predictions=decoded_preds, references=decoded_labels, use_stemmer=True)
        result = {key: round(value * 100, 4) for key, value in result.items()}
        return result

    # ================= 实验阶段 1: Baseline =================
    log_and_print("\n" + "="*50)
    log_and_print("阶段 1: Baseline Evaluation (Raw T5)")
    log_and_print(f"正在评估 {len(tokenized_bbc)} 条 BBC 数据，请耐心等待...")
    log_and_print("="*50)

    model_baseline = AutoModelForSeq2SeqLM.from_pretrained(MODEL_CHECKPOINT).to(DEVICE)
    
    args_eval = Seq2SeqTrainingArguments(
        output_dir="t5_baseline",
        per_device_eval_batch_size=BATCH_SIZE,
        predict_with_generate=True,
        fp16=(DEVICE == "cuda"),
        report_to="none"
    )
    
    trainer_baseline = Seq2SeqTrainer(
        model=model_baseline,
        args=args_eval,
        eval_dataset=tokenized_bbc,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model_baseline)
    )
    
    baseline_metrics = trainer_baseline.evaluate()
    log_and_print(f"Baseline ROUGE Scores: {baseline_metrics}")
    
    del model_baseline
    torch.cuda.empty_cache()

    # ================= 实验阶段 2: Transfer Learning =================
    log_and_print("\n" + "="*50)
    log_and_print("阶段 2: Transfer Learning")
    log_and_print("="*50)

    model_transfer = AutoModelForSeq2SeqLM.from_pretrained(MODEL_CHECKPOINT).to(DEVICE)

    args_train = Seq2SeqTrainingArguments(
        output_dir="t5_medical_transfer",
        eval_strategy="epoch",
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        weight_decay=0.01,
        save_total_limit=1,
        num_train_epochs=EPOCHS,
        predict_with_generate=True,
        fp16=(DEVICE == "cuda"),
        logging_strategy="steps",
        logging_steps=50,
        report_to="none"
    )

    trainer_transfer = Seq2SeqTrainer(
        model=model_transfer,
        args=args_train,
        train_dataset=tokenized_med["train"],
        eval_dataset=tokenized_med["test"], 
        tokenizer=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model_transfer),
        compute_metrics=compute_metrics 
    )

    log_and_print("开始迁移训练...")
    trainer_transfer.train()
    
    log_and_print("\n正在使用微调后的模型评估全量 BBC 数据 (这可能需要几分钟)...")
    trainer_transfer.eval_dataset = tokenized_bbc
    transfer_metrics = trainer_transfer.evaluate()
    log_and_print(f"Transfer Model ROUGE Scores: {transfer_metrics}")

    # ================= 结果对比 =================
    log_and_print("\n" + "="*50)
    log_and_print("最终实验结果对比 (全量数据)")
    log_and_print("-" * 50)
    
    log_and_print(f"{'Metric':<15} | {'Baseline':<10} | {'Transfer':<10} | {'Diff':<10}")
    for key in ['eval_rouge1', 'eval_rouge2', 'eval_rougeL']:
        b = baseline_metrics.get(key, 0)
        t = transfer_metrics.get(key, 0)
        diff = t - b
        log_and_print(f"{key:<15} | {b:<10} | {t:<10} | {diff:+.4f}")

    # 生成案例
    log_and_print("\n=== Case Studies ===")
    # 随机取样几个
    import random
    sample_indices = random.sample(range(len(dataset_bbc)), 3)
    
    model_transfer.eval()
    for idx in sample_indices:
        input_text = dataset_bbc[idx]['input_text']
        gold_text = dataset_bbc[idx]['target_text']
        
        input_ids = tokenizer(input_text, return_tensors="pt").input_ids.to(DEVICE)
        
        with torch.no_grad():
            outputs = model_transfer.generate(input_ids, max_length=100, num_beams=4, early_stopping=True)
        
        pred_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        log_and_print(f"\n[Random Case ID {idx}]")
        log_and_print(f"Input: {input_text[11:150]}...") 
        log_and_print(f"Gold : {gold_text}")
        log_and_print(f"Pred : {pred_text}")

    log_and_print(f"\n实验结束。详细报告已保存至: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()