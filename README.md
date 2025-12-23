
# Cross-Domain Abstractive Summarization via Feature Representation Transfer

**Author:** Zhu Feng  
**Institute:** School of Statistics (ID: 2022201611)

## Project Overview
This project investigates the efficacy of **Transfer Learning** in Abstractive Text Summarization. specifically focusing on transferring knowledge from a structured **Medical domain** (Pharmaceutical texts) to a general **News domain** (BBC News).

We utilize the **T5-Small** (Text-to-Text Transfer Transformer) model to demonstrate that despite the semantic gap between domains, the model can learn and transfer the structural logic of summarization ("Lead Bias").

## Key Features
- **Source Domain:** Medical Dataset (`TASK.csv`, 1,000 samples).
- **Target Domain:** BBC News Summary Dataset (2,225 samples).
- **Method:** Parameter-Efficient Fine-Tuning (PEFT) strategy.
- **Evaluation:** ROUGE Scores (R-1, R-2, R-L) and Qualitative Case Studies.

## Results
Our experiments show a significant **Positive Transfer**:
| Metric | Baseline (Zero-shot) | Transfer (Fine-tuned) | Improvement |
|--------|----------------------|-----------------------|-------------|
| ROUGE-1| 18.07                | **18.43**             | +0.37       |
| ROUGE-2| 9.68                 | **11.25**             | **+1.57**   |
| ROUGE-L| 15.32                | **15.58**             | +0.25       |

## File Structure
- `run_transfer_experiment.py`: Main script for data loading, training, and evaluation.
- `presentation.tex`: Source code for the Beamer presentation slides.
- `experiment_results_*.txt`: Logs containing training details and generated summaries.
- `TASK.csv`: Source domain dataset sample.

## Usage
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the experiment:
   ```bash
   python run_transfer_experiment.py
   ```
