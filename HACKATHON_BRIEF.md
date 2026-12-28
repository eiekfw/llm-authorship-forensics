# Name That LLM (Kaggle Code Competition) — 官方競賽簡報 (HACKATHON_BRIEF)

> **主辦單位**：Google LLC × Kaggle  
> **官方頁面**：https://www.kaggle.com/competitions/name-that-llm  
> **報名與組隊截止（Entry Deadline）**：**2027/01/06 23:59 UTC（台灣時間 2027/01/07 07:59）**  
> **最終提交截止（Final Submission）**：**2027/01/13 23:59 UTC（台灣時間 2027/01/14 07:59）**

---

## 1. 資格與超高把握度優勢（已查核）
- **參賽身分**：全球 18+ Kaggle 用戶皆可參加，**台灣大學生個人參賽 (Solo)** 完全符合資格（支援 1–5 人，每人限一帳號）。
- **超多現金名額（$50,000 USD）**：**前 10 名全部平分現金，第 1–10 名各得 $5,000 USD！** 不必搶到第 1 名，只要穩健打進 Top 10 就直接拿 $5,000 現金！

---

## 2. 競賽任務與評分指標
- **核心任務**：給定一段文字段落，準確辨識是由哪一個大型語言模型（共 **18 個前沿模型**，橫跨 OpenAI、Google、Anthropic、Qwen、ZAI、Moonshot AI 等）所生成。
- **官方評分指標**：**Balanced Accuracy Score**（18 類別各自 Recall 的算術平均）。
  - 💡 **高分關鍵洞察**：Balanced Accuracy 對**類別不平衡與決策邊界（Class Prior / Threshold / Temperature Scaling / Logit Adjustment）**極度敏感！單靠標準 Cross-Entropy 容易在少數類別吃虧，透過 **OOF 最佳化 per-class multipliers（如 Nelder-Mead / Powell / Coordinate Ascent）**＋**多樣性模型融合（DeBERTa-v3 / Qwen / Gemma LoRA + 風格計量特徵 Stylometry / N-gram TF-IDF + GBDT）** 通常能顯著拉升 Balanced Accuracy！

---

## 3. 強制合規與執行紅線（⚠️ Code Competition 必遵守）
1. **🔴 純 Kaggle Notebook 提交**：必須透過 Kaggle Notebooks 執行並產出 `submission.csv`。
2. **🔴 離線執行限制（Internet Disabled）**：最終提交執行時**不可連網**，所有預訓練權重（Hugging Face 模型、Tokenizer、套件 wheel）必須預先掛載為 Kaggle Dataset / Model。
3. **🔴 執行時間上限**：單次推論 Notebook 總執行時間**不可超過 9 小時**（CPU 或 GPU）。
4. **外部資料與預訓練模型**：允許使用**免費公開可用**的外部資料集與預訓練模型（須於 Kaggle 規範下合規揭露）。

---

## 4. 建議開發與奪獎架構
1. **資料探索與無洩漏 CV**：先確認官方訓練集的 Prompt 分組／領域分佈，建立嚴格的 **StratifiedGroupKFold（防 Prompt / 主題洩漏）**，以本地 OOF Balanced Accuracy 作為唯一真實羅盤。
2. **雙軌異質特徵與模型融合（Ensemble）**：
   - **Track A（深層語意與寫作指紋）**：微調多個異質 Transformer / 小型 LLM Backbone（如 DeBERTa-v3-large、ModernBERT、Qwen2.5/Gemma-2 + LoRA 4-bit/bf16），搭配長文本滑窗（Head + Tail / Sliding Window）。
   - **Track B（顯式風格計量 Stylometry + GBDT）**：抽取標點偏好、Markdown 格式指紋（破折號 `—`、條列風格、粗體比例）、詞彙多樣性、句子長度分佈、字元／詞級 TF-IDF SVD 與 Out-of-Fold Logits，進 LightGBM / CatBoost / Logistic Meta-Learner。
3. **Balanced Accuracy 專屬後處理**：針對 18 類機率矩陣做 OOF 最佳化縮放權重與溫度校準，直接最大化 Balanced Accuracy。
4. **互動式錯誤分析與模型指紋視覺化儀表板（加分＋自我除錯）**：建置一個輕量本地視覺化面板（Confusion Matrix 熱力圖、18 模型風格指紋雷達、OOF 演進曲線），幫助快速抓出最易混淆的模型對（如 GPT vs Claude 或同家族版本）並精準對症下藥！
