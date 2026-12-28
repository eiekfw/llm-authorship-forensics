# Voiceover Script — Name That LLM: Authorship Forensics Stack

- **Target Duration**: 90–120 seconds (16:9, 1920×1080, 30 FPS, H.264 / AAC 48 kHz)
- **Voice**: `en-US-AndrewNeural` (+6% natural crisp cadence, normalized to -16 LUFS)
- **Subtitle Contract**: 100% verbatim alignment with `submission/subtitles.srt`

---

## Segment-by-Segment Narration & Live Browser Choreography

### Scene 1 — Opening Hook & Brand Identity (`S01–S02`)
- **S01** *(Live Workbench overview at 1920×1080)*:
  > Can you tell which of eighteen frontier LLMs wrote a single plain-text paragraph on an unseen prompt?
- **S02** *(Telemetry strip sweep: 2,699 OOF passages, 46.27% BAcc, 76.95% 6-Lab Acc)*:
  > This is the Authorship Forensics Stack for Kaggle's Name That LLM competition — a leak-free, four-track ensemble separating writing fingerprints from topic noise.

### Scene 2 — Live Confusion Matrix & Passage Forensics (`S03–S04`)
- **S03** *(Tab 1: Hover family-grouped 18×18 matrix)*:
  > Every metric here comes from authentic five-fold Stratified Group K-Fold out-of-fold predictions across 2,699 passages, with zero prompt overlap.
- **S04** *(Click top confused sibling pair + scroll Passage Forensic Inspector + click second pair)*:
  > Clicking any off-diagonal cell opens real misclassified passages with inline typographic highlights, pinpointing sibling collisions and straight-quote overlap between Anthropic and ZAI.

### Scene 3 — 18-Model Stylometry Fingerprint Radar (`S05–S06`)
- **S05** *(Tab 2: Stylometry Fingerprints — Cross-Lab Quote & Dash Contrast radar)*:
  > Real EDA revealed sharp typographic splits: Anthropic and ZAI emit zero curly quotes, whereas OpenAI relies almost entirely on curly typography.
- **S06** *(Click "Claude Opus Spaced-Dash Split" preset, then "OpenAI 5.6 Siblings" preset)*:
  > Inside Claude itself, only Opus 4.6 and Opus 5 use spaced em-dashes. We prepend a typographic sentinel prefix so neural tokenizers never erase these clues.

### Scene 4 — OOF Evolution, LEACE Proof & Phase 3 Breakthrough (`S07–S09`)
- **S07** *(Tab 3: OOF Evolution & Recall — Phase 2 → Phase 3 Summary Banner)*:
  > To defeat topic overfitting, applying closed-form LEACE prompt erasure to L2-normalized Qwen2.5-3B embeddings jumped standalone balanced accuracy by over eight percentage points.
- **S08** *(Scroll to 9-checkpoint progression waterfall)*:
  > Fusing those erased embeddings directly with four-view sparse TF-IDF and 228 stylometry features created a single joint model beating our entire Phase 2 ensemble.
- **S09** *(Scroll to 18-Class Recall Before/After Delta chart & Length-Bucket Robustness)*:
  > Stacking all orthogonal tracks lifted five-fold balanced accuracy from 43.04 to 46.27 percent, cut log-loss to 1.526, and improved every passage length bucket and multi-model lab.

### Scene 5 — Live Counterfactual Threshold & Sinkhorn Lab (`S10–S11`)
- **S10** *(Tab 4: Threshold & Sinkhorn Lab — click "Damped Sinkhorn (0.20)" preset)*:
  > In our live counterfactual lab, conservative damped Sinkhorn immediately lifts balanced accuracy across all 2,699 passages to 46.67 percent while tightening recall spread.
- **S11** *(Scroll to Sinkhorn Prior-Shift Stress Test table)*:
  > Prior-shift stress tests verify damped Sinkhorn wins under both uniform and heavily skewed test distributions — preventing public leaderboard overfitting.

### Scene 6 — Offline Kaggle Compliance & Closing (`S12`)
- **S12** *(Return to clean overview on Tab 1)*:
  > With our Colab Pro GPU pipeline and 100 percent offline Kaggle notebook running 4,000 test passages well inside the nine-hour limit, the Authorship Forensics Stack is open-source and ready to deploy.
