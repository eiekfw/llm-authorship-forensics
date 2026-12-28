export interface IntraFamilyStats {
  lab_recall: number;
  sibling_cond_acc: number;
}

export interface AblationRecord {
  name: string;
  balanced_accuracy: number;
  log_loss: number;
  lab_accuracy: number;
  recall_std: number;
  worst_3_classes: { model: string; recall: number }[];
  best_3_classes: { model: string; recall: number }[];
  per_class_recall: Record<string, number>;
  intra_family: Record<string, IntraFamilyStats>;
  length_bacc: Record<string, number>;
  confusion_matrix_family_order: number[][];
}

export interface PostProcessingReport {
  raw_oof_bacc: number;
  nested_temp_bias_bacc: number;
  delta_nested_bias: number;
  mean_temperature: number;
  mean_logit_bias: number[];
  sinkhorn_uniform_oof: Record<string, number>;
  sinkhorn_skewed_stress: Record<string, number>;
  use_bias_postprocess: boolean;
}

export interface RadarAxis {
  key: string;
  label: string;
}

export interface RadarProfile {
  model: string;
  family: string;
  raw: Record<string, number>;
  norm: Record<string, number>;
}

export interface ConfusedPair {
  true_model: string;
  pred_model: string;
  true_family: string;
  pred_family: string;
  same_family: boolean;
  count: number;
}

export interface ErrorExample {
  id: string;
  prompt_id: string;
  fold: number;
  true_model: string;
  pred_model: string;
  true_prob: number;
  pred_prob: number;
  top3: { model: string; prob: number }[];
  word_count: number;
  text: string;
}

export interface LiveOofSim {
  y_true: number[];
  folds: number[];
  probs: number[][];
  optimal_bias_family_order: number[];
  optimal_temperature: number;
}

export interface PhaseComparison {
  phase2_label: string;
  phase3_label: string;
  phase2_bacc: number;
  phase3_bacc: number;
  phase3_sinkhorn_020_bacc: number;
  phase2_logloss: number;
  phase3_logloss: number;
  phase2_lab_acc: number;
  phase3_lab_acc: number;
  phase2_per_class_recall: Record<string, number>;
  phase3_per_class_recall: Record<string, number>;
  learned_simplex_weights: Record<string, number>;
  learned_sibling_alphas: Record<string, number>;
}

export interface DiagnosticsPayload {
  meta: {
    competition: string;
    n_samples: number;
    n_prompts: number;
    n_folds: number;
    cv_strategy: string;
    data_source: string;
    models_family_order: string[];
    model_families: Record<string, string[]>;
    model_to_family: Record<string, string>;
  };
  ablation_history: AblationRecord[];
  postprocessing: PostProcessingReport;
  radar_axes: RadarAxis[];
  radar_profiles: RadarProfile[];
  top_confused_pairs: ConfusedPair[];
  error_examples: Record<string, ErrorExample[]>;
  live_oof_sim: LiveOofSim;
  submodel_correlation: {
    names: string[];
    agreement_matrix: number[][];
  };
  phase_comparison?: PhaseComparison;
}
