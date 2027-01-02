export type UnitMode = "nats" | "bits" | "linfoot";
export type SuiteTab =
  | "overall"
  | "fitted-models"
  | "multi-index"
  | "additive-noise"
  | "fixed-width"
  | "vector-vector"
  | "vector-low-dim"
  | "frontier";
export type AggregationMode = "equal-suite" | "geom-mean" | "max-suite";
export interface LowDimEntry {
  method: string;
  name: string;
  author: string;
  coverage_count: number;
  equal_suite_rmse_nats: number;
  geom_mean_rmse_nats: number;
  max_suite_rmse_nats: number;
  suite_rmse_nats: Record<string, number>;
  cases: Array<{
    pattern: string;
    family: string;
    width: number;
    true_mi_nats: number;
    mean_mi_nats: number;
    rmse_nats: number;
  }>;
}
export type PageId =
  | "leaderboard"
  | "explore"
  | "problem"
  | "literature"
  | "submit"
  | "about"
  | "method";

export interface LeaderboardEntry {
  rank: number;
  method: string;
  name: string;
  year: number;
  family: string;
  origin: string;
  author: string;
  author_handle: string;
  supported_shapes: string;
  rank_invariant: boolean;
  verification_status: string;
  verified_by: string;
  version: string;
  overall_equal_suite_rmse_nats: number;
  overall_geom_mean_rmse_nats: number;
  overall_max_suite_rmse_nats: number;
  overall_equal_suite_mae_nats: number;
  overall_null_rmse_nats: number;
  positive_bias_nats: number;
  models_rmse_nats: number;
  additive_rmse_nats: number;
  fixed_rmse_nats: number;
  multi_index_rmse_nats: number;
  vector_vector_supported: boolean;
  vector_vector_rmse_nats: number | null;
  vector_vector_null_rmse_nats: number | null;
  vector_vector_null_bias_nats: number | null;
  vector_vector_count: number;
  models_null_rmse_nats: number;
  additive_null_rmse_nats: number;
  fixed_null_rmse_nats: number;
  multi_index_null_rmse_nats: number;
  models_null_bias_nats: number;
  additive_null_bias_nats: number;
  fixed_null_bias_nats: number;
  multi_index_null_bias_nats: number;
  coverage_count: number;
  coverage_expected: number;
  wall_time_s: number | null;
  peak_rss_mb: number | null;
  fresh_equal_suite_rmse_nats: number | null;
  fresh_delta_nats: number | null;
  fresh_seed: number | null;
  summary: string;
  assumptions: string;
  strengths: string;
  limitations: string;
  paper_id: string;
  code_path: string;
}

export interface FittedCell {
  true_mi_nats: number;
  true_linfoot_rho: number;
  mean_mi_nats: number;
  mean_linfoot_rho: number;
  bias_nats: number;
  rmse_nats: number;
  mae_nats: number;
  sd_nats: number;
  signed_rel_error_pct: number | null;
  replicates: number[];
}

export interface FrontierEntry {
  case: string;
  case_name: string;
  true_mi_nats: number;
  true_linfoot_rho: number;
  winner_method: string;
  winner_name: string;
  winner_family: string;
  mean_mi_nats: number;
  rmse_nats: number;
  bias_nats: number;
  signed_rel_error_pct: number | null;
  challenge: string;
}

export interface NoisePoint {
  x_features: number;
  informative_features: number;
  noise_fraction: number;
  true_mi_nats: number;
  mean_mi_nats: number;
  bias_nats: number;
  rmse_nats: number;
  signed_rel_error_pct: number | null;
  replicates: number[];
}

export interface PaperEntry {
  id: string;
  year: number;
  authors: string;
  title: string;
  venue: string;
  category: string;
  url: string;
  summary: string;
  methods_linked: string[];
}

export interface BenchmarkCaseMeta {
  id: string;
  name: string;
  true_mi_nats: number;
  best_1d_pct?: number;
  formula_latex: string;
  challenge: string;
}

export interface NoiseChannelMeta {
  id: string;
  name: string;
  true_mi_nats: number;
  params: string;
  formula_latex: string;
}

export interface ChallengeMeta {
  folder: string;
  id: string;
  name: string;
  author: string;
  family: string;
  summary: string;
  challenge: string;
  true_mi_nats: number | null;
  status: string;
}

export interface HistoricalPoint {
  year: number;
  method: string;
  name: string;
  author: string;
  family: string;
  origin: string;
  overall_rmse_nats: number;
  models_rmse_nats: number;
  additive_rmse_nats: number;
  fixed_rmse_nats: number;
  multi_index_rmse_nats: number;
  vector_vector_rmse_nats: number | null;
  null_rmse_nats: number;
  is_record: boolean;
  frontier_rmse_nats: number;
}

export interface BenchmarkHistoryItem {
  date: string;
  commit: string;
  title: string;
  summary: string;
}

export interface BenchmarkPayload {
  meta: {
    benchmark_version: string;
    protocol_status: string;
    snapshot_date: string;
    maintainer: string;
    total_evaluations: number;
    core_evaluations: number;
    vector_vector_evaluations: number;
    method_count: number;
    vector_method_count: number;
    suite_count: number;
    replicates_per_condition: number;
    coverage_expected: number;
    vector_coverage_expected: number;
    manifest: {
      total_datasets: number;
      by_suite: Record<string, number>;
      models_rep0_hashes: Array<{
        case: string;
        seed: number;
        n_samples: number;
        x_features: number;
        sha256: string;
      }>;
    };
  };
  leaderboard: LeaderboardEntry[];
  low_dim_leaderboard: LowDimEntry[];
  vector_only: Array<{ method: string; name: string; rmse_nats: number; null_rmse_nats: number }>;
  historical_points: HistoricalPoint[];
  case_order: string[];
  fitted_matrix: Record<string, Record<string, FittedCell>>;
  per_case_frontier: FrontierEntry[];
  multi_index_matrix: Record<string, Record<string, FittedCell>>;
  multi_index_frontier: FrontierEntry[];
  vector_vector_matrix: Record<string, Record<string, FittedCell>>;
  vector_vector_frontier: FrontierEntry[];
  additive_curves: Record<string, Record<string, NoisePoint[]>>;
  fixed_curves: Record<string, Record<string, NoisePoint[]>>;
  benchmarks: {
    suites: Array<{
      id: string;
      name: string;
      short_name: string;
      seed: number;
      n_samples: number;
      x_features?: number;
      x_features_list?: number[];
      informative_features?: number;
      informative_list?: number[];
      y_features: number;
      replicates: number;
      conditions: number;
      description: string;
    }>;
    fitted_model_cases: BenchmarkCaseMeta[];
    multi_index_cases: BenchmarkCaseMeta[];
    vector_vector_cases: BenchmarkCaseMeta[];
    noise_channels: NoiseChannelMeta[];
  };
  challenges: ChallengeMeta[];
  literature: {
    papers: PaperEntry[];
    benchmark_history: BenchmarkHistoryItem[];
    benchmark_comparison: Array<{
      name: string;
      repo: string;
      focus: string;
      max_dim: string;
      format: string;
      live_leaderboard: string;
    }>;
    wanted_baselines: Array<{
      name: string;
      family: string;
      reason: string;
    }>;
  };
}
