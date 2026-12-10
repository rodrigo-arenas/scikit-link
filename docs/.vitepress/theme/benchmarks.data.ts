// Benchmark results produced by `benchmarks/` at the root of the repository,
// one JSON file per dataset and task (format_version 1). The page shows an
// empty state until results exist; numbers are never written by hand.
import { readBenchmarks } from './readBenchmarks'

export interface BenchmarkResult {
  method: string
  label?: string
  family: string
  source: 'run' | 'reported'
  reference?: string
  score_mean: number
  score_std?: number | null
  fit_seconds?: number | null
  peak_memory_mb?: number | null
  n_features?: number | null
  params?: { splits_digest?: string; [name: string]: unknown }
}

export interface Benchmark {
  format_version: number
  dataset: {
    name: string
    display_name?: string
    task: string
    source?: string
    url?: string
    n_entities?: number
    // Samples of the task; more than n_entities when an entity has several cutoffs.
    n_samples?: number
    tables: { name: string; rows: number; columns: number }[]
  }
  metric: { name: string; higher_is_better: boolean }
  protocol: { split: string; n_splits?: number; seeds?: number[] | number; notes?: string | string[] }
  environment: { sklink_version?: string; cpu?: string; date?: string }
  results: BenchmarkResult[]
}

declare const data: Benchmark[]
export { data }

export default {
  watch: ['../../../benchmarks/results/*.json'],
  load: readBenchmarks,
}
