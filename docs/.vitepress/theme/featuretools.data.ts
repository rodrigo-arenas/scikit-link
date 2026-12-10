// Featuretools (DFS) against RelationalFeaturizer, both run on one machine so
// that fit times and memory compare. These files sit in a subfolder because the
// main result files hold runs from other machines.
import type { Benchmark } from './benchmarks.data'
import { readBenchmarks } from './readBenchmarks'

declare const data: Benchmark[]
export { data }

export default {
  watch: ['../../../benchmarks/results/featuretools/*.json'],
  load: readBenchmarks,
}
