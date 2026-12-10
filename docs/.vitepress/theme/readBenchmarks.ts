import { readFileSync } from 'node:fs'
import type { Benchmark } from './benchmarks.data'

// Shared by the data loaders of benchmarks/results/ and its subfolders.
export function readBenchmarks(files: string[]): Benchmark[] {
  return files
    .map((file) => JSON.parse(readFileSync(file, 'utf8')) as Benchmark)
    .filter((b) => b.format_version === 1)
    .sort((a, b) => (a.dataset.display_name ?? a.dataset.name).localeCompare(b.dataset.display_name ?? b.dataset.name))
}
