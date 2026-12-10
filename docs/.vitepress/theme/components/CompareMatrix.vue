<script setup lang="ts">
type Cell = 'yes' | 'no' | 'partial'
const tools = ['scikit-link', 'Featuretools', 'getML community', 'skrub']
const rows: { label: string; cells: Cell[] }[] = [
  { label: 'scikit-learn estimator API', cells: ['yes', 'partial', 'no', 'yes'] },
  { label: 'Learns conditions inside aggregations', cells: ['yes', 'no', 'no', 'no'] },
  { label: 'Native relational trees and forests', cells: ['yes', 'no', 'no', 'no'] },
  { label: 'Windows and macOS without Docker', cells: ['yes', 'yes', 'no', 'yes'] },
  { label: 'PyPI release in the 12 months to 2026-12-09', cells: ['yes', 'no', 'no', 'yes'] },
]
const text: Record<string, string> = { yes: 'Yes', no: 'No', partial: 'Partial' }
</script>

<template>
  <div class="matrix" role="region" aria-label="Feature comparison" tabindex="0">
    <table>
      <thead>
        <tr>
          <th scope="col"><span class="visually-hidden">Capability</span></th>
          <th v-for="(tool, i) in tools" :key="tool" scope="col" :class="{ ours: i === 0 }">
            {{ tool }}
          </th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="row in rows" :key="row.label">
          <th scope="row">{{ row.label }}</th>
          <td v-for="(cell, i) in row.cells" :key="i" :class="{ ours: i === 0 }">
            <span :class="['mark', cell]" :title="text[cell]">
              <svg aria-hidden="true" viewBox="0 0 16 16">
                <path v-if="cell === 'yes'" d="M3.5 8.5l3 3 6-7" />
                <template v-else-if="cell === 'partial'">
                  <circle cx="8" cy="8" r="5" />
                  <path class="half" d="M8 3a5 5 0 0 1 0 10z" />
                </template>
                <circle v-else cx="8" cy="8" r="2" class="dot" />
              </svg>
              <span class="visually-hidden">{{ text[cell] }}</span>
            </span>
          </td>
        </tr>
      </tbody>
    </table>
  </div>
</template>

<style scoped>
.matrix { margin: 1.5rem 0 2rem; overflow-x: auto; border: 1px solid var(--vp-c-divider); border-radius: 14px; }
table { display: table; width: 100%; margin: 0; border: 0; border-collapse: collapse; border-radius: 0; font-size: .88rem; }
tr { border: 0; background: transparent !important; }
th, td { border: 0; border-bottom: 1px solid var(--vp-c-divider); padding: .85rem 1rem; text-align: center; vertical-align: middle; }
tbody tr:last-child th, tbody tr:last-child td { border-bottom: 0; }
thead th { background: var(--vp-c-bg-soft); color: var(--vp-c-text-2); font-size: .78rem; font-weight: 600; line-height: 1.3; }
thead th small { display: block; margin-top: .2rem; color: var(--vp-c-text-3); font: 500 .66rem/1 var(--vp-font-family-mono); text-transform: uppercase; letter-spacing: .05em; }
tbody th { text-align: left; font-weight: 500; color: var(--vp-c-text-1); min-width: 13rem; }
.ours { background: var(--vp-c-brand-soft) !important; }
thead .ours { color: var(--vp-c-brand-1); box-shadow: inset 0 3px var(--sl-pattern); }
.mark { display: inline-grid; place-items: center; width: 1.6rem; height: 1.6rem; border-radius: 50%; font-weight: 700; font-size: .85rem; }
.mark.yes { background: color-mix(in srgb, var(--sl-pattern) 12%, transparent); color: var(--vp-c-brand-1); }
.mark.no { color: var(--vp-c-text-3); }
.mark.partial { background: color-mix(in srgb, var(--sl-sample) 16%, transparent); color: var(--sl-sample); }
.mark svg { width: 1rem; height: 1rem; fill: none; stroke: currentColor; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }
.mark .half { fill: currentColor; stroke: none; }
.mark .dot { fill: currentColor; stroke: none; }
.matrix td, .matrix th { position: relative; }
.visually-hidden { position: absolute; top: 0; left: 0; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
</style>
