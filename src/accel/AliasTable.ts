/**
 * Precomputed Vose Alias Table enabling O(1) discrete importance sampling
 * without binary search over a CDF (critical for warp coherence on GPUs).
 */
export interface AliasTableResult {
  /** Threshold probability in `[0, 1]` for picking the primary bucket index. */
  readonly prob: Float32Array;
  /** Fallback bucket index chosen when the coin-flip random number `>= prob[i]`. */
  readonly alias: Uint32Array;
  /** Exact normalized probability mass `weight[i] / totalWeight` for PDF evaluation. */
  readonly pmf: Float32Array;
  /** Unnormalized sum of all input weights. */
  readonly totalWeight: number;
}

/**
 * Builds Vose's Alias Table in O(N) time by pairing under-filled (`scaled < 1`)
 * and over-filled (`scaled >= 1`) probability buckets until every column sums to 1.
 *
 * @param weights - Non-negative importance weights (e.g., `area * luminance` per emissive triangle).
 * @returns Alias table arrays ready for packing into `EmissiveTriangleGPU`.
 */
export function buildAliasTable(weights: Float32Array | readonly number[]): AliasTableResult {
  const n = weights.length;
  if (n === 0) {
    return {
      prob: new Float32Array(0),
      alias: new Uint32Array(0),
      pmf: new Float32Array(0),
      totalWeight: 0,
    };
  }

  let totalWeight = 0;
  for (let i = 0; i < n; i++) {
    const w = Math.max(0, weights[i] ?? 0);
    totalWeight += w;
  }

  const prob = new Float32Array(n);
  const alias = new Uint32Array(n);
  const pmf = new Float32Array(n);

  if (totalWeight <= 1e-12) {
    const uniform = 1.0 / n;
    for (let i = 0; i < n; i++) {
      prob[i] = 1.0;
      alias[i] = i;
      pmf[i] = uniform;
    }
    return { prob, alias, pmf, totalWeight: 0 };
  }

  const scaled = new Float64Array(n);
  const small: number[] = [];
  const large: number[] = [];

  for (let i = 0; i < n; i++) {
    const p = Math.max(0, weights[i] ?? 0) / totalWeight;
    pmf[i] = p;
    const s = p * n;
    scaled[i] = s;
    if (s < 1.0) {
      small.push(i);
    } else {
      large.push(i);
    }
  }

  while (small.length > 0 && large.length > 0) {
    const l = small.pop()!;
    const g = large.pop()!;
    const scaledL = scaled[l] ?? 0;
    const scaledG = scaled[g] ?? 0;

    prob[l] = scaledL;
    alias[l] = g;

    const updatedG = scaledG + scaledL - 1.0;
    scaled[g] = updatedG;
    if (updatedG < 1.0) {
      small.push(g);
    } else {
      large.push(g);
    }
  }

  while (large.length > 0) {
    const g = large.pop()!;
    prob[g] = 1.0;
    alias[g] = g;
  }

  while (small.length > 0) {
    const l = small.pop()!;
    prob[l] = 1.0;
    alias[l] = l;
  }

  return { prob, alias, pmf, totalWeight };
}

/**
 * Samples an index in O(1) time from a precomputed Alias Table using two
 * independent uniform random numbers `u1, u2` in `[0, 1)`.
 *
 * @param table - Precomputed alias table.
 * @param u1 - Uniform random number selecting the table column.
 * @param u2 - Uniform random coin flip selecting primary vs. alias entry.
 * @returns Sampled element index distributed proportionally to `table.pmf`.
 */
export function sampleAliasTable(
  table: AliasTableResult,
  u1: number,
  u2: number
): number {
  const n = table.prob.length;
  if (n === 0) {
    return 0;
  }
  const col = Math.min(n - 1, Math.floor(u1 * n));
  return u2 < (table.prob[col] ?? 1.0) ? col : (table.alias[col] ?? col);
}
