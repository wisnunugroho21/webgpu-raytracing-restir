import fs from 'node:fs';
import path from 'node:path';
import type { Plugin } from 'vite';

/**
 * Matches `#include "relative/path.wgsl"` or `// #include "relative/path.wgsl"`
 * so WGSL headers remain valid even in editors that expect commented pragmas.
 */
const INCLUDE_PATTERN = /^\s*(?:\/\/\s*)?#include\s+["']([^"']+)["']\s*$/gm;

/**
 * Recursively resolves `#include "relative/path.wgsl"` directives inside WGSL
 * shader modules with once-per-entry deduplication so shared headers never
 * produce duplicate struct or binding declarations.
 *
 * @param filePath - Absolute or relative path to the WGSL entry/header file.
 * @param includedFiles - Set tracking already-emitted canonical paths for `#pragma once` behavior.
 * @param onDependency - Optional callback invoked for each resolved dependency (used for Vite HMR watch).
 * @returns Flattened WGSL source string ready for `device.createShaderModule()`.
 */
export function resolveWgslIncludes(
  filePath: string,
  includedFiles: Set<string>,
  onDependency?: (depPath: string) => void
): string {
  const normalizedPath = path.resolve(filePath);
  if (includedFiles.has(normalizedPath)) {
    return '';
  }
  includedFiles.add(normalizedPath);
  onDependency?.(normalizedPath);

  const source = fs.readFileSync(normalizedPath, 'utf-8');
  const directory = path.dirname(normalizedPath);

  return source.replace(INCLUDE_PATTERN, (_match: string, relativeImport: string) => {
    const resolvedImport = path.resolve(directory, relativeImport);
    if (!fs.existsSync(resolvedImport)) {
      throw new Error(
        `WGSL include not found: "${relativeImport}" referenced from "${normalizedPath}"`
      );
    }
    const nestedSource = resolveWgslIncludes(resolvedImport, includedFiles, onDependency);
    const label = path.relative(process.cwd(), resolvedImport).replace(/\\/g, '/');
    return nestedSource.length > 0
      ? `// --- begin include: ${label} ---\n${nestedSource}\n// --- end include: ${label} ---`
      : '';
  });
}

/**
 * Vite plugin that intercepts `.wgsl` module imports at pre-transform time,
 * expands all `#include` directives into a single string default export, and
 * registers each header with Vite's file watcher for instant shader HMR.
 */
export function wgslIncludePlugin(): Plugin {
  return {
    name: 'vite-plugin-wgsl-include',
    enforce: 'pre',
    load(id: string) {
      const cleanId = id.split('?')[0] ?? id;
      if (!cleanId.endsWith('.wgsl')) {
        return null;
      }

      const includedFiles = new Set<string>();
      const bundledSource = resolveWgslIncludes(cleanId, includedFiles, (depPath) => {
        this.addWatchFile(depPath);
      });

      return {
        code: `export default ${JSON.stringify(bundledSource)};`,
        map: null,
      };
    },
  };
}
