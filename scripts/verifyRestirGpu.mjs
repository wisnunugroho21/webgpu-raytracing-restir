// Run with Node 22+ in the renderer's project root. Uses the project's Vite and a temporary Edge profile.
// Runs production WGSL via Vite, including a diagnostic shift entry point.
import { spawn } from "node:child_process";
import { createRequire } from "node:module";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { resolve, join } from "node:path";
import { pathToFileURL } from "node:url";
import { once } from "node:events";
const requireFromProject = createRequire(resolve("package.json"));
const { createServer } = await import(
  pathToFileURL(
    requireFromProject
      .resolve("vite/package.json")
      .replace(/package\.json$/, "dist/node/index.js"),
  )
);
const edge =
  process.env.EDGE_PATH ||
  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
let reportFinished;
const finished = new Promise((r) => (reportFinished = r));
let failed = false;
const server = await createServer({
  server: { host: "127.0.0.1", port: 52365, hmr: false, open: false },
  optimizeDeps: {
    include: ["@gltf-transform/core", "@gltf-transform/extensions"],
  },
  plugins: [
    {
      name: "renderer-audit",
      configureServer(server) {
        server.middlewares.use("/audit", (req, res) => {
          res.setHeader("Content-Type", "text/html");
          res.end(
            '<canvas width=128 height=128></canvas><script type="module">(' +
              browserChecks.toString() +
              ")()</script>",
          );
        });
        server.middlewares.use("/results", async (req, res) => {
          let b = "";
          for await (const x of req) b += x;
          res.end("ok");
          console.log(b);
          if (b.includes('"error":')) failed = true;
          if (b === '"done"') reportFinished();
        });
      },
    },
  ],
});
const profile = await mkdtemp(join(tmpdir(), "restir-verify-"));
let browser, timer;
try {
  await server.listen();
  browser = spawn(
    edge,
    [
      "--headless=new",
      "--edge-skip-compat-layer-relaunch",
      "--no-first-run",
      "--disable-extensions",
      "--disable-background-networking",
      "--user-data-dir=" + profile,
      "--enable-gpu",
      server.resolvedUrls.local[0] + "audit",
    ],
    { windowsHide: true, stdio: "ignore" },
  );
  await Promise.race([
    finished,
    once(browser, "exit").then(() => {
      throw Error("Edge exited before completing checks");
    }),
    new Promise((_, reject) => {
      timer = setTimeout(
        () => reject(Error("WebGPU checks timed out")),
        240000,
      );
    }),
  ]);
  if (failed) process.exitCode = 1;
} finally {
  clearTimeout(timer);
  if (browser?.pid && browser.exitCode === null) {
    const exit = once(browser, "exit");
    browser.kill();
    await exit;
  }
  await server.close();
  await rm(profile, {
    recursive: true,
    force: true,
    maxRetries: 5,
    retryDelay: 250,
  }).catch((e) => console.warn("Temporary Edge profile retained", e.message));
}
async function browserChecks() {
  const log = (v) =>
    fetch("/results", { method: "POST", body: JSON.stringify(v) });
  window.onerror = (m, src, line, col, e) =>
    log({ error: String(m), stack: e?.stack });
  window.onunhandledrejection = (e) =>
    log({ error: String(e.reason), stack: e.reason?.stack });
  try {
    const { PathTracerRenderer, DEFAULT_RENDERER_SETTINGS: defaults } =
      await import("/src/renderer/PathTracerRenderer.ts");
    const { PATH_RESERVOIR_WORDS: words, STRUCT_FIELD_OFFSETS } =
      await import("/src/renderer/GpuStructs.ts");
    const offsets = STRUCT_FIELD_OFFSETS.PathReservoir;
    const W = offsets.weightSum / 4,
      P = offsets.targetPdf / 4,
      flagsOffset = offsets.M_and_flags / 4;
    const c = document.querySelector("canvas");
    let errors = 0;
    const r = await PathTracerRenderer.create(c, {
      onError: (m) => {
        if (++errors <= 4) log({ error: m });
      },
    });
    await log([r.activeAdapter, r.capabilities]);
    const device = r.gpu.device;
    const resize = (w = 128) =>
      r.resize(w / devicePixelRatio, w / devicePixelRatio);
    resize();
    const draw = () => r.renderFrame(performance.now());
    const sync = async () => {
      await device.queue.onSubmittedWorkDone();
      if (errors) throw Error("GPU errors " + errors);
    };
    const read = async (tex) => {
      const isBuf = tex instanceof GPUBuffer;
      let stride = isBuf
        ? 0
        : { rgba32float: 16, rgba16float: 8, rgba8unorm: 4 }[tex.format];
      const size = isBuf ? tex.size : tex.width * tex.height * stride;
      const b = device.createBuffer({
        size,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      const e = device.createCommandEncoder();
      if (isBuf) e.copyBufferToBuffer(tex, 0, b, 0, size);
      else
        e.copyTextureToBuffer(
          { texture: tex },
          { buffer: b, bytesPerRow: tex.width * stride },
          [tex.width, tex.height],
        );
      device.queue.submit([e.finish()]);
      await b.mapAsync(GPUMapMode.READ);
      const a = new (
        isBuf
          ? Uint32Array
          : stride === 16
            ? Float32Array
            : stride === 8
              ? Float16Array
              : Uint8Array
      )(b.getMappedRange().slice(0));
      b.destroy();
      return a;
    };
    const res = () => r.frameGraph.viewportResources;
    const temporal = () =>
      read(
        res().pathReservoirTemporalBuffers[r.frameGraph.latestTemporalIndex],
      );
    const set = (o) =>
      r.updateSettings({
        ...defaults,
        pathSamplingDivisor: 1,
        reuseSamplingDivisor: 1,
        denoiserIterations: 4,
        spatialTaps: 3,
        enableSubpixelJitter: true,
        ...o,
      });
    await log(
      "1080p GPU timing, 60 warm-up + 60 measured real-time frames; 10 + 30 full-quality",
    );
    r.resize(1920 / devicePixelRatio, 1080 / devicePixelRatio);
    for (const profile of ["realtime", "moving", "full-quality"]) {
      if (profile === "full-quality") set({});
      else r.updateSettings(defaults);
      const durations = [];
      const warmup = profile === "full-quality" ? 10 : 60;
      const measured = profile === "full-quality" ? 30 : 60;
      for (let i = 0; i < warmup + measured; i++) {
        if (profile === "moving") r.camera.orbit(0.18, 0);
        draw();
        await sync();
        if (i >= warmup)
          durations.push(r.profiler.passTimings.map((x) => x.durationMs));
      }
      const median = (a) => a.sort((x, y) => x - y)[Math.floor(a.length / 2)];
      const totals = durations.map((a) => a.reduce((x, y) => x + y, 0));
      const medMs = median(totals);
      await log({
        profile,
        w: res().width,
        h: res().height,
        medMs,
        gpuFps: 1000 / medMs,
        p95Ms: totals[Math.floor((totals.length - 1) * 0.95)],
        passes: r.profiler.passTimings.map((x, i) => [
          x.name,
          median(durations.map((a) => a[i])),
        ]),
      });
    }
    r.updateSettings(defaults);
    for (let i = 0; i < 60; i++) {
      draw();
      await sync();
    }
    const startFrame = r.frameIndex;
    const startTime = performance.now();
    r.start();
    await new Promise((resolve) => setTimeout(resolve, 4000));
    r.stop();
    await sync();
    const elapsed = (performance.now() - startTime) / 1000;
    await log({
      animationLoop: "headless rAF",
      resolution: [res().width, res().height],
      frames: r.frameIndex - startFrame,
      elapsedSeconds: elapsed,
      deliveredFps: (r.frameIndex - startFrame) / elapsed,
    });
    r.loadDefaultCornellScene();
    resize();
    await log(
      "Default Cornell, 256 full-quality and 1024 real-time frames per reuse mode. Arrays report mean and standard deviation of frame means.",
    );
    {
      const N = 128 ** 2;
      const luma = (a, i) =>
        a[i] * 0.2126 + a[i + 1] * 0.7152 + a[i + 2] * 0.0722;
      const mean = (a) => a.reduce((v, x) => v + x, 0) / a.length;
      const stats = (a) => [
        mean(a),
        Math.sqrt(mean(a.map((x) => (x - mean(a)) ** 2))),
      ];
      for (const preset of ["full-quality", "realtime"])
        for (const [t, s] of [
          [false, false],
          [false, true],
          [true, false],
          [true, true],
        ]) {
          r.frameIndex = 0;
          r.accumFrameCount = 0;
          set({
            ...(preset === "realtime"
              ? {
                  pathSamplingDivisor: defaults.pathSamplingDivisor,
                  reuseSamplingDivisor: defaults.reuseSamplingDivisor,
                  spatialTaps: 1,
                  enableSubpixelJitter: false,
                }
              : {}),
            enableTemporalReuse: t,
            enableSpatialReuse: s,
            debugMode: "splitReference",
            enableDenoiser: false,
          });
          let indirect = [],
            direct = [],
            emissive = 0,
            albedo,
            aboveOldCap = 0,
            nz = 0,
            types = [0, 0, 0, 0];
          const frames = preset === "realtime" ? 1024 : 256;
          for (let f = 0; f < frames; f++) {
            draw();
            const a = res();
            if (f === 0) {
              albedo = await read(a.gbufferAlbedoMetallic[0]);
              const em = await read(a.gbufferEmissive);
              for (let i = 0; i < 4 * N; i += 4) emissive += luma(em, i) / N;
            }
            const [raw, d, b] = await Promise.all([
              read(a.rawIndirectTex),
              read(a.directLightTex),
              temporal(),
            ]);
            let I = 0,
              D = 0;
            const weights = new Float32Array(b.buffer);
            for (let i = 0; i < 4 * N; i += 4) {
              D += luma(d, i);
              const m = albedo[i + 3] / 255;
              for (let j = 0; j < 3; j++)
                I +=
                  raw[i + j] *
                  Math.max(0.05, (albedo[i + j] / 255) * (1 - m) + m) *
                  [0.2126, 0.7152, 0.0722][j];
              const w = weights[(i / 4) * words + W];
              if (w > 25) aboveOldCap++;
              if (!Number.isFinite(w)) throw Error("Nonfinite reservoir W");
              if (w > 0) nz++;
              types[(b[(i / 4) * words + flagsOffset] >>> 20) & 3]++;
            }
            indirect.push(I / N);
            direct.push(D / N);
          }
          const reference = await read(res().referenceAccumTex[1]);
          let refY = 0;
          for (let i = 0; i < N * 4; i += 4) refY += luma(reference, i) / N;
          const total = mean(indirect) + mean(direct) + emissive;
          const relativeMeanError =
            Math.abs(total - refY) / Math.max(refY, 1e-10);
          await log({
            preset,
            t,
            s,
            indirect: stats(indirect),
            direct: stats(direct),
            emissive,
            refY,
            total,
            relativeMeanError,
            aboveOldCap,
            nz,
            types,
            spp: r.accumFrameCount,
          });
          // Smoke tolerance for this finite set of stochastic Cornell samples.
          if (!Number.isFinite(total) || relativeMeanError > 0.03)
            throw Error("Reference mean mismatch");
          if (!t && !s && aboveOldCap === 0)
            throw Error("Initial contribution weights appear capped");
        }
    }
    await log("Actual GPU tile-sampling weight audit on an odd-sized viewport");
    {
      r.resize(131 / devicePixelRatio, 129 / devicePixelRatio);
      const opts = {
        maxBounces: 1,
        enableTemporalReuse: false,
        enableSpatialReuse: false,
        enableDenoiser: false,
      };
      const hash = (input) => {
        const state = (Math.imul(input, 747796405) + 2891336453) >>> 0;
        const word =
          Math.imul((state >>> ((state >>> 28) + 4)) ^ state, 277803737) >>> 0;
        return ((word >>> 22) ^ word) >>> 0;
      };
      const frame = 0;
      const seedFor = (x, y) =>
        hash(
          (Math.imul(x, 1973) +
            Math.imul(y, 9277) +
            Math.imul(frame, 26699) +
            Math.imul(1907, 374761393)) >>>
            0,
        );
      const render = async (divisor) => {
        set({ ...opts, pathSamplingDivisor: divisor });
        r.frameIndex = frame;
        draw();
        return temporal();
      };
      const baseline = await render(1),
        baselineF = new Float32Array(baseline.buffer);
      const width = res().width,
        height = res().height;
      for (const divisor of [2, 4, 8, 16]) {
        const sample = await render(divisor),
          sampleF = new Float32Array(sample.buffer);
        const tileW = divisor >= 8 ? 4 : 2,
          tileH = divisor / tileW;
        let testedNonzero = 0,
          nulls = 0,
          wrong = 0;
        for (let y = 0; y < height; y++)
          for (let x = 0; x < width; x++) {
            const i = (y * width + x) * words;
            const baseM = baseline[i + flagsOffset] & 4095;
            const sampleM = sample[i + flagsOffset] & 4095;
            const chosen =
              (seedFor(Math.floor(x / tileW), Math.floor(y / tileH)) &
                (divisor - 1)) ===
              (y % tileH) * tileW + (x % tileW);
            if (sampleM !== baseM) wrong++;
            if (chosen && baselineF[i + W] > 0) {
              testedNonzero++;
              const expected = baselineF[i + W] * divisor;
              if (
                Math.abs(sampleF[i + W] / expected - 1) > 1e-5 ||
                Math.abs(sampleF[i + P] / baselineF[i + P] - 1) > 1e-5
              )
                wrong++;
            } else if (!chosen) {
              nulls++;
              if (
                sampleF[i + W] !== 0 ||
                sampleF[i + P] !== 0 ||
                ((sample[i + flagsOffset] >>> 20) & 3) !== 0
              )
                wrong++;
            }
          }
        await log({ divisor, testedNonzero, nulls, wrong });
        if (wrong || !testedNonzero)
          throw Error("Tile sampling compensation mismatch");
      }
      resize();
    }
    await log("Real-time dynamic-camera energy check, 512 frames");
    {
      set({ ...defaults, enableDenoiser: false, debugMode: "splitReference" });
      const pose = r.camera.getState();
      let total = 0,
        reference = 0,
        N = 128 * 128;
      const luma = (a, i) =>
        a[i] * 0.2126 + a[i + 1] * 0.7152 + a[i + 2] * 0.0722;
      for (let f = 0; f < 512; f++) {
        r.camera.orbit(f % 2 === 0 ? 0.25 : -0.25, 0);
        draw();
        const a = res(),
          parity = (r.frameIndex - 1) % 2;
        const [raw, d, em, alb, ref] = await Promise.all([
          read(a.rawIndirectTex),
          read(a.directLightTex),
          read(a.gbufferEmissive),
          read(a.gbufferAlbedoMetallic[parity]),
          read(a.referenceAccumTex[parity]),
        ]);
        for (let i = 0; i < 4 * N; i += 4) {
          const m = alb[i + 3] / 255;
          total += luma(d, i) + luma(em, i);
          for (let j = 0; j < 3; j++)
            total +=
              raw[i + j] *
              Math.max(0.05, (alb[i + j] / 255) * (1 - m) + m) *
              [0.2126, 0.7152, 0.0722][j];
          reference += luma(ref, i);
        }
      }
      const relativeMeanError = Math.abs(total - reference) / reference;
      await log({
        dynamic: true,
        total: total / (512 * N),
        reference: reference / (512 * N),
        relativeMeanError,
      });
      if (!Number.isFinite(total) || relativeMeanError > 0.05)
        throw Error("Dynamic reference mean mismatch");
      r.camera.restoreState(pose);
    }
    await log("Temporal history. HDRI, sun, SVGF and spatial reuse disabled.");
    r.frameIndex = 0;
    {
      const params = {
        enableDenoiser: false,
        enableSpatialReuse: false,
        enableHdri: false,
      };
      set({ ...params, maxBounces: 6 });
      for (let i = 0; i < 16; i++) {
        draw();
        await sync();
      }
      const summarize = async (label) => {
        const b = await temporal(),
          raw = await read(res().rawIndirectTex);
        let lit = 0,
          old = 0,
          tooLong = 0,
          max = 0;
        for (let i = 0; i < b.length; i += words) {
          const flag = b[i + flagsOffset],
            len = (flag >>> 16) & 15,
            age = flag >>> 22;
          if (len > 2) tooLong++;
          if (age > 0) old++;
          const lum =
            raw[(i / words) * 4] +
            raw[(i / words) * 4 + 1] +
            raw[(i / words) * 4 + 2];
          if (lum > 0) lit++;
          max = Math.max(max, lum);
        }
        await log({
          label,
          emissive: r.scene.getStats().emissiveTriangles,
          lit,
          old,
          tooLong,
          max,
        });
        return { lit, tooLong, old };
      };
      await summarize("6 bounces");
      set({ ...params, maxBounces: 1 });
      draw();
      if ((await summarize("1 bounce")).tooLong !== 0)
        throw Error("Stale overlength paths");
      set({ ...params, maxBounces: 3 });
      r.frameIndex = 0;
      for (let i = 0; i < 16; i++) {
        draw();
        await sync();
      }
      await summarize("fresh 3-bounce run");
      for (const instance of r.scene.getInstanceSummaries())
        if (/Room|Orb/.test(instance.name))
          r.toggleInstanceVisibility(instance.id);
      for (let i = 0; i < 12; i++) {
        draw();
        if ([0, 1, 5, 11].includes(i))
          if ((await summarize("all off frame " + (i + 1))).lit !== 0)
            throw Error("Stale illumination");
      }
      set({ ...params, maxBounces: 3, enableTemporalReuse: false });
      draw();
      await summarize("reuse off");
    }
    for (const instance of r.scene.getInstanceSummaries())
      if (/Room|Orb/.test(instance.name))
        r.toggleInstanceVisibility(instance.id);
    await log(
      "Same-pixel shift identity and two-way shift across neighboring pixels. Errors over 1%.",
    );
    {
      const compile = async (code, pass) =>
        device.createComputePipelineAsync({
          layout: device.createPipelineLayout({
            bindGroupLayouts: [
              r.layouts.frameLayout,
              r.layouts.sceneLayout,
              r.layouts.gbufferLayout,
              pass.passLayout,
            ],
          }),
          compute: {
            module: device.createShaderModule({ code }),
            entryPoint: "main",
          },
        });
      const spatial = (await import("/src/shaders/restir/pt_spatial.wgsl"))
        .default;
      const code =
        spatial.slice(0, spatial.indexOf("@compute")) +
        `
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) gid : vec3<u32>){
 let idx=gid.y * frame.resolution_frame_accum.x + gid.x;
 let surf=loadPrimarySurface(vec2<i32>(gid.xy),vec2<f32>(frame.resolution_frame_accum.xy));
 var orig=inReservoirs[idx];
 var pos=surf.position;
 let shifted=shiftPath(surf,orig,&pos);
 orig.weightSum=shifted.targetPdf;
 let neighbor=vec2<i32>(vec2<u32>(min(gid.x+1u,frame.resolution_frame_accum.x-1u),gid.y));
 let q=loadPrimarySurface(neighbor,vec2<f32>(frame.resolution_frame_accum.xy));
 var qPre=q.position;
 let fwd=shiftPath(q,orig,&qPre);
 var inverse=ShiftResult(vec3<f32>(0),0,0,false);
 if (fwd.valid) {
   var mapped=orig;
   mapped.rcPreVertexPos=qPre;
   mapped.targetPdf=fwd.targetPdf;
   var pPre=surf.position;
   inverse=shiftPath(surf,mapped,&pPre);
 }
 orig.rcIrradiance=vec3<f32>(fwd.targetPdf,inverse.targetPdf,fwd.jacobian*inverse.jacobian);
 outReservoirs[idx]=orig;
}`;
      const sp = r.spatialPass;
      const pipeline = await compile(code, sp);
      for (const sun of [false, true]) {
        r.frameIndex = 0;
        set({
          enableSunLight: sun,
          sunAzimuthDeg: 0,
          sunElevationDeg: 10,
          minReconnectRoughness: 0.5,
          enableTemporalReuse: false,
          enableSpatialReuse: false,
          enableDenoiser: false,
        });
        const byType = Array.from({ length: 4 }, () => ({
          valid: 0,
          rejected: 0,
          wrong: 0,
          cross: 0,
          inverseWrong: 0,
          ratio: 1,
        }));
        for (let f = 0; f < 64; f++) {
          draw();
          const e = device.createCommandEncoder(),
            p = e.beginComputePass();
          p.setPipeline(pipeline);
          [
            r.getFrameBindGroup(),
            r.getSceneBindGroup(),
            r.getGBufferBindGroup(f % 2),
            sp.cachedIter0Groups[r.frameGraph.latestTemporalIndex],
          ].forEach((g, i) => p.setBindGroup(i, g));
          p.dispatchWorkgroups(16, 16);
          p.end();
          device.queue.submit([e.finish()]);
          const b = await read(res().pathReservoirSpatialBuffers[0]);
          const data = new Float32Array(b.buffer);
          for (let j = 0; j < b.length; j += words) {
            const flags = b[j + flagsOffset],
              type = (flags >>> 20) & 3;
            if (!type) continue;
            const stats = byType[type];
            const ratio = data[j + W] / data[j + P];
            if (!ratio) stats.rejected++;
            else {
              stats.valid++;
              if (Math.abs(ratio - 1) > 0.01) stats.wrong++;
              stats.ratio = Math.max(stats.ratio, ratio);
            }
            const ii = j + offsets.rcIrradiance / 4;
            if (data[ii] > 0) {
              stats.cross++;
              if (
                Math.abs(data[ii + 1] / data[j + P] - 1) > 0.01 ||
                Math.abs(data[ii + 2] - 1) > 0.01
              )
                stats.inverseWrong++;
            }
          }
        }
        await log({ sun, byType });
        if (
          byType
            .slice(1)
            .some(
              (stats) =>
                !stats.valid ||
                stats.rejected ||
                stats.wrong ||
                !stats.cross ||
                stats.inverseWrong,
            )
        ) {
          throw Error("Hybrid shift identity or reciprocity failed");
        }
      }
    }
    await log("Two spatial passes, split reference and GLB loading");
    {
      r.frameIndex = 0;
      set({
        spatialPassCount: 2,
        debugMode: "splitReference",
        enableSunLight: true,
      });
      for (const name of [
        "checkered_cube",
        "pbr_torus_knot",
        "emissive_lantern",
      ]) {
        await r.importModelUrl("/models/" + name + ".glb");
        draw();
        await sync();
        await log([name, r.scene.getStats()]);
      }
      resize(256);
      draw();
      await sync();
    }
    await sync();
    await log({ errors });
    r.stop();
  } catch (e) {
    await log({ error: String(e), stack: e.stack });
  } finally {
    await log("done");
  }
}
