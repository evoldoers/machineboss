/**
 * Fused Plan7+transducer single-sequence GPU dispatcher.
 *
 * One sequence, parallelism within each output position: the threads of one
 * workgroup share the DP rows between them, with barriers between phases.
 *
 * Falls back to the batch kernel (B=1) if the DP cells do not fit in workgroup
 * memory (16 KB by default).
 */

import {
  createPipeline, createStorageBuffer,
  createEmptyBuffer, createBindGroup, readBuffer,
} from './pipeline.mjs';
import {
  packFusedPlan7ModelData, fusedPlan7BatchGPU, fusedPlan7ShaderSource,
  fusedPlan7Constants, withGPUValidation,
} from './fused-plan7-batch.mjs';

/**
 * Next power of 2 >= n.
 */
function nextPow2(n) {
  if (n <= 1) return 1;
  return 1 << (32 - Math.clz32(n - 1));
}

/**
 * Run fused Plan7+transducer Forward/Viterbi on GPU for a single sequence.
 *
 * @param {GPUDevice} device
 * @param {Object} fusedData - FusedPlan7Data from buildFusedPlan7
 * @param {Uint32Array} outputSeq - Tokenized output sequence
 * @param {string} [semiringType='logsumexp'] - 'logsumexp' or 'maxplus'
 * @returns {Promise<number>} log-likelihood
 */
export async function fusedPlan7SingleGPU(device, fusedData, outputSeq, semiringType = 'logsumexp') {
  const { K, S_td } = fusedData;
  const Lo = outputSeq.length;

  // Fall back to batch kernel if the cells don't fit in workgroup memory
  const nRows = 2 * K + 3;
  const nCells = 3 * nRows * S_td;
  const otherVars = 16;  // terminal, any_changed, keep_going (rounded up)
  if (nCells * 4 + otherVars > device.limits.maxComputeWorkgroupStorageSize) {
    const results = await fusedPlan7BatchGPU(device, fusedData, [outputSeq], semiringType);
    return results[0];
  }

  const wgSize = Math.min(nextPow2(nRows),
    device.limits.maxComputeWorkgroupSizeX,
    device.limits.maxComputeInvocationsPerWorkgroup);

  // Pack model data
  const modelData = packFusedPlan7ModelData(fusedData);

  const resultF32 = await withGPUValidation(device, async () => {
    // Create GPU buffers
    const modelBuffer = createStorageBuffer(device, modelData);
    const seqBuffer = createStorageBuffer(device,
      Lo > 0 ? outputSeq : new Uint32Array([0])); // WebGPU requires non-zero buffer
    const resultBuffer = createEmptyBuffer(device, 4,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);

    // Load and compile shader
    const pipeline = createPipeline(device,
      fusedPlan7ShaderSource('fused-plan7-single.wgsl', S_td),
      {
        ...fusedPlan7Constants(fusedData, semiringType),
        WG_SIZE: wgSize, N_CELLS: nCells, LO: Lo,
      });

    const bindGroup = createBindGroup(device, pipeline, 0, [
      modelBuffer, seqBuffer, resultBuffer,
    ]);

    // Dispatch single workgroup
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(1);
    pass.end();
    device.queue.submit([encoder.finish()]);

    // Read back result
    const data = await readBuffer(device, resultBuffer, 4);

    // Cleanup
    modelBuffer.destroy();
    seqBuffer.destroy();
    resultBuffer.destroy();
    return data;
  });

  return resultF32[0];
}
