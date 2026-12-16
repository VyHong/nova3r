"use strict";

function decodeBase64(payload) {
  if (Uint8Array.fromBase64) return Uint8Array.fromBase64(payload);
  const text = atob(payload);
  const bytes = new Uint8Array(text.length);
  for (let i = 0; i < bytes.length; i++) bytes[i] = text.charCodeAt(i);
  return bytes;
}

function meshBounds(positions) {
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  const vertical = new Uint32Array(256);
  for (let i = 0; i < positions.length; i += 3) {
    for (let axis = 0; axis < 3; axis++) {
      const value = positions[i + axis];
      min[axis] = Math.min(min[axis], value);
      max[axis] = Math.max(max[axis], value);
    }
    vertical[(positions[i + 1] + 32768) >> 8]++;
  }
  const rank = positions.length / 3 * 0.72;
  let accumulated = 0;
  let bin = 0;
  while (bin < vertical.length - 1 && (accumulated += vertical[bin]) < rank) bin++;
  const ceilingBand = Math.min(bin * 256 - 32768, max[1] - 0.33 * (max[1] - min[1]));
  // Match the position attribute's signed normalization and shader scale.
  const toScene = value => Math.max(-32767, value) / 65534;
  return { min: min.map(toScene), max: max.map(toScene), ceiling: toScene(ceilingBand) };
}

self.onmessage = async ({data: payload}) => {
  try {
    if (typeof DecompressionStream === "undefined") {
      throw new Error("Open this file in a current browser with gzip support.");
    }
    const bytes = decodeBase64(payload);
    const trailer = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const total = trailer.getUint32(bytes.length - 4, true);
    let decoded = 0;
    let reported = 0;
    self.postMessage({ progress: 0.15 });
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"))
      .pipeThrough(new TransformStream({
        transform(chunk, controller) {
          decoded += chunk.byteLength;
          if (total > 0 && (decoded - reported >= total / 12 || decoded === total)) {
            self.postMessage({ progress: 0.15 + 0.7 * Math.min(1, decoded / total) });
            reported = decoded;
          }
          controller.enqueue(chunk);
        },
      }));
    const data = await new Response(stream).arrayBuffer();
    const header = new DataView(data);
    const vertices = header.getUint32(0, true);
    const count = header.getUint32(4, true);
    const positions = new Int16Array(data, 8, vertices * 3);
    const colors = new Uint8Array(data, 8 + vertices * 6, vertices * 3);
    const offset = 8 + vertices * 9;
    const indices = new Uint32Array(count);
    let previous = 0;
    for (let i = 0; i < count; i++) {
      previous += header.getInt32(offset + i * 4, true);
      indices[i] = previous;
    }
    self.postMessage({ positions, colors, indices, bounds: meshBounds(positions) }, [data, indices.buffer]);
  } catch (error) {
    self.postMessage({ error: error.message || "Could not decode the mesh." });
  }
};
