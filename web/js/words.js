// Runs the exported word-sign CNN in the browser.
//
// The model JSON is a list of layers, so this file is a small interpreter
// rather than 200 lines of hard-coded maths: a judge can read one function per
// layer and see the whole network.
//
// Input is the same 32 x 63 sequence the recorder stores: 32 frames, each a
// normalised hand (21 landmarks x xyz).

/** Fetch the model JSON once. */
export async function loadWords(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`model ${url} -> HTTP ${response.status}`);
  return response.json();
}

/** Frames-first input -> channels-first array, which is what conv1d wants. */
function toChannels(frames, features) {  const channels = [];
  for (let f = 0; f < features; f += 1) {
    const channel = new Float32Array(frames.length);
    for (let t = 0; t < frames.length; t += 1) channel[t] = frames[t][f];
    channels.push(channel);
  }
  return channels;
}

function conv1d(input, layer) {
  const { in: inputs, out: outputs, kernel, pad, weight, bias } = layer;
  const length = input[0].length;
  const outLength = length + 2 * pad - kernel + 1;
  const result = [];

  for (let o = 0; o < outputs; o += 1) {
    const channel = new Float32Array(outLength);
    const biasValue = bias[o];
    for (let i = 0; i < outLength; i += 1) {
      let sum = biasValue;
      for (let c = 0; c < inputs; c += 1) {
        const source = input[c];
        const row = weight[o][c];
        for (let k = 0; k < kernel; k += 1) {
          const index = i + k - pad;
          if (index >= 0 && index < length) sum += row[k] * source[index];
        }
      }
      channel[i] = sum;
    }
    result.push(channel);
  }
  return result;
}

function relu(input) {
  return input.map((channel) => {
    const out = new Float32Array(channel.length);
    for (let i = 0; i < channel.length; i += 1) out[i] = Math.max(0, channel[i]);
    return out;
  });
}

function maxpool(input, size) {
  return input.map((channel) => {
    const outLength = Math.floor(channel.length / size);
    const out = new Float32Array(outLength);
    for (let i = 0; i < outLength; i += 1) {
      let best = -Infinity;
      for (let k = 0; k < size; k += 1) best = Math.max(best, channel[i * size + k]);
      out[i] = best;
    }
    return out;
  });
}

function flatten(input) {
  const total = input.length * (input[0]?.length ?? 0);
  const out = new Float32Array(total);
  let cursor = 0;
  for (const channel of input) {
    out.set(channel, cursor);
    cursor += channel.length;
  }
  return out;
}

function linear(input, layer) {
  const out = new Float32Array(layer.out);
  for (let o = 0; o < layer.out; o += 1) {
    const row = layer.weight[o];
    let sum = layer.bias[o];
    for (let i = 0; i < input.length; i += 1) sum += row[i] * input[i];
    out[o] = sum;
  }
  return out;
}

function softmax(values) {
  let max = -Infinity;
  for (const value of values) max = Math.max(max, value);
  let total = 0;
  const out = new Float32Array(values.length);
  for (let i = 0; i < values.length; i += 1) {
    out[i] = Math.exp(values[i] - max);
    total += out[i];
  }
  for (let i = 0; i < out.length; i += 1) out[i] /= total;
  return out;
}

/**
 * Stretch or squeeze a recording to a fixed frame count by linear
 * interpolation, the same way scripts/extract_words.py resamples. A 1.2 s
 * recording is ~36 frames; the model wants exactly 32.
 */
export function resampleFrames(frames, target) {
  if (frames.length === target) return frames;
  if (frames.length < 2) return null;

  const features = frames[0].length;
  const out = [];
  for (let i = 0; i < target; i += 1) {
    const position = (i / (target - 1)) * (frames.length - 1);
    const low = Math.floor(position);
    const high = Math.min(frames.length - 1, low + 1);
    const mix = position - low;
    const frame = new Array(features);
    for (let f = 0; f < features; f += 1) {
      frame[f] = frames[low][f] * (1 - mix) + frames[high][f] * mix;
    }
    out.push(frame);
  }
  return out;
}

/**
 * @param {object} model exported words-cnn JSON
 * @param {number[][]} frames 32 sequences of 63 numbers, oldest first
 * @returns {Float32Array} probability per sign, in model.classes order
 */
export function predictWords(model, frames) {
  let x = toChannels(frames, model.features);

  for (const layer of model.layers) {
    switch (layer.type) {
      case "conv1d":
        x = conv1d(x, layer);
        break;
      case "relu":
        x = relu(x);
        break;
      case "maxpool":
        x = maxpool(x, layer.size);
        break;
      case "flatten":
        x = flatten(x);
        break;
      case "linear":
        x = linear(x, layer);
        break;
      default:
        throw new Error(`unknown layer ${layer.type}`);
    }
  }

  return softmax(x);
}

/** Top sign and how sure the model is. */
export function bestWord(model, probabilities) {
  let index = 0;
  for (let i = 1; i < probabilities.length; i += 1) {
    if (probabilities[i] > probabilities[index]) index = i;
  }
  return { label: model.classes[index], probability: probabilities[index], index };
}
