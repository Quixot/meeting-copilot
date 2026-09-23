import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import vm from "node:vm";

const workletSource = readFileSync(new URL("../src/audioCapture.worklet.js", import.meta.url), "utf8");

function createProcessor(sourceSampleRate, frameSamples = 1) {
  const frames = [];
  let Processor;
  class FakeAudioWorkletProcessor {
    constructor() {
      this.port = {
        postMessage(buffer) {
          frames.push(Int16Array.from(new Int16Array(buffer)));
        },
      };
    }
  }
  vm.runInNewContext(workletSource, {
    AudioWorkletProcessor: FakeAudioWorkletProcessor,
    Int16Array,
    Math,
    registerProcessor: (_name, processor) => {
      Processor = processor;
    },
    sampleRate: sourceSampleRate,
  });
  return {
    frames,
    processor: new Processor({ processorOptions: { frameSamples, targetSampleRate: 16_000 } }),
  };
}

function toPcm(sample) {
  const clamped = Math.max(-1, Math.min(1, sample));
  return clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);
}

function verifyRate(sourceSampleRate) {
  const seconds = 3;
  const source = Float32Array.from(
    { length: sourceSampleRate * seconds },
    (_unused, index) => -0.8 + (1.6 * index) / (sourceSampleRate * seconds - 1),
  );
  const { frames, processor } = createProcessor(sourceSampleRate);
  for (let offset = 0; offset < source.length; offset += 128) {
    const block = source.slice(offset, offset + 128);
    processor.process([[block]], [[new Float32Array(block.length)]]);
  }

  const actual = frames.flatMap((frame) => [...frame]);
  const ratio = sourceSampleRate / 16_000;
  let expectedCount = 0;
  for (let position = 0; position < source.length; position += ratio) {
    const index = Math.floor(position);
    const fraction = position - index;
    if (fraction > 0 && index + 1 >= source.length) break;
    const before = source[index];
    const after = index + 1 < source.length ? source[index + 1] : before;
    const expected = toPcm(before + (after - before) * fraction);
    assert.ok(Math.abs(actual[expectedCount] - expected) <= 1, `discontinuity at output ${expectedCount}`);
    expectedCount += 1;
  }
  assert.equal(actual.length, expectedCount, `sample-count drift at ${sourceSampleRate} Hz`);

  const framed = createProcessor(sourceSampleRate, 320);
  for (let offset = 0; offset < source.length; offset += 128) {
    const block = source.slice(offset, offset + 128);
    framed.processor.process([[block]], [[new Float32Array(block.length)]]);
  }
  assert.equal(framed.frames.length, Math.floor(expectedCount / 320));
  assert.ok(framed.frames.every((frame) => frame.length === 320));
}

function verifyMonoMixing() {
  const { frames, processor } = createProcessor(48_000);
  const left = new Float32Array(128).fill(0.25);
  const right = new Float32Array(128).fill(0.75);
  processor.process([[left, right]], [[new Float32Array(128), new Float32Array(128)]]);
  assert.equal(frames[0][0], toPcm(0.5));
}

verifyRate(48_000);
verifyRate(44_100);
verifyMonoMixing();
console.log("Resampler verified: 48000 Hz and 44100 Hz are continuous and drift-free.");
