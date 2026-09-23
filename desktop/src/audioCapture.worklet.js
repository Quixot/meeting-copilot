class PcmCaptureProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.frameSamples = options.processorOptions.frameSamples;
    this.sourceSamplesPerTargetSample = sampleRate / options.processorOptions.targetSampleRate;
    this.inputBuffer = [];
    this.nextOutputPosition = 0;
    this.frame = new Int16Array(this.frameSamples);
    this.frameIndex = 0;
  }

  process(inputs, outputs) {
    const input = inputs[0];
    const output = outputs[0];
    if (output) {
      output.forEach((channel, index) => {
        const inputChannel = input?.[index] ?? input?.[0];
        channel.fill(0);
        if (inputChannel) channel.set(inputChannel);
      });
    }
    if (!input || input.length === 0 || input[0].length === 0) return true;

    this.appendMonoSamples(input);
    this.resampleAvailableSamples();
    return true;
  }

  appendMonoSamples(input) {
    const frameCount = input[0].length;
    for (let sampleIndex = 0; sampleIndex < frameCount; sampleIndex += 1) {
      let mixed = 0;
      for (const channel of input) mixed += channel[sampleIndex];
      this.inputBuffer.push(mixed / input.length);
    }
  }

  resampleAvailableSamples() {
    while (this.nextOutputPosition < this.inputBuffer.length) {
      const index = Math.floor(this.nextOutputPosition);
      const fraction = this.nextOutputPosition - index;
      const hasNextSample = index + 1 < this.inputBuffer.length;

      // A fractional position needs the next quantum first sample before it can interpolate.
      if (fraction > 0 && !hasNextSample) break;

      const before = this.inputBuffer[index];
      const after = hasNextSample ? this.inputBuffer[index + 1] : before;
      this.appendSample(before + (after - before) * fraction);
      this.nextOutputPosition += this.sourceSamplesPerTargetSample;
    }

    // Retain the source sample immediately before the next output position for interpolation.
    const consumedSamples = Math.min(
      Math.floor(this.nextOutputPosition),
      Math.max(0, this.inputBuffer.length - 1),
    );
    if (consumedSamples > 0) {
      this.inputBuffer = this.inputBuffer.slice(consumedSamples);
      this.nextOutputPosition -= consumedSamples;
    }
  }

  appendSample(sample) {
    const clamped = Math.max(-1, Math.min(1, sample));
    this.frame[this.frameIndex] =
      clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);
    this.frameIndex += 1;
    if (this.frameIndex === this.frameSamples) {
      const frameBuffer = this.frame.buffer;
      this.port.postMessage(frameBuffer, [frameBuffer]);
      this.frame = new Int16Array(this.frameSamples);
      this.frameIndex = 0;
    }
  }
}

registerProcessor("pcm-capture-processor", PcmCaptureProcessor);
