export type PcmAudioCaptureCallbacks = {
  onAudioFrame: (frame: ArrayBuffer) => void;
  onLevel: (level: number) => void;
  onStopped: () => void;
};

type StreamProvider = () => Promise<MediaStream>;

const targetSampleRate = 16_000;
const frameSamples = 320;

/** Reusable media-stream capture pipeline for one isolated PCM source. */
export class PcmAudioCapture {
  private readonly callbacks: PcmAudioCaptureCallbacks;
  private readonly streamProvider: StreamProvider;
  private readonly sourceLabel: string;
  private audioContext: AudioContext | undefined;
  private analyser: AnalyserNode | undefined;
  private source: MediaStreamAudioSourceNode | undefined;
  private stream: MediaStream | undefined;
  private worklet: AudioWorkletNode | undefined;
  private silentGain: GainNode | undefined;
  private samples: Uint8Array<ArrayBuffer> | undefined;
  private animationFrame: number | undefined;

  constructor(
    callbacks: PcmAudioCaptureCallbacks,
    streamProvider: StreamProvider,
    sourceLabel: string,
  ) {
    this.callbacks = callbacks;
    this.streamProvider = streamProvider;
    this.sourceLabel = sourceLabel;
  }

  async start(): Promise<void> {
    this.stop(false);
    const stream = await this.streamProvider();
    const audioTracks = stream.getAudioTracks();
    if (audioTracks.length === 0) {
      stream.getTracks().forEach((track) => track.stop());
      throw new Error(`${this.sourceLabel} did not provide an audio track.`);
    }

    const audioContext = new AudioContext();
    await audioContext.audioWorklet.addModule(new URL("./audioCapture.worklet.js", import.meta.url));
    const analyser = audioContext.createAnalyser();
    analyser.fftSize = 512;
    const source = audioContext.createMediaStreamSource(new MediaStream(audioTracks));
    const worklet = new AudioWorkletNode(audioContext, "pcm-capture-processor", {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      processorOptions: { frameSamples, targetSampleRate },
    });
    const silentGain = audioContext.createGain();
    silentGain.gain.value = 0;

    this.stream = stream;
    this.audioContext = audioContext;
    this.analyser = analyser;
    this.samples = new Uint8Array(analyser.fftSize);
    this.source = source;
    this.worklet = worklet;
    this.silentGain = silentGain;
    source.connect(analyser);
    source.connect(worklet);
    worklet.connect(silentGain);
    silentGain.connect(audioContext.destination);
    worklet.port.onmessage = (event: MessageEvent<ArrayBuffer>) => this.callbacks.onAudioFrame(event.data);
    stream.getTracks().forEach((track) => track.addEventListener("ended", this.handleTrackEnded));

    await audioContext.resume();
    this.updateLevel();
  }

  stop(notify = true): void {
    const wasCapturing = this.stream !== undefined;
    if (this.animationFrame !== undefined) {
      window.cancelAnimationFrame(this.animationFrame);
      this.animationFrame = undefined;
    }
    this.worklet?.disconnect();
    this.worklet = undefined;
    this.silentGain?.disconnect();
    this.silentGain = undefined;
    this.source?.disconnect();
    this.source = undefined;
    this.analyser = undefined;
    this.samples = undefined;
    this.stream?.getTracks().forEach((track) => track.stop());
    this.stream = undefined;
    void this.audioContext?.close();
    this.audioContext = undefined;
    this.callbacks.onLevel(0);
    if (wasCapturing && notify) this.callbacks.onStopped();
  }

  private handleTrackEnded = (): void => this.stop();

  private updateLevel = (): void => {
    if (!this.analyser || !this.samples) return;
    this.analyser.getByteTimeDomainData(this.samples);
    let sumOfSquares = 0;
    for (const sample of this.samples) {
      const normalizedSample = (sample - 128) / 128;
      sumOfSquares += normalizedSample * normalizedSample;
    }
    const rootMeanSquare = Math.sqrt(sumOfSquares / this.samples.length);
    this.callbacks.onLevel(Math.min(1, rootMeanSquare * 4));
    this.animationFrame = window.requestAnimationFrame(this.updateLevel);
  };
}
