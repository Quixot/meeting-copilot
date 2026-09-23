export type SystemAudioCaptureCallbacks = {
  onLevel: (level: number) => void;
  onStopped: () => void;
};

/** Owns the browser media stream and analyser for Windows system-audio capture. */
export class SystemAudioCapture {
  private readonly callbacks: SystemAudioCaptureCallbacks;
  private audioContext: AudioContext | undefined;
  private analyser: AnalyserNode | undefined;
  private source: MediaStreamAudioSourceNode | undefined;
  private stream: MediaStream | undefined;
  private samples: Uint8Array<ArrayBuffer> | undefined;
  private animationFrame: number | undefined;

  constructor(callbacks: SystemAudioCaptureCallbacks) {
    this.callbacks = callbacks;
  }

  async start(): Promise<void> {
    this.stop(false);

    const stream = await navigator.mediaDevices.getDisplayMedia({
      audio: true,
      video: true,
    });
    const audioTracks = stream.getAudioTracks();

    if (audioTracks.length === 0) {
      stream.getTracks().forEach((track) => track.stop());
      throw new Error(
        "Windows did not provide a system-audio track. Check that system audio capture is available.",
      );
    }

    const audioContext = new AudioContext();
    const analyser = audioContext.createAnalyser();
    analyser.fftSize = 512;

    this.stream = stream;
    this.audioContext = audioContext;
    this.analyser = analyser;
    this.samples = new Uint8Array(analyser.fftSize);
    this.source = audioContext.createMediaStreamSource(new MediaStream(audioTracks));
    this.source.connect(analyser);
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

    this.source?.disconnect();
    this.source = undefined;
    this.analyser = undefined;
    this.samples = undefined;
    this.stream?.getTracks().forEach((track) => track.stop());
    this.stream = undefined;
    void this.audioContext?.close();
    this.audioContext = undefined;
    this.callbacks.onLevel(0);

    if (wasCapturing && notify) {
      this.callbacks.onStopped();
    }
  }

  private handleTrackEnded = (): void => {
    this.stop();
  };

  private updateLevel = (): void => {
    if (!this.analyser || !this.samples) {
      return;
    }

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
