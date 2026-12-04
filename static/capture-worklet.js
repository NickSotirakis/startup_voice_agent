// Mic capture in an AudioWorklet (audio thread → no glitches when the UI is busy).
// Browsers capture at 44.1/48 kHz; AssemblyAI wants 16 kHz PCM16. We downsample
// here instead of creating a 16 kHz AudioContext because Firefox refuses to
// connect a mic stream to a context with a different sample rate.
class CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    this.frame = new Int16Array(800); // 50 ms @ 16 kHz – AssemblyAI accepts 50–1000 ms chunks
    this.filled = 0;
    this.pos = 0; // fractional read position into the input stream
    this.sumSq = 0;
  }

  process(inputs) {
    const input = inputs[0] && inputs[0][0];
    if (!input) return true;
    // Box-filter decimation: average the input samples that fall into each
    // output sample (cheap anti-aliasing, good enough for speech).
    while (this.pos < input.length) {
      const start = Math.floor(this.pos);
      const end = Math.min(input.length, Math.floor(this.pos + this.ratio));
      let acc = 0;
      for (let i = start; i < end; i++) acc += input[i];
      const s = Math.max(-1, Math.min(1, acc / Math.max(1, end - start)));
      this.frame[this.filled++] = s < 0 ? s * 0x8000 : s * 0x7fff;
      this.sumSq += s * s;
      this.pos += this.ratio;
      if (this.filled === this.frame.length) {
        const rms = Math.sqrt(this.sumSq / this.frame.length);
        this.port.postMessage({ pcm: this.frame.buffer, rms }, [this.frame.buffer]);
        this.frame = new Int16Array(800);
        this.filled = 0;
        this.sumSq = 0;
      }
    }
    this.pos -= input.length;
    return true;
  }
}
registerProcessor("capture-processor", CaptureProcessor);
