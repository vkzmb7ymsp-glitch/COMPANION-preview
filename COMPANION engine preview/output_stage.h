#ifndef OUTPUT_STAGE_H
#define OUTPUT_STAGE_H

/*
Gain staging + soft clipper + lookahead limiter
Chain:
1. VoiceGain normalizes amplitude taking into accout the nnumber of active voices
2. SoftClipper is a tanh like shaper, adds warmth before the limiter
3. PeakLimiter is a lookahead limiter, grants ceiling of 0 dBFS

Design notes (TAPB ch.5, KVR Audio forum lookahead limiter thread):
- VoiceGain works per block, not per sample, it adds nearly zero load to audio thread
- SoftClipper uses cubic approximation tanh which is cheaper than powf/expf
- PeakLimiter: attack is instant (utilizing lookahead delay), release is exponential. Lookahead = 1.5ms at 48kHz = 72 samples
 */

#include <cmath>
#include <cstdint>
#include <algorithm>
#include <array>

static constexpr int kLimiterSampleRate = 48000;
static constexpr float kLimiterThreshold = 0.95f; // -0.45 dBFS
static constexpr int kLookaheadSamples = 72; // 1.5ms at 48kHz

/* VoiceGain
scales signal back proportionally to the number of active voices
formula: gain = 1 / sqrt(voiceCount) — constant power summing
sqrt instead of /N helps amplitude consistency across different number of voices
*/

class VoiceGain {
public:
    // called once per block before renderBlockInterleaved
    static float computeGain(int activeVoices) noexcept {
        if (activeVoices <= 0) return 1.0f;
        return 1.0f / sqrtf(static_cast<float>(activeVoices));
    }

    // apply gain to interlived stereo buffer
    static void apply(float* stereoOut, uint32_t numFrames, float gain) noexcept {
        const uint32_t samples = numFrames * 2;
        for (uint32_t i = 0; i < samples; ++i) stereoOut[i] *= gain;
    }
};

/* SoftClipper
cubic soft clip formula: f(x) = x - (x^3)/3 for |x| < 1
drive controls the charecter
*/

class SoftClipper {
public:
    float drive = 1.5f; // drive before shaper
    float outputGain = 0.7f; // amplitude compensation after shaper
    inline float processSample(float x) noexcept {
        x *= drive;
        // Cubic tanh approximation: valid for |x| <= sqrt(3)
        x = std::clamp(x, -1.7320508f, 1.7320508f); // sqrt(3)
        x = x - (x * x * x) / 3.0f;
        return x * outputGain;
    }

    void processBlock(float* stereoOut, uint32_t numFrames) noexcept {
        const uint32_t samples = numFrames * 2;
        for (uint32_t i = 0; i < samples; ++i)
            stereoOut[i] = processSample(stereoOut[i]);
    }

    // bypass: outputGain with no shaping
    void processBlockBypass(float* stereoOut, uint32_t numFrames) noexcept {
        const uint32_t samples = numFrames * 2;
        for (uint32_t i = 0; i < samples; ++i)
            stereoOut[i] *= outputGain;
    }
};

/* Peak limiter
stereo lookahead limiter
instant attack: gain is calculated for n = lookahead samples forward
release: exponentially returnes gain to 1.0.
*/

class PeakLimiter {
public:
    float threshold = kLimiterThreshold;
    float releaseTime = 0.15f;

    PeakLimiter() {
        releaseCoeff_ = expf(-1.0f / (releaseTime * kLimiterSampleRate));
        delayBuf_.fill(0.0f);
    }

    void setRelease(float seconds) noexcept {
        releaseTime  = seconds;
        releaseCoeff_ = expf(-1.0f / (seconds * kLimiterSampleRate));
    }

    void processBlock(float* stereoOut, uint32_t numFrames) noexcept {
        for (uint32_t i = 0; i < numFrames; ++i) {
            const float L = stereoOut[i * 2 + 0];
            const float R = stereoOut[i * 2 + 1];
            // delay ring buffer
            delayBuf_[writePos_ * 2 + 0] = L;
            delayBuf_[writePos_ * 2 + 1] = R;
            // input signal
            const float peak = std::max(fabsf(L), fabsf(R));
            // target gain so pick won't to exceed threshold
            const float targetGain = (peak > threshold) ? threshold / peak : 1.0f;
            // instant attack and exponential release
            if (targetGain < gainSmooth_) gainSmooth_ = targetGain;
            else gainSmooth_ = 1.0f + releaseCoeff_ * (gainSmooth_ - 1.0f);
            gainSmooth_ = std::clamp(gainSmooth_, 0.0f, 1.0f);

            // read delayed signal and apply gain
            const int readPos = (writePos_ + 1) % kLookaheadSamples;
            stereoOut[i * 2 + 0] = delayBuf_[readPos * 2 + 0] * gainSmooth_;
            stereoOut[i * 2 + 1] = delayBuf_[readPos * 2 + 1] * gainSmooth_;
            writePos_ = (writePos_ + 1) % kLookaheadSamples;
        }
    }

    float currentGain() const noexcept { return gainSmooth_; }

private:
    // ring buffer consisting of kLookaheadSamples stereo pairs
    std::array<float, kLookaheadSamples * 2> delayBuf_{};
    int writePos_ = 0;
    float gainSmooth_ = 1.0f;
    float releaseCoeff_ = 0.0f;
};

/* OutputStage
everything all together
*/

class OutputStage {
public:
    VoiceGain voiceGain;
    SoftClipper softClipper;
    PeakLimiter limiter;
    bool softClipEnabled = true;

    // call once in the beginning of audio callback and pass the number of active voices from expander.activeVoiceCount()
    void process(float* stereoOut, uint32_t numFrames, int activeVoices) noexcept {
        // normalize based on the number of voices
        const float gain = VoiceGain::computeGain(activeVoices);
        VoiceGain::apply(stereoOut, numFrames, gain);

        // optional soft clip
        if (softClipEnabled) softClipper.processBlock(stereoOut, numFrames);
        else softClipper.processBlockBypass(stereoOut, numFrames);

        // limiter
        limiter.processBlock(stereoOut, numFrames);
    }
};

#endif // OUTPUT_STAGE_H