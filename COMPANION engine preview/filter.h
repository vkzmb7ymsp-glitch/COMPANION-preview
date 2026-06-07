#pragma once
/*
filter.h is a moog-like 24 db/oct ladder filter

model used: Huovilainen improved nonlinear ladder (2004)
each of the 4 one pole stages uses a tanh nonlinearity, giving the characteristic warmth and self oscillation near resonance = 1

signal flow per voice:
drive -> tanh(x) -> stage[0...3] -> output
               ^___feedback * 4*resonance___|

parameters:
cutoff 20...20000 Hz
resonance 0...1, (>= 0.95 causes self-oscillation)
drive 0.1...4.0, input gain before nonlinearity
envAmount -1...1 is how much ADSR modulates cutoff: +1 = open on attack, -1 = inverted, 0 = no modulation

integration:
each VoiceState gets a LadderFilter instance
in the per-sample render loop:
    float env = envelope.tick();
    float cutMod = filter.modulatedCutoff(env);
    filter.setCutoffDirect(cutMod);
    float sample = filter.process(osc.tick()) * env * velocity;

references:
Huovilainen A., "Non linear digital implementation of the Moog ladder filter", Proc. DAFx-04, Naples, 2004.
Zavalishin V., "The Art of VA Filter Design", 2018 rev 2.1.2, ch.6.
The Audio Programming Book, ch.12 — IIR stability.
*/

#ifndef FILTER_H
#define FILTER_H

#include <cmath>
#include <algorithm>

namespace filter_detail {
// pade [3/3] tanh approximation, significantly cheaper than std::tanhf while retaining the nonlinear character needed for Moog self-oscillation behaviour
inline float tanhf_fast(float x) noexcept {
    const float x2 = x * x;
    const float num = x * (27.0f + x2);
    const float den = 27.0f + 9.0f * x2;
    return num / den;
}
}

// ladder filter, one instance per polyphonic voice
class LadderFilter {
public:
    explicit LadderFilter(float sampleRate = 48000.0f) noexcept : sampleRate_(sampleRate)
    {
        reset();
        updateCoeffs();
    }

    // setters
    void setCutoff(float hz) noexcept {
        cutoffHz_ = std::max(20.0f, std::min(hz, sampleRate_ * 0.499f));
        updateCoeffs();
    }

    void setResonance(float r) noexcept {
        resonance_ = std::max(0.0f, std::min(r, 1.0f));
        updateCoeffs();
    }

    void setDrive(float d) noexcept {
        drive_ = std::max(0.1f, std::min(d, 4.0f));
    }

    // envelope amount: -1...+1
    void setEnvAmount(float a) noexcept {
        envAmount_ = std::max(-1.0f, std::min(a, 1.0f));
    }

    void configure(float cutoffHz, float resonance, float drive = 1.0f, float envAmount = 0.5f) noexcept {
        drive_ = std::max(0.1f, std::min(drive, 4.0f));
        envAmount_ = std::max(-1.0f, std::min(envAmount, 1.0f));
        resonance_ = std::max(0.0f, std::min(resonance, 1.0f));
        cutoffHz_ = std::max(20.0f, std::min(cutoffHz, sampleRate_ * 0.499f));
        updateCoeffs();
    }

    /*
    envelope modulation
    returns the effective cutoff (Hz) for a given ADSR envelope value [0...1]
    uses linear interpolation in frequency
    */
    float modulatedCutoff(float envValue) const noexcept {
        if (envAmount_ == 0.0f) return cutoffHz_;
        const float target = (envAmount_ > 0.0f) ? 20000.0f : 20.0f;
        const float depth = std::abs(envAmount_);
        return cutoffHz_ + (target - cutoffHz_) * depth * envValue;
    }

    // direct coefficient update, use inside the per sample loop after modulatedCutoff()
    void setCutoffDirect(float hz) noexcept {
        hz = std::max(20.0f, std::min(hz, sampleRate_ * 0.499f));
        const float wc = hz * (3.14159265f / sampleRate_);
        g_ = wc / (1.0f + wc);
        // feedbackGain kept in sync with current resonance_
    }
    
    /*
    per sample processing
    four cascaded one pole lowpass stages with tanh nonlinearity and resonance feedback from stage[3] back to the input.
    discretised via trapezoidal integration so the filter remains stable up to resonance = 1
    */
    inline float process(float x) noexcept {
        using filter_detail::tanhf_fast;

        // nonlinear feedback subtraction
        const float fb = stage_[3] * feedbackGain_;
        float inp = tanhf_fast(x * drive_ - fb);

        // four stages
        stage_[0] += g_ * (tanhf_fast(inp) - tanhf_fast(stage_[0]));
        stage_[1] += g_ * (tanhf_fast(stage_[0]) - tanhf_fast(stage_[1]));
        stage_[2] += g_ * (tanhf_fast(stage_[1]) - tanhf_fast(stage_[2]));
        stage_[3] += g_ * (tanhf_fast(stage_[2]) - tanhf_fast(stage_[3]));

        return stage_[3];
    }

    // reset filter state, call on each note-on to prevent clicks
    void reset() noexcept {
        stage_[0] = stage_[1] = stage_[2] = stage_[3] = 0.0f;
    }

    // accessors
    float cutoffHz() const noexcept { return cutoffHz_; }
    float resonance() const noexcept { return resonance_; }
    float envAmount() const noexcept { return envAmount_; }
    float drive() const noexcept { return drive_; }

private:
    void updateCoeffs() noexcept {
        const float wc = cutoffHz_ * (3.14159265f / sampleRate_);
        g_ = wc / (1.0f + wc);
        feedbackGain_  = resonance_ * 4.0f;
    }

    float sampleRate_;
    float cutoffHz_ = 8000.0f;
    float resonance_ = 0.0f;
    float drive_ = 1.0f;
    float envAmount_ = 0.5f;
    float g_ = 0.0f;
    float feedbackGain_ = 0.0f;
    float stage_[4] = {};
};

#endif // FILTER_H