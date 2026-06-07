#ifndef VOICE_MANAGER_H
#define VOICE_MANAGER_H

/*
Architecture:
- per voice data: envelope, phase, drift, stereo pan
- polyphony engine: LRU stealing, rotation, note tracking
— virtual analog layer expands N physical oscillators into wider polyphony with per voice drift, detune, phase scatter, and stereo spread

Design of the notes (The Audio Programming Book, chapter 4,5):
- all state is sample accurate and no per block approximations in timing
- drift model is a smoothed random walk (based on Ornstein-Uhlenbeck process), simulates hardware VCO thermal noise behaviour (dependent on temperature)
- envelope is a 4 stage ADSR with exponential curves, matching the capacitor charge or discharge characteristic of analog EGs
- voice stealing scheme works as follows: steal lowest priority voice (released > oldest, held > quietest), works kinda like Oberheim or Sequential.
*/

#include "audio_engine.h"
#include "oscillator.h"
#include <cmath>
#include <cstdint>
#include <array>
#include <limits>
#include <algorithm>
#include <random>

// constants
static constexpr int   kMaxVoices = 16;
static constexpr float kSampleRate = 48000.0f;
static constexpr float kTwoPi = 2.0f * static_cast<float>(M_PI);

// drift parameters
static constexpr float kDriftReversionRate = 0.0003f;  // mean reversion speed
static constexpr float kDriftNoiseAmount   = 0.00015f; // per-sample noise inject

// ADSR envelope
enum class EnvelopeStage : uint8_t {
    Idle, Attack, Decay, Sustain, Release
};

struct ADSREnvelope {
    EnvelopeStage stage = EnvelopeStage::Idle;
    float level = 0.0f;
    float target = 0.0f;
    float coeff = 0.0f;

    // parameters
    float attackCoeff = 0.0f;
    float decayCoeff = 0.0f;
    float sustainLevel = 0.7f;
    float releaseCoeff = 0.0f;

    static float timeToCoeff(float seconds, float sampleRate) {
        const float samples = std::max(seconds * sampleRate, 1.0f);
        return expf(-1.0f / samples);
    }

    void configure(float attackSec, float decaySec, float sustain, float releaseSec, float sr = kSampleRate) noexcept {
        attackCoeff = timeToCoeff(attackSec,  sr);
        decayCoeff = timeToCoeff(decaySec,   sr);
        sustainLevel = std::clamp(sustain, 0.0f, 1.0f);
        releaseCoeff = timeToCoeff(releaseSec, sr);
    }

    void noteOn() noexcept {
        stage = EnvelopeStage::Attack;
        target = 1.0f;
        coeff = attackCoeff;
    }

    void noteOff() noexcept {
        if (stage != EnvelopeStage::Idle) {
            stage = EnvelopeStage::Release;
            target = 0.0f;
            coeff = releaseCoeff;
        }
    }

    inline bool isActive() const noexcept {
        return stage != EnvelopeStage::Idle;
    }

    inline float tick() noexcept {
        switch (stage) {
            case EnvelopeStage::Idle: return 0.0f;
            case EnvelopeStage::Attack: level = target + coeff * (level - target);
                if (level >= 0.9999f) {
                    level = 1.0f;
                    target = sustainLevel;
                    coeff = decayCoeff;
                    stage = EnvelopeStage::Decay;
                }
                break;

            case EnvelopeStage::Decay:
                level = target + coeff * (level - target);
                if (fabsf(level - sustainLevel) < 0.0001f) {
                    level = sustainLevel;
                    stage = EnvelopeStage::Sustain;
                }
                break;
            case EnvelopeStage::Sustain: level = sustainLevel;
                break;
            case EnvelopeStage::Release: level = target + coeff * (level - target);
                if (level < 0.0001f) {
                    level = 0.0f;
                    stage = EnvelopeStage::Idle;
                }
                break;
        }
        return level;
    }
};

/*
analog drift model based on Ornstein-Uhlenbeck process
it simulates vco thermal instability, pitch drifts slowly around centre producing "alive" beating between detuned voices
*/

struct AnalogDriftModel {
    float driftCents = 0.0f; // current drift in cents
    float driftTarget = 0.0f;
    float noiseLevel = 1.2f; // max cents of drift (tweak per voice)

    // one per voice, different seeds
    std::mt19937 rng;
    std::uniform_real_distribution<float> dist{-1.0f, 1.0f};

    void seed(uint32_t s) noexcept {rng.seed(s);}

    inline float tick() noexcept {
        const float noise = dist(rng) * kDriftNoiseAmount * noiseLevel;
        driftCents += noise + kDriftReversionRate * (driftTarget - driftCents);
        driftCents = std::clamp(driftCents, -noiseLevel, noiseLevel);
        return driftCents;
    }

    // cents drift to frequency multiplier
    static inline float centsToRatio(float cents) noexcept {
        return powf(2.0f, cents / 1200.0f);
    }
};

// voice state is one polyphonic voice
struct VoiceState {
    int noteNumber = -1; // midi note where -1 = free
    uint8_t channel = 0;
    uint64_t timestamp = 0; // sample accurate note-on time (for stealing)

    // oscillator
    Oscillator osc;  // polyblep oscillator
    float baseFreq = 0.0f; // hz from midi note
    float detuneCents = 0.0f; // static detune offset from expander
    float panGain[2] = {0.707f, 0.707f}; // L, R constant power pan

    // envelope
    ADSREnvelope envelope;

    // drift
    AnalogDriftModel drift;

    // velocity
    float velocity = 1.0f;

    bool isActive() const noexcept {
        return noteNumber >= 0 || envelope.isActive();
    }

    bool isFree() const noexcept {
        return noteNumber < 0 && !envelope.isActive();
    }

    void configure(ADSREnvelope cfg) noexcept {
        envelope = cfg;
    }

    void noteOn(int note, float vel, uint64_t t, float detune = 0.0f, float pan = 0.0f) noexcept {
        noteNumber = note;
        velocity = vel;
        timestamp = t;
        detuneCents = detune;
        baseFreq = 440.0f * powf(2.0f, (note - 69) / 12.0f);
        osc.sampleRate = kSampleRate;
        osc.reset(); // phase reset on new note
        // constant power pan from -1 to 1
        const float angle = (pan + 1.0f) * 0.25f * kTwoPi;
        panGain[0] = cosf(angle);
        panGain[1] = sinf(angle);
        envelope.noteOn();
    }

    void noteOff() noexcept {
        noteNumber = -1;
        envelope.noteOff();
    }

    // render one stereo sample pair into out[0] (L) and out[1] (R)
    inline void renderSample(float out[2]) noexcept {
        if (!envelope.isActive()) { out[0] = out[1] = 0.0f; return; }
        const float driftRatio = AnalogDriftModel::centsToRatio(drift.tick());
        const float detRatio = AnalogDriftModel::centsToRatio(detuneCents);
        osc.freq = baseFreq * detRatio * driftRatio; // drift + detune applied to osc
        const float envAmp = envelope.tick() * velocity;
        const float sample = osc.tick() * envAmp;   // ← PolyBLEP instead of sinf
        out[0] = sample * panGain[0];
        out[1] = sample * panGain[1];
    }
};

/*
voice allocator is a polyphonic voice pool with stealing
Stealing policy:
1. take any free (idle envelope) voice first
2. steal the oldest released voice
3. steal the oldest held voice (lowest timestamp)
*/

class VoiceAllocator {
public:
    static constexpr int kVoices = kMaxVoices;
    VoiceAllocator() {
        // different seeds for each drift model
        for (int i = 0; i < kVoices; ++i)
            pool[i].drift.seed(0xDEAD0000u + static_cast<uint32_t>(i));
    }

    // shared ADSR for all voices (call before processing)
    void setEnvelope(float attack, float decay, float sustain, float release) noexcept {
        envelopeTemplate.configure(attack, decay, sustain, release);
        for (auto& v : pool)
            v.envelope.configure(attack, decay, sustain, release);
    }

    // allocate a voice for a new note, returns pointer to the voice
    VoiceState* allocate(int note, float velocity, uint64_t timestamp, float detuneCents = 0.0f, float pan = 0.0f) noexcept {
        VoiceState* target = findFreeVoice();
        if (!target) target = stealVoice();
        if (!target) return nullptr;
        // carry envelope config from template
        target->envelope = envelopeTemplate;
        target->noteOn(note, velocity, timestamp, detuneCents, pan);
        return target;
    }

    // release all voices playing a given note+channel
    void release(int note, uint8_t channel) noexcept {
        for (auto& v : pool)
            if (v.noteNumber == note && v.channel == channel) v.noteOff();
    }

    // render all active voices into a stereo buffer (pretty much additive mix)
    void renderBlock(float* leftOut, float* rightOut, uint32_t numFrames) noexcept {
        float tmp[2];
        for (uint32_t i = 0; i < numFrames; ++i) {
            float L = 0.0f, R = 0.0f;
            for (auto& v : pool) {
                if (!v.envelope.isActive()) continue;
                v.renderSample(tmp);
                L += tmp[0];
                R += tmp[1];
            }
            leftOut[i] += L;
            rightOut[i] += R;
        }
    }

    int activeVoiceCount() const noexcept {
        int n = 0;
        for (const auto& v : pool) if (v.isActive()) ++n;
        return n;
    }
    std::array<VoiceState, kVoices> pool{};

private:
    ADSREnvelope envelopeTemplate;
    VoiceState* findFreeVoice() noexcept {
        for (auto& v : pool)
            if (v.isFree()) return &v;
        return nullptr;
    }

    VoiceState* stealVoice() noexcept {
        // priority 1
        VoiceState* best = nullptr;
        uint64_t bestTs = std::numeric_limits<uint64_t>::max();
        for (auto& v : pool) {
            if (v.noteNumber < 0 && v.envelope.isActive()) {
                if (v.timestamp < bestTs) { bestTs = v.timestamp; best = &v; }
            }
        }
        if (best) return best;
        // priority 2
        bestTs = std::numeric_limits<uint64_t>::max();
        for (auto& v : pool) {
            if (v.noteNumber >= 0 && v.timestamp < bestTs) {
                bestTs = v.timestamp; best = &v;
            }
        }
        return best;
    }
};

/*
Analog voice expander:
expands N physical analog oscillators (for now im pretty sure that final device would only fit 3 of those) into a wider polyphony pool
each extra voice is a digital clone that mimics analog VCO via:
1. static detune spread - evenly distributed across ±detuneWidth cents
2. per-voice drift model - independent Ornstein-Uhlenbeck random walks
3. stereo placement - spread across the stereo field
4. phase scatter - voices start at different phases to avoid constructive interference causing amplitude spikes (TAPB chapter 4)
when voicesPerNote == 1, the expander behaves identically to a single voice allocator voice (no expansion overhead)
*/

class AnalogVoiceExpander {
public:
    static constexpr int kPhysicalOscillators = 3;

    // voicesPerNote: total voices allocated per note (>= 1)
    // detuneWidth: total detune range in cents
    // driftAmount: per-voice drift intensity in cents
    explicit AnalogVoiceExpander(int voicesPerNote = kPhysicalOscillators, float detuneWidth = 14.0f, float driftAmount = 1.5f) noexcept :
        voicesPerNote_(std::clamp(voicesPerNote, 1, kMaxVoices)), detuneWidth_(detuneWidth), driftAmount_(driftAmount) {}

    void setEnvelope(float a, float d, float s, float r) noexcept {
        allocator_.setEnvelope(a, d, s, r);
    }

    void setVoicesPerNote(int n) noexcept {
        voicesPerNote_ = std::clamp(n, 1, kMaxVoices);
    }

    void setDetuneWidth(float cents) noexcept { detuneWidth_ = cents; }
    void setDriftAmount(float cents) noexcept { driftAmount_ = cents; }

    // set waveform for all voices in the pool
    void setWaveform(Waveform wf) noexcept {
        for (auto& v : allocator_.pool) v.osc.waveform = wf;
    }

    // set pulse width for all voices (only affects Pulse waveform)
    void setPulseWidth(float pw) noexcept {
        for (auto& v : allocator_.pool) v.osc.pulseWidth = pw;
    }

    // note on: allocate voicesPerNote voices with spread detune + pan
    void noteOn(int note, float velocity, uint64_t timestamp) noexcept {
        const int n = voicesPerNote_;
        for (int i = 0; i < n; ++i) {
            const float t = (n > 1) ? (float)i / (float)(n - 1) : 0.5f;
            const float detune = (n > 1) ? (t - 0.5f) * detuneWidth_ : 0.0f;
            const float pan = (n > 1) ? (t * 2.0f - 1.0f) : 0.0f;
            VoiceState* v = allocator_.allocate(note, velocity, timestamp, detune, pan);
            if (v) {
                v->drift.noiseLevel = driftAmount_;
                // phase scatter: offset by fraction of cycle to reduce summing peaks
                v->osc.reset((float)i / (float)n);
            }
        }
    }

    void noteOff(int note, uint8_t channel = 0) noexcept {
        allocator_.release(note, channel);
    }

    // render into interleaved stereo buffer (L, R, L, R, ...)
    void renderBlockInterleaved(float* stereoOut, uint32_t numFrames) noexcept {
        // separate L/R, render, then interleave using stack arrays
        float L[1024] = {};
        float R[1024] = {};
        const uint32_t safe = std::min(numFrames, 1024u);
        allocator_.renderBlock(L, R, safe);

        // soft clip output to prevent overload from voice stacking
        // tanh approximation: x / (1 + |x|) — cheap, differentiable
        for (uint32_t i = 0; i < safe; ++i) {
            const float ls = L[i] / (1.0f + fabsf(L[i]));
            const float rs = R[i] / (1.0f + fabsf(R[i]));
            stereoOut[i * 2 + 0] += ls;
            stereoOut[i * 2 + 1] += rs;
        }
    }

    int activeVoiceCount() const noexcept {
        return allocator_.activeVoiceCount();
    }

private:
    VoiceAllocator allocator_;
    int voicesPerNote_;
    float detuneWidth_;
    float driftAmount_;
};

#endif // VOICE_MANAGER_H