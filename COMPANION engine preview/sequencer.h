#ifndef SEQUENCER_H
#define SEQUENCER_H

#include "audio_engine.h"
#include <cstdint>
#include <queue>
#include <cstddef>
#include <limits>

enum class StepDuration : uint8_t {
    Quarter = 1,
    Eighth = 2,
    Sixteenth = 4,
    ThirtySecond = 8
};

struct Step {
    bool active = false;
    uint8_t note = 60;
    float velocity = 0.8f;
    uint8_t channel = 1;
};

class Pattern {
private:
    static constexpr size_t MAX_STEPS = 128;
    Step steps[MAX_STEPS];
    std::atomic<size_t> activeStepsCount{16};
    std::atomic<StepDuration> stepDuration{StepDuration::Sixteenth};

public:
    Pattern() = default;
    void resize(size_t newLength) noexcept {
        if (newLength > 0 && newLength <= MAX_STEPS)
            activeStepsCount.store(newLength, std::memory_order_release);
    }
    size_t getLength() const noexcept { return activeStepsCount.load(std::memory_order_acquire); }
    Step& getStep(size_t index) { return steps[index % MAX_STEPS]; }
    const Step& getStep(size_t index) const { return steps[index % MAX_STEPS]; }
    void setStepDuration(StepDuration duration) noexcept { stepDuration.store(duration, std::memory_order_release); }
    StepDuration getStepDuration() const noexcept { return stepDuration.load(std::memory_order_acquire); }
    uint32_t getTicksPerStep(uint32_t currentPpqn) const noexcept {
        if (currentPpqn == 0) return 1;
        return currentPpqn / static_cast<uint32_t>(getStepDuration());
    }
};

struct ActiveVoice {
    bool isPlaying = false;
    uint8_t note = 0;
    uint8_t channel = 0;
};

struct TimedEvent {
    uint64_t samplePos;
    AudioEvent event;
    bool operator<(const TimedEvent& other) const noexcept { return samplePos > other.samplePos; }
};

class StepSequencer {
private:
    Pattern pattern;
    uint64_t lastProcessedTick = 0;
    bool firstTickPending = true;
    bool wasPlaying = false;

    static constexpr size_t MAX_ACTIVE_VOICES = 16;
    ActiveVoice activeVoices[MAX_ACTIVE_VOICES]{};
    std::priority_queue<TimedEvent> pendingEvents;
    static constexpr double NOTE_GATE_FRACTION = 0.8;

    // looks for the active voice using a pair of note and channel, -1 if not found
    int findActiveVoice(uint8_t note, uint8_t channel) const noexcept {
        for (size_t i = 0; i < MAX_ACTIVE_VOICES; ++i) {
            if (activeVoices[i].isPlaying &&
                activeVoices[i].note == note &&
                activeVoices[i].channel == channel)
                return static_cast<int>(i);
        }
        return -1;
    }

    void registerActiveNote(uint8_t note, uint8_t channel) noexcept {
        int existing = findActiveVoice(note, channel);
        if (existing >= 0) {
            return;
        }
        for (auto& voice : activeVoices) {
            if (!voice.isPlaying) {
                voice.note = note;
                voice.channel = channel;
                voice.isPlaying = true;
                return;
            }
        }
    }

    void unregisterActiveNote(uint8_t note, uint8_t channel) noexcept {
        int idx = findActiveVoice(note, channel);
        if (idx >= 0) {
            activeVoices[idx].isPlaying = false;
        }
    }

    void clearPendingEvents() noexcept {
        while (!pendingEvents.empty()) pendingEvents.pop();
    }

public:
    StepSequencer() = default;

    Pattern& getPattern() noexcept { return pattern; }
    const Pattern& getPattern() const noexcept { return pattern; }
    void clearAllActiveNotes(uint64_t currentSamplePos,
                             LockFreeSPSCQueue<AudioEvent, 1024>& outputQueue) noexcept {
        for (auto& voice : activeVoices) {
            if (voice.isPlaying) {
                AudioEvent noteOff{};
                noteOff.type = AudioEventType::NoteOff;
                noteOff.samplePosition = currentSamplePos;
                noteOff.channel = voice.channel;
                noteOff.id = voice.note;
                noteOff.value = 0.0f;
                outputQueue.enqueue(noteOff);
                voice.isPlaying = false;
            }
        }
        clearPendingEvents();
    }

    void processTimeline(MusicalClock& clock,
                         uint64_t blockStartSample,
                         uint32_t bufferSize,
                         LockFreeSPSCQueue<AudioEvent, 1024>& outputQueue) noexcept {
        const bool currentlyPlaying = clock.isPlaying.load(std::memory_order_acquire);

        if (!currentlyPlaying) {
            if (wasPlaying) {
                clearAllActiveNotes(blockStartSample, outputQueue);
                wasPlaying = false;
                firstTickPending = true;
            }
            return;
        }
        if (!wasPlaying) {
            wasPlaying = true;
        }
        const uint64_t blockEndSample = blockStartSample + bufferSize;
        while (!pendingEvents.empty() && pendingEvents.top().samplePos < blockEndSample) {
            outputQueue.enqueue(pendingEvents.top().event);
            pendingEvents.pop();
        }
        uint64_t currentTick = clock.tickCounter;
        if (currentTick == lastProcessedTick && !firstTickPending) return;
        if (!firstTickPending && currentTick < lastProcessedTick) {
            clearAllActiveNotes(blockStartSample, outputQueue);
            firstTickPending = true;
        }
        const uint32_t currentPpqn = clock.ppqn.load(std::memory_order_relaxed);
        const uint32_t ticksPerStep = pattern.getTicksPerStep(currentPpqn);
        const double samplesPerTick = clock.getSamplesPerTick();
        const size_t totalSteps = pattern.getLength();
        if (totalSteps == 0 || ticksPerStep == 0) return;
        if (firstTickPending) {
            for (uint64_t t = 0; t <= currentTick; ++t) {
                if ((t % ticksPerStep) != 0) continue;
                uint32_t stepIndex = static_cast<uint32_t>((t / ticksPerStep) % totalSteps);
                const Step& step = pattern.getStep(stepIndex);
                if (!step.active) continue;

                uint64_t tickDelta = currentTick - t;
                double samplesFromBlockEnd = static_cast<double>(tickDelta) * samplesPerTick;
                double exactOffset = static_cast<double>(bufferSize) - samplesFromBlockEnd;
                if (exactOffset < 0.0) exactOffset = 0.0;
                if (exactOffset >= static_cast<double>(bufferSize))
                    exactOffset = static_cast<double>(bufferSize - 1);
                uint64_t eventSamplePos = blockStartSample + static_cast<uint64_t>(exactOffset);

                AudioEvent noteOn{};
                noteOn.type = AudioEventType::NoteOn;
                noteOn.samplePosition = eventSamplePos;
                noteOn.channel = step.channel;
                noteOn.id = step.note;
                noteOn.value = step.velocity;
                if (outputQueue.enqueue(noteOn)) {
                    registerActiveNote(step.note, step.channel);
                }

                uint32_t noteLengthSamples = static_cast<uint32_t>(
                    static_cast<double>(ticksPerStep) * NOTE_GATE_FRACTION * samplesPerTick);
                uint64_t noteOffPos = eventSamplePos + noteLengthSamples;
                AudioEvent noteOff = noteOn;
                noteOff.type = AudioEventType::NoteOff;
                noteOff.samplePosition = noteOffPos;
                noteOff.value = 0.0f;
                if (noteOffPos < blockEndSample) {
                    outputQueue.enqueue(noteOff);
                    unregisterActiveNote(step.note, step.channel);
                } else {
                    pendingEvents.push({noteOffPos, noteOff});
                }
            }
            lastProcessedTick = currentTick;
            firstTickPending = false;
            return;
        }
        for (uint64_t t = lastProcessedTick + 1; t <= currentTick; ++t) {
            if ((t % ticksPerStep) != 0) continue;
            uint32_t stepIndex = static_cast<uint32_t>((t / ticksPerStep) % totalSteps);
            const Step& step = pattern.getStep(stepIndex);
            if (!step.active) continue;

            uint64_t tickDelta = currentTick - t;
            double samplesFromBlockEnd = static_cast<double>(tickDelta) * samplesPerTick;
            double exactOffset = static_cast<double>(bufferSize) - samplesFromBlockEnd;
            if (exactOffset < 0.0) exactOffset = 0.0;
            if (exactOffset >= static_cast<double>(bufferSize))
                exactOffset = static_cast<double>(bufferSize - 1);
            uint64_t eventSamplePos = blockStartSample + static_cast<uint64_t>(exactOffset);

            AudioEvent noteOn{};
            noteOn.type = AudioEventType::NoteOn;
            noteOn.samplePosition = eventSamplePos;
            noteOn.channel = step.channel;
            noteOn.id = step.note;
            noteOn.value = step.velocity;
            if (outputQueue.enqueue(noteOn)) {
                registerActiveNote(step.note, step.channel);
            }

            uint32_t noteLengthSamples = static_cast<uint32_t>(
                static_cast<double>(ticksPerStep) * NOTE_GATE_FRACTION * samplesPerTick);
            uint64_t noteOffPos = eventSamplePos + noteLengthSamples;
            AudioEvent noteOff = noteOn;
            noteOff.type = AudioEventType::NoteOff;
            noteOff.samplePosition = noteOffPos;
            noteOff.value = 0.0f;

            if (noteOffPos < blockEndSample) {
                outputQueue.enqueue(noteOff);
                unregisterActiveNote(step.note, step.channel);
            } else {
                pendingEvents.push({noteOffPos, noteOff});
            }
        }
        lastProcessedTick = currentTick;
    }
};

#endif // SEQUENCER_H