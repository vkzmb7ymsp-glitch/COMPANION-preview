#ifndef AUDIO_ENGINE_H
#define AUDIO_ENGINE_H

#include <stdint.h>
#include <atomic>
#include <iostream>

enum class AudioEventType : uint8_t {
    NoteOn,
    NoteOff,
    PitchBend,
    PolyAftertouch,
    TimbreCC74,
    ParameterChange
};

struct AudioEvent {
    AudioEventType type;
    uint64_t samplePosition;
    uint8_t channel; // 0-15 for MPE
    uint32_t id; // note or parameter
    float value; // normalized
};

template <typename T, size_t Capacity>
class LockFreeSPSCQueue {
private:
    T buffer[Capacity];
    alignas(64) std::atomic<size_t> head{0};
    alignas(64) std::atomic<size_t> tail{0};
    std::atomic<uint64_t> dropCounter{0}; // lost realtime events

public:
    LockFreeSPSCQueue() = default;
    LockFreeSPSCQueue(const LockFreeSPSCQueue&) = delete;
    LockFreeSPSCQueue& operator=(const LockFreeSPSCQueue&) = delete;

    bool enqueue(const T& item) {
        size_t currentTail = tail.load(std::memory_order_relaxed);
        size_t currentHead = head.load(std::memory_order_acquire);
        size_t nextTail = (currentTail + 1) % Capacity;
        
        if (nextTail == currentHead) {
            dropCounter.fetch_add(1, std::memory_order_relaxed); // log dropped events
            return false;
        }
        buffer[currentTail] = item;
        tail.store(nextTail, std::memory_order_release);
        return true;
    }

    bool dequeue(T& item) {
        size_t currentHead = head.load(std::memory_order_relaxed);
        size_t currentTail = tail.load(std::memory_order_acquire);
        
        if (currentHead == currentTail) {
            return false;
        }
        item = buffer[currentHead];
        size_t nextHead = (currentHead + 1) % Capacity;
        head.store(nextHead, std::memory_order_release);
        return true;
    }

    uint64_t getDroppedEventsCount() const {
        return dropCounter.load(std::memory_order_relaxed);
    }
};

struct AudioClock {
    std::atomic<uint64_t> samplePosition {0}; 
    double sampleRate = 48000.0;

    void advance(uint32_t frames) {
        samplePosition.fetch_add(frames, std::memory_order_relaxed); 
    }

    void setSampleRate(double newSampleRate) {
        sampleRate = newSampleRate;
    }

    uint64_t getSamples() const {
        return samplePosition.load(std::memory_order_relaxed);
    }
};

struct MusicalClock {
    AudioClock& aClock;
    
    std::atomic<uint32_t> bpmFixed{120000};
    std::atomic<uint32_t> ppqn{96}; 

    // cache variables
    double cachedSamplesPerTick = 0.0;
    double cachedSampleRate = 0.0;
    uint32_t cachedBpmFixed = 0;
    uint32_t cachedPpqn = 0;

    uint64_t lastSamplePos = 0;
    double accumulatedSamples = 0.0;
    uint64_t tickCounter = 0;
    std::atomic<bool> isPlaying{false};
    MusicalClock(AudioClock& clock, double initialBpm, uint32_t initialPpqn) : aClock(clock) {
        bpmFixed.store(static_cast<uint32_t>(initialBpm * 1000.0), std::memory_order_relaxed);
        ppqn.store(initialPpqn, std::memory_order_relaxed);
        recalculateTiming();
    }

    void start() {
        if (!isPlaying.load(std::memory_order_relaxed)) {
            lastSamplePos = aClock.getSamples();
            accumulatedSamples = 0.0;
            tickCounter = 0;
            isPlaying.store(true, std::memory_order_release);
        }
    }
 
    void stop() {
        isPlaying.store(false, std::memory_order_release);
    }
    uint32_t update(uint32_t bufferSize) {
        if (!isPlaying.load(std::memory_order_acquire)) return 0;

        uint64_t current = aClock.getSamples();
        uint64_t delta = (current >= lastSamplePos) ? (current - lastSamplePos) : bufferSize;
        if (delta > bufferSize * 2) delta = bufferSize;
        uint32_t currentBpm = bpmFixed.load(std::memory_order_relaxed);
        uint32_t currentPpqn = ppqn.load(std::memory_order_relaxed);
        if (currentBpm != cachedBpmFixed || currentPpqn != cachedPpqn || aClock.sampleRate != cachedSampleRate) {
            recalculateTiming();
        }
        accumulatedSamples += static_cast<double>(delta);
        lastSamplePos = current;
        uint32_t ticksHappened = 0;
        while (accumulatedSamples >= cachedSamplesPerTick) {
            accumulatedSamples -= cachedSamplesPerTick;
            ++tickCounter;
            ++ticksHappened;
        }
        return ticksHappened;
    }

    void recalculateTiming() {
        cachedBpmFixed = bpmFixed.load(std::memory_order_relaxed);
        cachedPpqn = ppqn.load(std::memory_order_relaxed);
        cachedSampleRate = aClock.sampleRate;
        double bpmDouble = static_cast<double>(cachedBpmFixed) / 1000.0;
        double secondsPerBeat = 60.0 / bpmDouble;
        double samplesPerBeat = secondsPerBeat * cachedSampleRate;
        cachedSamplesPerTick = samplesPerBeat / static_cast<double>(cachedPpqn);
    }

    void setBpm(double newBpm) {
        bpmFixed.store(static_cast<uint32_t>(newBpm * 1000.0), std::memory_order_relaxed);
    }

    double getSamplesPerTick() const {
        return cachedSamplesPerTick;
    }
};

#endif // AUDIO_ENGINE_H