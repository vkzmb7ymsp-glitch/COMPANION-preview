/* main.cpp — Synth engine (+ keyboard player)

Modules: audio_engine.h  oscillator.h  voice_manager.h sequencer.h  output_stage.h  filter.h

Build:
g++ -std=c++17 -O2 -pthread -I. \
    -I$(brew --prefix portaudio)/include \
    -L$(brew --prefix portaudio)/lib \
    -lportaudio main.cpp -o engine
*/

#include "audio_engine.h"
#include "oscillator.h"
#include "voice_manager.h"
#include "output_stage.h"
#include "filter.h"

#include <portaudio.h>

#include <atomic>
#include <array>
#include <thread>
#include <chrono>
#include <cstring>
#include <cstdio>
#include <cmath>
#include <map>
#include <string>
#include <csignal>
#include <unistd.h>
#include <termios.h>

// constants
static constexpr int kBufferFrames = 256;
static constexpr float kVelocity = 0.8f;
static constexpr int kNoteOffMs = 65; // noteoff fires after kNoteOffMs milliseconds (pretty much kostil', but I guess I can't do it better for terminal)
static constexpr int kPollUs = 4000; // kbd thread poll interval

// shared parameters
struct SharedParams {
    // osc
    std::atomic<int> waveform{0};
    // adsr
    std::atomic<float> attack{0.005f};
    std::atomic<float> decay{0.10f};
    std::atomic<float> sustain{0.70f};
    std::atomic<float> release{0.20f};
    // voices and detune
    std::atomic<int> voices{3};
    std::atomic<float> detune{14.0f};
    std::atomic<float> drift{1.5f};
    // filter
    std::atomic<float> filterCutoff{8000.0f};
    std::atomic<float> filterRes{0.0f};
    std::atomic<float> filterEnvAmt{0.5f};
    // dirty flags
    std::atomic<bool> envDirty{true};
    std::atomic<bool> voiceDirty{true};
    std::atomic<bool> waveformDirty{true};
    std::atomic<bool> filterDirty{true};
};

/*
stereo filter pair
two instances (L + R) of LadderFilter applied to the mixed stereo output
architecturaly similar Juno: single filter on the mix rather than per voice filter
*/
static LadderFilter gFilterL;
static LadderFilter gFilterR;


// audio engine global variables
static AudioClock gAudioClock;
static MusicalClock gMusicalClock{gAudioClock, 120.0, 96};
static LockFreeSPSCQueue<AudioEvent, 1024> gEventQueue;
static AnalogVoiceExpander gExpander{3, 14.0f, 1.5f};
static OutputStage gOutput;
static SharedParams gParams;
static std::atomic<float>  gVuL{0.f}, gVuR{0.f};

/*
runs the stereo ladder filter on a mixed interleaved buffer
called inside paCallback after renderBlockInterleaved()
env value passed in is the average of all active voice envelopes, it gives a per-block envelope follower for the filter modulation
*/
static void applyLadderFilter(float* stereoOut, uint32_t numFrames) {
    const float filterEnvAmt = gParams.filterEnvAmt.load(std::memory_order_relaxed);
    // Simple envelope follower
    float envVal = 0.0f;
    for (uint32_t i = 0; i < numFrames; ++i) {
        float pk = std::max(std::abs(stereoOut[i*2+0]), std::abs(stereoOut[i*2+1]));
        envVal = std::max(envVal, pk);
    }
    envVal = std::min(envVal, 1.0f);

    gFilterL.setEnvAmount(filterEnvAmt);
    gFilterR.setEnvAmount(filterEnvAmt);
    const float cutL = gFilterL.modulatedCutoff(envVal);
    const float cutR = gFilterR.modulatedCutoff(envVal);
    gFilterL.setCutoffDirect(cutL);
    gFilterR.setCutoffDirect(cutR);
    for (uint32_t i = 0; i < numFrames; ++i) {
        stereoOut[i*2+0] = gFilterL.process(stereoOut[i*2+0]);
        stereoOut[i*2+1] = gFilterR.process(stereoOut[i*2+1]);
    }
}

// port audio callback
static int paCallback(const void*, void* out, unsigned long frames, const PaStreamCallbackTimeInfo*, PaStreamCallbackFlags, void*)
{
    float* stereo = static_cast<float*>(out);
    // apply dirty parameters
    if (gParams.envDirty.exchange(false, std::memory_order_acq_rel))
        gExpander.setEnvelope(
            gParams.attack.load(std::memory_order_relaxed),
            gParams.decay.load(std::memory_order_relaxed),
            gParams.sustain.load(std::memory_order_relaxed),
            gParams.release.load(std::memory_order_relaxed));

    if (gParams.waveformDirty.exchange(false, std::memory_order_acq_rel))
        gExpander.setWaveform(static_cast<Waveform>(
            gParams.waveform.load(std::memory_order_relaxed)));

    if (gParams.voiceDirty.exchange(false, std::memory_order_acq_rel)) {
        gExpander.setVoicesPerNote(gParams.voices.load(std::memory_order_relaxed));
        gExpander.setDetuneWidth(gParams.detune.load(std::memory_order_relaxed));
        gExpander.setDriftAmount(gParams.drift .load(std::memory_order_relaxed));
    }

    if (gParams.filterDirty.exchange(false, std::memory_order_acq_rel)) {
        const float fc  = gParams.filterCutoff.load(std::memory_order_relaxed);
        const float res = gParams.filterRes.load(std::memory_order_relaxed);
        gFilterL.setCutoff(fc); gFilterL.setResonance(res);
        gFilterR.setCutoff(fc); gFilterR.setResonance(res);
    }

    // drain note event queue
    uint64_t blockStart = gAudioClock.getSamples();
    AudioEvent ev;
    while (gEventQueue.dequeue(ev)) {
        if (ev.type == AudioEventType::NoteOn) {
            gExpander.noteOn(ev.id, ev.value, blockStart);
        }
        else if (ev.type == AudioEventType::NoteOff) {
            gExpander.noteOff(ev.id);
        }
    }

    // render oscillators + envelopes
    gExpander.renderBlockInterleaved(stereo, static_cast<uint32_t>(frames));

    // apply stereo ladder filter to the mix
    applyLadderFilter(stereo, static_cast<uint32_t>(frames));

    // output stage
    gOutput.process(stereo, static_cast<uint32_t>(frames), gExpander.activeVoiceCount());

    gAudioClock.advance(static_cast<uint32_t>(frames));

    // vu peak hold
    float pkL = 0.f, pkR = 0.f;
    for (uint32_t i = 0; i < frames; ++i) {
        pkL = std::max(pkL, std::abs(stereo[i*2+0]));
        pkR = std::max(pkR, std::abs(stereo[i*2+1]));
    }
    gVuL.store(std::max(pkL, gVuL.load(std::memory_order_relaxed) * 0.92f), std::memory_order_relaxed);
    gVuR.store(std::max(pkR, gVuR.load(std::memory_order_relaxed) * 0.92f), std::memory_order_relaxed);
    return paContinue;
}


// termios
static struct termios gOldTermios;
static void enableRawMode() {
    tcgetattr(STDIN_FILENO, &gOldTermios);
    struct termios raw = gOldTermios;
    raw.c_lflag &= static_cast<tcflag_t>(~(ICANON | ECHO));
    raw.c_cc[VMIN] = 0;
    raw.c_cc[VTIME] = 0;
    tcsetattr(STDIN_FILENO, TCSANOW, &raw);
}
static void disableRawMode() {
    tcsetattr(STDIN_FILENO, TCSANOW, &gOldTermios);
}

// note mapping (flstudio-like layout)
static const std::map<char, int> kKeyToSemitone = {
    {'q', 0},  {'w', 2},  {'e', 4},  {'r', 5},
    {'t', 7},  {'y', 9},  {'u', 11},
    {'i', 12}, {'o', 14}, {'p', 16}, {'[', 17},
    {']', 19}, {'\\', 21},
    {'2', 1},  {'3', 3},
    {'5', 6},  {'6', 8},  {'7', 10},
    {'9', 13}, {'0', 15},
    {'=', 18},
};
static int gBaseOct = 0;

static inline int semitoneToMidi(int semi) {
    return std::max(0, std::min(127, 48 + gBaseOct * 12 + semi));
}


// waveforms
static const char* kWaveNames[] = {"Saw","Square","Triangle","Sine","Noise"};
static constexpr int kWaveCount = 5;

// ui mode
enum class Mode { Play, Wave, Adsr, Voices, Filter };
static std::atomic<Mode> gMode{Mode::Play};
static int gAdsrSel = 0;

static const char* modeName(Mode m) {
    switch(m) {
        case Mode::Play: return "PLAY";
        case Mode::Wave: return "WAVE";
        case Mode::Adsr: return "ADSR";
        case Mode::Voices: return "VOICES";
        case Mode::Filter: return "FILTER";
    }
    return "?";
}


// display
static void clearLine() { std::printf("\r\033[2K"); }

static void printStatus() {
    clearLine();
    Mode m = gMode.load(std::memory_order_relaxed);
    int wf = gParams.waveform.load(std::memory_order_relaxed);
    float a = gParams.attack.load(std::memory_order_relaxed);
    float d = gParams.decay.load(std::memory_order_relaxed);
    float s = gParams.sustain.load(std::memory_order_relaxed);
    float r = gParams.release.load(std::memory_order_relaxed);
    int v = gParams.voices.load(std::memory_order_relaxed);
    float dt = gParams.detune.load(std::memory_order_relaxed);
    float fc = gParams.filterCutoff.load(std::memory_order_relaxed);
    float res = gParams.filterRes.load(std::memory_order_relaxed);
    float ea = gParams.filterEnvAmt.load(std::memory_order_relaxed);

    auto fmtMs = [](float sec) -> std::string {
        if (sec < 1.f) return std::to_string(static_cast<int>(sec*1000.f))+"ms";
        char buf[16]; std::snprintf(buf,sizeof(buf),"%.2fs",sec); return buf;
    };
    auto fmtHz = [](float hz) -> std::string {
        if (hz >= 1000.f) {
            char buf[16]; std::snprintf(buf,sizeof(buf),"%.1fk",hz/1000.f); return buf;
        }
        return std::to_string(static_cast<int>(hz))+"Hz";
    };

    std::printf("[%s] Oct:%+d  ", modeName(m), gBaseOct);

    // waveform
    if (m == Mode::Wave) std::printf("WAVE:\033[7m%s\033[0m  ", kWaveNames[wf]);
    else std::printf("Wave:%s  ", kWaveNames[wf]);

    // adsr
    const char* aNames[] = {"A","D","S","R"};
    std::string aVals[] = {fmtMs(a), fmtMs(d),
        std::to_string(static_cast<int>(s*100))+"%", fmtMs(r)};
    for (int i = 0; i < 4; ++i) {
        if (m == Mode::Adsr && i == gAdsrSel)
            std::printf("\033[7m%s:%s\033[0m ", aNames[i], aVals[i].c_str());
        else
            std::printf("%s:%s ", aNames[i], aVals[i].c_str());
    }

    // voices
    if (m == Mode::Voices)
        std::printf(" \033[7mV:%d Det:%.0fc\033[0m  ", v, dt);
    else
        std::printf(" V:%d Det:%.0fc  ", v, dt);

    // filter
    if (m == Mode::Filter)
        std::printf("\033[7mFlt:%s Res:%.2f Env:%+.1f\033[0m  ", fmtHz(fc).c_str(), res, ea);
    else
        std::printf("Flt:%s Res:%.2f  ", fmtHz(fc).c_str(), res);

    // vu
    float vuL = gVuL.load(std::memory_order_relaxed);
    float vuR = gVuR.load(std::memory_order_relaxed);
    int bL = static_cast<int>(vuL * 8);
    int bR = static_cast<int>(vuR * 8);
    std::printf("L:");
    for (int i = 0; i < 8; ++i) std::printf(i < bL ? "\xe2\x96\x88" : "\xe2\x96\x91");
    std::printf(" R:");
    for (int i = 0; i < 8; ++i) std::printf(i < bR ? "\xe2\x96\x88" : "\xe2\x96\x91");

    std::fflush(stdout);
}

static void printHelp() {
    std::printf("\n\033[1mHybrid Synth — Keyboard Player\033[0m\n");
    std::printf("--------------------------------------------------\n");
    std::printf("  Notes (FL Studio layout):\n");
    std::printf("    Q W E R T Y U I O P [ ] \\\n");
    std::printf("    C4 D4 E4 F4 G4 A4 B4 C5 D5 E5 F5 G5 A5\n");
    std::printf("    Black keys: 2 3  5 6 7  9 0  =\n\n");
    std::printf("  M       — cycle mode: PLAY->WAVE->ADSR->VOICES->FILTER\n");
    std::printf("  PLAY    Z/X = oct -/+   Backspace = panic (all notes off)\n");
    std::printf("  WAVE    Z/C = prev/next waveform\n");
    std::printf("  ADSR    Z/C = select param   S/X = value +/-\n");
    std::printf("  VOICES  Z/C = voices -/+     S/X = detune -/+\n");
    std::printf("  FILTER  Z/C = cutoff -/+     S/X = resonance -/+\n");
    std::printf("          A/D = env amount -/+\n");
    std::printf("  Esc     — quit\n");
    std::printf("--------------------------------------------------\n\n");
}

// panic button
static void panicAllNotes(std::map<char, std::chrono::steady_clock::time_point>& active)
{
    for (auto& [ch, _] : active) {
        auto it = kKeyToSemitone.find(ch);
        if (it == kKeyToSemitone.end()) continue;
        int midi = semitoneToMidi(it->second);
        AudioEvent ev;
        ev.type = AudioEventType::NoteOff;
        ev.samplePosition = gAudioClock.getSamples();
        ev.id = static_cast<uint32_t>(midi);
        ev.value = 0.f;
        gEventQueue.enqueue(ev);
    }
    active.clear();
}


// parameter adjustment
static void adjustWave(int dir) {
    int w = (gParams.waveform.load(std::memory_order_relaxed) + dir + kWaveCount) % kWaveCount;
    gParams.waveform.store(w, std::memory_order_relaxed);
    gParams.waveformDirty.store(true, std::memory_order_release);
}

static void adjustAdsr(int idx, int dir) {
    auto loadF = [&]() {
        switch(idx) {
            case 0: return gParams.attack.load(std::memory_order_relaxed);
            case 1: return gParams.decay.load(std::memory_order_relaxed);
            case 2: return gParams.sustain.load(std::memory_order_relaxed);
            case 3: return gParams.release.load(std::memory_order_relaxed);
        }
        return 0.f;
    };
    auto storeF = [&](float v) {
        switch(idx) {
            case 0: gParams.attack.store(v, std::memory_order_relaxed); break;
            case 1: gParams.decay.store(v, std::memory_order_relaxed); break;
            case 2: gParams.sustain.store(v, std::memory_order_relaxed); break;
            case 3: gParams.release.store(v, std::memory_order_relaxed); break;
        }
    };
    float v = loadF();
    if (idx == 2) {
        v = std::max(0.f, std::min(1.f, v + dir * 0.05f));
    } else {
        float factor = (dir > 0) ? 1.2599f : (1.f / 1.2599f);
        v = std::max(0.001f, std::min(idx == 3 ? 8.f : 4.f, v * factor));
    }
    storeF(v);
    gParams.envDirty.store(true, std::memory_order_release);
}

static void adjustVoices(int dir) {
    int v = std::max(1, std::min(8, gParams.voices.load(std::memory_order_relaxed) + dir));
    gParams.voices.store(v, std::memory_order_relaxed);
    gParams.voiceDirty.store(true, std::memory_order_release);
}

static void adjustDetune(int dir) {
    float d = std::max(0.f, std::min(50.f, gParams.detune.load(std::memory_order_relaxed) + dir * 1.f));
    gParams.detune.store(d, std::memory_order_relaxed);
    gParams.voiceDirty.store(true, std::memory_order_release);
}

static void adjustFilterCutoff(int dir) {
    // logarithmic steps: mult/div by 1.0595 per key (~1 semitone in frequency space)
    float fc = gParams.filterCutoff.load(std::memory_order_relaxed);
    fc *= (dir > 0) ? 1.0595f : (1.f / 1.0595f);
    fc = std::max(20.f, std::min(20000.f, fc));
    gParams.filterCutoff.store(fc, std::memory_order_relaxed);
    gParams.filterDirty.store(true, std::memory_order_release);
}

static void adjustFilterRes(int dir) {
    float r = std::max(0.f, std::min(1.f, gParams.filterRes.load(std::memory_order_relaxed) + dir * 0.02f));
    gParams.filterRes.store(r, std::memory_order_relaxed);
    gParams.filterDirty.store(true, std::memory_order_release);
}

static void adjustFilterEnvAmt(int dir) {
    float a = std::max(-1.f, std::min(1.f, gParams.filterEnvAmt.load(std::memory_order_relaxed) + dir * 0.05f));
    gParams.filterEnvAmt.store(a, std::memory_order_relaxed);
}

// kbt
static std::atomic<bool> gRunning{true};

static void kbdThread() {
    using Clock = std::chrono::steady_clock;
    using Ms = std::chrono::milliseconds;

    std::map<char, Clock::time_point> activeNotes;

    auto enqueueOn = [&](char ch) {
        auto it = kKeyToSemitone.find(ch);
        if (it == kKeyToSemitone.end()) return;
        int midi = semitoneToMidi(it->second);
        AudioEvent ev;
        ev.type = AudioEventType::NoteOn;
        ev.samplePosition = gAudioClock.getSamples();
        ev.id = static_cast<uint32_t>(midi);
        ev.value = kVelocity;
        gEventQueue.enqueue(ev);
    };

    auto enqueueOff = [&](char ch) {
        auto it = kKeyToSemitone.find(ch);
        if (it == kKeyToSemitone.end()) return;
        int midi = semitoneToMidi(it->second);
        AudioEvent ev;
        ev.type = AudioEventType::NoteOff;
        ev.samplePosition = gAudioClock.getSamples();
        ev.id = static_cast<uint32_t>(midi);
        ev.value = 0.f;
        gEventQueue.enqueue(ev);
    };

    while (gRunning.load(std::memory_order_relaxed)) {
        char buf[8];
        int n = static_cast<int>(read(STDIN_FILENO, buf, sizeof(buf)));

        for (int i = 0; i < n; ++i) {
            char ch = buf[i];
            Mode m = gMode.load(std::memory_order_relaxed);

            // global
            if (ch == 27) { gRunning.store(false, std::memory_order_relaxed); break; }
            if (ch == 'm' || ch == 'M') {
                if (m == Mode::Play) panicAllNotes(activeNotes);
                switch (m) {
                    case Mode::Play: gMode.store(Mode::Wave, std::memory_order_relaxed); break;
                    case Mode::Wave: gMode.store(Mode::Adsr, std::memory_order_relaxed); break;
                    case Mode::Adsr: gMode.store(Mode::Voices, std::memory_order_relaxed); break;
                    case Mode::Voices: gMode.store(Mode::Filter, std::memory_order_relaxed); break;
                    case Mode::Filter: gMode.store(Mode::Play, std::memory_order_relaxed); break;
                }
                printStatus();
                continue;
            }

            switch (m) {
            case Mode::Play: {
                if (ch == 127 || ch == 8) { panicAllNotes(activeNotes); printStatus(); break; }
                if (ch == 'z' || ch == 'Z') { gBaseOct = std::max(-2, gBaseOct-1); printStatus(); break; }
                if (ch == 'x' || ch == 'X') { gBaseOct = std::min( 3, gBaseOct+1); printStatus(); break; }
                char lc = (ch >= 'A' && ch <= 'Z') ? ch + 32 : ch;
                if (kKeyToSemitone.count(lc)) {
                    if (!activeNotes.count(lc)) enqueueOn(lc);
                    activeNotes[lc] = Clock::now();
                }
                break;
            }
            case Mode::Wave: {
                if (ch=='z'||ch=='Z') { adjustWave(-1); printStatus(); }
                if (ch=='c'||ch=='C') { adjustWave(+1); printStatus(); }
                break;
            }
            case Mode::Adsr: {
                if (ch=='z'||ch=='Z') { gAdsrSel=std::max(0,gAdsrSel-1); printStatus(); }
                if (ch=='c'||ch=='C') { gAdsrSel=std::min(3,gAdsrSel+1); printStatus(); }
                if (ch=='s'||ch=='S') { adjustAdsr(gAdsrSel,+1); printStatus(); }
                if (ch=='x'||ch=='X') { adjustAdsr(gAdsrSel,-1); printStatus(); }
                break;
            }
            case Mode::Voices: {
                if (ch=='z'||ch=='Z') { adjustVoices(-1); printStatus(); }
                if (ch=='c'||ch=='C') { adjustVoices(+1); printStatus(); }
                if (ch=='s'||ch=='S') { adjustDetune(+1); printStatus(); }
                if (ch=='x'||ch=='X') { adjustDetune(-1); printStatus(); }
                break;
            }
            case Mode::Filter: {
                if (ch=='z'||ch=='Z') { adjustFilterCutoff(-1); printStatus(); }
                if (ch=='c'||ch=='C') { adjustFilterCutoff(+1); printStatus(); }
                if (ch=='s'||ch=='S') { adjustFilterRes(+1); printStatus(); }
                if (ch=='x'||ch=='X') { adjustFilterRes(-1); printStatus(); }
                if (ch=='a'||ch=='A') { adjustFilterEnvAmt(-1); printStatus(); }
                if (ch=='d'||ch=='D') { adjustFilterEnvAmt(+1); printStatus(); }
                break;
            }
            }
        }

        // noteoff sweep
        if (gMode.load(std::memory_order_relaxed) == Mode::Play) {
            auto now = Clock::now();
            for (auto it = activeNotes.begin(); it != activeNotes.end(); ) {
                if (std::chrono::duration_cast<Ms>(now - it->second).count() >= kNoteOffMs) {
                    enqueueOff(it->first);
                    it = activeNotes.erase(it);
                } else ++it;
            }
        }
        std::this_thread::sleep_for(std::chrono::microseconds(kPollUs));
    }
    panicAllNotes(activeNotes);
}

// signal handler
static void onSignal(int) { gRunning.store(false, std::memory_order_relaxed); }

// main
int main() {
    std::signal(SIGINT, onSignal);
    std::signal(SIGTERM, onSignal);

    if (Pa_Initialize() != paNoError) {
        std::fprintf(stderr, "[error] PortAudio init failed\n");
        return 1;
    }

    PaStreamParameters outParams{};
    outParams.device = Pa_GetDefaultOutputDevice();
    outParams.channelCount = 2;
    outParams.sampleFormat = paFloat32;
    outParams.suggestedLatency = Pa_GetDeviceInfo(outParams.device)->defaultLowOutputLatency;
    gAudioClock.setSampleRate(kSampleRate);

    PaStream* stream = nullptr;
    PaError err = Pa_OpenStream(&stream, nullptr, &outParams, kSampleRate, kBufferFrames, paNoFlag, paCallback, nullptr);
    if (err != paNoError) {
        std::fprintf(stderr, "[error] Pa_OpenStream: %s\n", Pa_GetErrorText(err));
        Pa_Terminate();
        return 1;
    }
    Pa_StartStream(stream);

    const auto* devInfo = Pa_GetDeviceInfo(outParams.device);
    std::printf("[audio] \"%s\"  %.0f Hz  %d frames\n", devInfo->name, kSampleRate, kBufferFrames);

    // initial synth config
    gExpander.setEnvelope(0.005f, 0.10f, 0.70f, 0.20f);
    gExpander.setWaveform(Waveform::Sine );
    gExpander.setVoicesPerNote(1);
    gExpander.setDetuneWidth(1.0f);
    gExpander.setDriftAmount(1.0f);

    // initial filter config
    gFilterL.configure(8000.0f, 0.0f, 1.0f, 0.5f);
    gFilterR.configure(8000.0f, 0.0f, 1.0f, 0.5f);
    enableRawMode();
    printHelp();
    printStatus();

    std::thread kbd(kbdThread);

    // main thread: display refresh at 80 ms
    while (gRunning.load(std::memory_order_relaxed)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
        printStatus();
    }
    kbd.join();

    disableRawMode();
    std::printf("\n[synth] - goodbye!\n");

    Pa_StopStream(stream);
    Pa_CloseStream(stream);
    Pa_Terminate();
    return 0;
}