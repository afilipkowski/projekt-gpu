#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>
#include <portaudio.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <iostream>
#include <thread>
#include <vector>

#define SAMPLE_RATE 16000
#define FRAMES_PER_BUFFER 512
#define WINDOW_SIZE 16000


using namespace ::executorch::extension;


class RingBuffer {
public:
    explicit RingBuffer(size_t cap) : buffer(cap), capacity(cap) {}

    void push(const float* data, size_t n) {
        size_t idx = write_idx.load(std::memory_order_relaxed);
        for (size_t i = 0; i < n; ++i)
            buffer[(idx + i) % capacity] = data[i];
        write_idx.store(idx + n, std::memory_order_release);
    }

    bool get_last(float* out, size_t n) const {
        size_t idx = write_idx.load(std::memory_order_acquire);
        if (idx < n) return false;
        size_t start = (idx - n) % capacity;
        for (size_t i = 0; i < n; ++i)
            out[i] = buffer[(start + i) % capacity];
        return true;
    }

private:
    std::vector<float> buffer;
    size_t capacity;
    std::atomic<size_t> write_idx{0};
};

static RingBuffer* ring = nullptr;

static int audio_callback(
    const void* input,
    void*,
    unsigned long frameCount,
    const PaStreamCallbackTimeInfo*,
    PaStreamCallbackFlags,
    void*
) {
    const float* in = static_cast<const float*>(input);
    if (in && ring) {
        ring->push(in, frameCount);
    }
    return paContinue;
}

static const std::vector<std::string> LABELS = {
    "yes",       
    "no",        
    "up",        
    "down",     
    "left",      
    "right",     
    "on",        
    "off",       
    "stop",      
    "go",        
    "zero",      
    "one",      
    "two",       
    "three",     
    "four",      
    "five",      
    "six",       
    "seven",     
    "eight",    
    "nine",     
    "bed",       
    "bird",      
    "cat",       
    "dog",       
    "happy",     
    "house",    
    "marvin",    
    "sheila",    
    "tree",      
    "wow",       
    "backward",  
    "forward",   
    "follow",    
    "learn",     
    "visual"     
};

int main(int argc, char* argv[]) {

    Module module("/home/afilipkowski/gpu/model.pte");

    RingBuffer ring_buffer(WINDOW_SIZE * 2);
    ring = &ring_buffer;

    Pa_Initialize();

    PaStream* stream;
    Pa_OpenDefaultStream(
        &stream,
        1, 0,
        paFloat32,
        SAMPLE_RATE,
        FRAMES_PER_BUFFER,
        audio_callback,
        nullptr
    );

    Pa_StartStream(stream);

    std::vector<float> window(WINDOW_SIZE);

    while (true) {
        if (ring->get_last(window.data(), WINDOW_SIZE)) {

            auto input = from_blob(window.data(), {1, 1, WINDOW_SIZE});
            auto result = module.forward(input);

            if (!result.ok()) continue;

            const float* logits = result->at(0)
                .toTensor()
                .const_data_ptr<float>();

            int best = 0;
            float best_val = logits[0];
            for (int i = 1; i < 36; i++) {
                if (logits[i] > best_val) {
                    best_val = logits[i];
                    best = i;
                }
            }

            auto confidence = std::exp(best_val);

            if (confidence >= 0.9)
            {
                std::cout << "Pred: " << LABELS[best]
                      << "  confidence: " << std::exp(best_val)
                      << std::endl;
            }
            
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(250));
    }

    Pa_StopStream(stream);
    Pa_Terminate();

}
