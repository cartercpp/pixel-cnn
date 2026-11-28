# PixelCNN

A PixelCNN built from scratch in modern C++ (C++26) — no external ML libraries. The network learns to generate 8×8 RGB pixel art autoregressively: it predicts one color component at a time, in raster order (R, then G, then B, left to right, top to bottom), each component conditioned on everything generated before it. An animated terminal demo trains it live on two tiny images and shows fresh samples as they improve.

## How it works

- **Masked convolutions** — the core trick. Every filter is multiplied by a mask that zeroes out any weight that would look at the current component or anything after it in raster order, so a prediction can only depend on already-generated components. The first layer uses a type A mask (at the center pixel, a component cannot see itself); later layers use type B (a component can see the *earlier* components of its own pixel, e.g. blue may depend on red and green, never the reverse). Channel groups enforce the R > G > B ordering.
- **convolutional_layer** — a multi-channel convolution (stride 1, padding = filterSize / 2, so the image never shrinks) extended with the mask. The backward pass computes filter, bias, and input gradients — masked weights receive no gradient and stay zero — and weights are initialized with a He-style normal distribution whose fan-in counts only unmasked weights.
- **pixel_cnn** — stacks the layers and treats generation as classification. The final layer outputs 12 channels per pixel: 3 components × 4 intensity levels. Training is cross-entropy over every component (the logit gradient is softmax − target, averaged over all 192 components of the image); `fit` trains on a single image per step.
- **Sampling** — `predict` starts from a blank image and fills it in one component at a time, running a full forward pass for each of the 192 components, taking that component's 4 logits, applying softmax, and sampling from the distribution. Simple and slow, but exactly correct.
- The demo network: channels `3 → 18 → 18 → 18 → 12` with filter sizes `7, 5, 3, 1` (about 13,900 parameters, roughly half of them masked out). ReLU on every layer except the last. The 13×13 receptive field spans the whole 8×8 image, so every component can in principle depend on all the ones before it.
- Training data is two hand-made 8×8 sprites — a red heart and a blue alien — on a dark blue background, each pixel component one of 4 levels. Training is online SGD (learning rate 0.04), one randomly chosen image per step.

## Build and run

Requires CMake and a C++26 compiler.

```bash
cmake -B build
cmake --build build
./build/PixelCNN
```

The demo needs a terminal at least 32 columns by 31 rows. It shows the two training images at the top and the latest generated sample below in true-color blocks, with a training progress bar. Optional arguments: `./build/PixelCNN [training_steps] [sample_every]` (defaults 30000 and 3000). When training finishes it shows three consecutive samples — genuine draws, not the best of a batch.

Headless check: `./build/PixelCNN --verify [training_steps]` trains without the demo, then generates 8 samples and reports how many of each sample's 192 RGB components differ from the closest training image, and how many samples match a training image exactly.

## Files

- `main.cpp` — the two training sprites, the training loop, the `--verify` check, and the animated terminal demo
- `pixel_cnn.hpp/.cpp` — the model: forward/backward wiring, the cross-entropy logit gradient, and autoregressive sampling
- `convolutional_layer.hpp/.cpp` — the masked convolutional layer with full backpropagation
- `feature_map.hpp` — the channels × rows × columns tensor passed between layers
