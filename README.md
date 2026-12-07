# NeuralPulse 3D

An interactive, zero-dependency 3D neural network visualizer built with Three.js (via CDN import map) and pure ES modules.

## Live Demo
- **GitHub Pages:** https://freefades2black.github.io/neural-net-3d/

## Features
- **Feedforward Neural Engine** (`src/network_math.js`): Configurable input, hidden, and output layers; `ReLU`, `Sigmoid`, and `Tanh` activations; live weight matrices; single-step and continuous inference pulses; optional live backpropagation training.
- **3D WebGL Viewport** (`src/scene.js`): Glowing spherical neuron nodes arranged in 3D layer formations, batched Bezier curved synapses colored by positive (cyan) / negative (magenta) weight, cascading instanced signal pulses, `UnrealBloomPass` post-processing, and `OrbitControls`.
- **Translucent Dark HUD** (`index.html`, `src/style.css`, `src/main.js`): Live telemetry bar, topology presets & sliders, activation switcher, hover/click node inspector for incoming/outgoing weights and biases, and keyboard shortcuts (`Space` step pulse, `R` reset camera, `H` toggle HUD).

## Local Development & Tests
```bash
# Run unit tests (Node 20+)
node --test tests/network.test.mjs

# Serve locally
node serve.mjs
# Open http://localhost:4173
```

## Omarchy / Hyprland Dedicated Workspace
Add to `~/.config/hypr/autostart.conf`:
```conf
exec-once = [workspace 9 silent] chromium --app=https://freefades2black.github.io/neural-net-3d/
```
Then run `hyprctl reload`.
