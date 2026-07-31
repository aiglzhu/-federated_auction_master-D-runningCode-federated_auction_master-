# Safe CUDA Experiment Design

## Goal

Restore a physically reasonable EV speed and move supported neural-network
work to the available CUDA device without weakening the synchronous platform
barrier or duplicating the road network and environment in memory.

## Design

- Set the default configured EV speed to `0.02 km/s` (approximately 72 km/h).
- Set the training device to `cuda` so origin DDQN, candidate DDQN, and
  federated client tensors use the GPU.
- Retain the existing batched action selection and replay updates; CUDA
  parallelizes those tensor operations internally.
- Keep route planning, shortest-path caching, platform ordering, auction
  settlement, and the shared environment step serial. These components share
  mutable state and define deterministic synchronization boundaries.
- Do not copy the Chengdu graph, environment, replay buffers, or platform
  state to GPU. Only models and transient batches consume GPU memory.
- Treat unavailable CUDA as an explicit runtime failure rather than silently
  changing the configured experiment device.

## Verification

Validate the resolved configuration, confirm every assembled learning
component owns CUDA parameters, run the focused configuration and learning
tests, and execute a bounded CUDA FLTA smoke training while recording peak GPU
memory.
