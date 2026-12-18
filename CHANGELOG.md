# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-09

### Added
- `ais`, `gis` and `glaciers` commands running Salma Barkaoui's three-layer CVAE emulators on
  fair2-climate's surface and deep-ocean temperatures, with her code vendored byte for byte.
- Portable model files (safetensors + JSON) converted from her checkpoints; the module never loads a pickle.
- Snapshot tests against her 78 reference projections and FACTS2 compliance tests.
