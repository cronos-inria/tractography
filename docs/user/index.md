# User Guide

This section covers practical workflows for running tractography with the Python API and command-line interface.

Start with [Installation](installation.md), then try the [Getting Started quickstart](getting-started.md).

## Python concepts

- [Domains](domains.md) — define the tracking region from an image or a tetrahedral mesh.
- [Local models](local-models.md) — construct the built-in coefficient models used during tracking.
- [Fields](fields.md) — evaluate model parameters from a 4D image.
- [Tractograms](tractograms.md) — generate and save tractograms with `tg.tractogram`.

## Choosing an algorithm

See [Concepts, Theory & Conventions](../concepts/index.md) for the mathematical descriptions of the supported models and orientation-update algorithms.

## Command-line interface

A complete command reference is not yet available. The installed command is named `tractography`; run `tractography --help` and `tractography <command> --help` to inspect the options supported by your installed version.
