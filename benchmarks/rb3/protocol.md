# Timing boundaries
The official CPU summaries cover 20 warm-up and 100 measured frames per dataset and mode. Decoding and disk reads precede timing. Mask generation, detector-specific resizing and padding, synchronous detection, and coordinate mapping are timed together for end-to-end results. The detector column isolates model execution or connected-component extraction. Mean FPS equals 1000 divided by mean milliseconds. P95 uses linear interpolation. Do not add overlapping measurements. The separate Workbench GPU measurements cover model execution only.

Direct rounding of the original Cijevi LCC detector mean and pipeline P95 gives 0.97 and 5.42 ms. The corresponding manuscript cells show 0.98 and 5.43 ms after intermediate rounding.
