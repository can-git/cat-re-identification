"""Project exception hierarchy. Every deliberate failure is an ``AppError``."""

from __future__ import annotations


class AppError(Exception):
    """Base class for errors this package raises on purpose."""


class ConfigError(AppError):
    """A pipeline setting is outside its valid range."""


class VideoOpenError(AppError):
    """A video file is missing or cannot be decoded."""


class VideoWriteError(AppError):
    """No available codec could open the output video for writing."""


class ModelLoadError(AppError):
    """The detector or the embedding model could not be loaded."""


class DownloadError(AppError):
    """The source video could not be downloaded."""


class GroundTruthError(AppError):
    """A ground truth file or a test video segment spec is malformed."""


class StreamError(AppError):
    """The live stream could not be opened, or it stopped delivering frames."""
