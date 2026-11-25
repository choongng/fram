"""The old home of image processing, which moved to `tau_exec.image_processing`.

An image is read, checked and resized where the file is, so the code lives with
the workspace. This module re-exports it so that code written against
`tau_coding.image_processing` (an extension, say) keeps working. New code
imports from `tau_exec.image_processing`.
"""

from tau_exec.image_processing import (
    DEFAULT_MAX_IMAGE_BYTES,
    DEFAULT_MAX_IMAGE_DIMENSION,
    DEFAULT_MAX_SOURCE_IMAGE_BYTES,
    DEFAULT_MAX_SOURCE_PIXELS,
    MAX_RESIZE_ATTEMPTS,
    PNG_SIGNATURE,
    ImageProcessingFailure,
    PngKind,
    ProcessedImage,
    detect_image_family_mime_type,
    detect_supported_image_mime_type,
    process_image,
    unsupported_image_reason,
)

__all__ = [
    "DEFAULT_MAX_IMAGE_BYTES",
    "DEFAULT_MAX_IMAGE_DIMENSION",
    "DEFAULT_MAX_SOURCE_IMAGE_BYTES",
    "DEFAULT_MAX_SOURCE_PIXELS",
    "ImageProcessingFailure",
    "MAX_RESIZE_ATTEMPTS",
    "PNG_SIGNATURE",
    "PngKind",
    "ProcessedImage",
    "detect_image_family_mime_type",
    "detect_supported_image_mime_type",
    "process_image",
    "unsupported_image_reason",
]
