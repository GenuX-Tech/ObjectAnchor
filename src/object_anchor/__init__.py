"""ObjectAnchor inference: the ObjectAnchor transformer with its InstRoPE branch, the ObjectAnchor VAE, and one
pipeline."""

from .pipeline import ObjectAnchorPipeline, ObjectAnchorTextEncoder, load_references

__all__ = ["ObjectAnchorPipeline", "ObjectAnchorTextEncoder", "load_references"]
