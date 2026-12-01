"""FreeCHROMA: generative chroma keying from unaligned background references.

Typical use::

    from freechroma import FreeChromaPipeline, build_conditioning, load_job

    pipeline = FreeChromaPipeline.from_pretrained("path/to/Wan2.2-Fun-A14B-Control", "path/to/FreeCHROMA")
    cond = build_conditioning(load_job("examples/skatepark"))
    video = pipeline(cond)                      # (1, 3, F, H, W) float32 in [0, 1]

``freechroma.job`` and ``freechroma.conditioning`` need no GPU and do not import
the model; the pipeline is imported on first use.
"""

from .conditioning import Conditioning, build_conditioning, overview
from .job import Job, JobError, find_jobs, load_job, make_job

__all__ = [
    "Conditioning",
    "FreeChromaPipeline",
    "Job",
    "JobError",
    "ModelFilesError",
    "build_conditioning",
    "find_jobs",
    "load_job",
    "make_job",
    "overview",
]


def __getattr__(name: str):
    # The pipeline pulls in the model code, so it is loaded only when asked for.
    if name in ("FreeChromaPipeline", "ModelFilesError"):
        from . import pipeline

        return getattr(pipeline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
