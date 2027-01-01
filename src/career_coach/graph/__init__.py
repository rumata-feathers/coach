"""The shared graph of jobs, kinds of work and tags (docs/job_graph.md)."""

from career_coach.graph.models import Offered, Related
from career_coach.graph.service import JobGraph

__all__ = ["JobGraph", "Offered", "Related"]
