"""领域核心：Spec、工程骨架、校验。不依赖框架与 UI。"""

from ftflow.core.spec import Project, SpecError, load_project, validate_mapping

__all__ = ["Project", "SpecError", "load_project", "validate_mapping"]
