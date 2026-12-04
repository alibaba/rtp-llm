from typing import Any, Optional


class ProposeModel:
    def __init__(
        self, sp_type: str, gen_num_per_circle: int, model: Optional[Any] = None
    ):
        self.model = model
        self.sp_type = sp_type
        self.gen_num_per_circle = gen_num_per_circle

    @property
    def py_model(self) -> Optional[Any]:
        try:
            return self.model.py_model
        except AttributeError:
            return None

    def get_speculative_capabilities(self) -> Optional[Any]:
        try:
            model_fn = self.model.get_speculative_capabilities
        except AttributeError:
            model_fn = None
        if callable(model_fn):
            return model_fn()
        py_model = self.py_model
        try:
            py_fn = py_model.get_speculative_capabilities
        except AttributeError:
            py_fn = None
        if callable(py_fn):
            return py_fn()
        return None

    def get_draft_input_policy(self) -> Optional[Any]:
        try:
            model_fn = self.model.get_draft_input_policy
        except AttributeError:
            model_fn = None
        if callable(model_fn):
            return model_fn()
        py_model = self.py_model
        try:
            py_fn = py_model.get_draft_input_policy
        except AttributeError:
            py_fn = None
        if callable(py_fn):
            return py_fn()
        return None
