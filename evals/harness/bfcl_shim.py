"""Import BFCL's AST checker + tool conversion without its provider SDK dependencies."""
import sys, importlib.abc, importlib.machinery, types
from unittest.mock import MagicMock
STUB = {"cohere","mistralai","anthropic","openai","google","writer","writerai","boto3","botocore","qwen_agent",
        "sentence_transformers","faiss","rank_bm25","serpapi","datamodel_code_generator","html2text","bs4","torch","transformers"}
class _F(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in STUB: return importlib.machinery.ModuleSpec(name, self, is_package=True)
    def create_module(self, spec):
        m = MagicMock(); m.__path__ = []; m.__name__ = spec.name; m.__spec__ = spec; return m
    def exec_module(self, m): pass
sys.meta_path.insert(0, _F())
from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker  # noqa
from bfcl_eval.model_handler.utils import convert_to_tool  # noqa
from bfcl_eval.constants.enums import ModelStyle, Language  # noqa
from bfcl_eval.constants.type_mappings import GORILLA_TO_OPENAPI  # noqa
