"""Sphinx configuration for the pteval documentation."""

import os
import runpy
import sys
from pathlib import Path

docs_dir = Path(__file__).resolve().parent
repo_root = docs_dir.parent
sys.path.insert(0, str(repo_root / "src"))

release = runpy.run_path(str(repo_root / "src" / "pteval" / "_version.py"))["__version__"]

project = "pteval"
copyright = "2024-2026, Mahdi Amjadi Kolour"
author = "Mahdi Amjadi Kolour"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
]

autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": True,
}
autodoc_typehints = "signature"
autodoc_member_order = "bysource"

# Read the Docs does not install PyTorch. Mock runtime dependencies only there,
# so local and CI builds use the real installed packages and real signatures.
if os.environ.get("READTHEDOCS", "").lower() == "true":
    autodoc_mock_imports = ["torch", "calflops", "thop"]

napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_use_param = True
napoleon_use_rtype = True
napoleon_preprocess_types = True
napoleon_use_admonition_for_examples = True
napoleon_use_admonition_for_notes = True
napoleon_use_admonition_for_references = True

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

html_theme = "sphinx_rtd_theme"
html_title = "pteval documentation"
html_logo = "_static/logo.svg"
html_static_path = ["_static"]
html_css_files = ["css/pytorch.css"]
html_baseurl = "https://pteval.readthedocs.io/en/latest/"
html_show_sourcelink = False
html_show_sphinx = False
html_theme_options = {
    "logo_only": True,
    "prev_next_buttons_location": "bottom",
    "style_external_links": True,
    "navigation_depth": 3,
    "collapse_navigation": False,
    "sticky_navigation": True,
    "includehidden": True,
    "titles_only": False,
}

html_context = {
    "display_github": True,
    "github_user": "Enigma320",
    "github_repo": "pteval",
    "github_version": "main",
    "conf_py_path": "/docs/",
}

copybutton_prompt_text = r">>> |\$ |\.\.\. "
copybutton_prompt_is_regexp = True
copybutton_line_continuation = "\\"

highlight_language = "python"
pygments_style = "sphinx"
