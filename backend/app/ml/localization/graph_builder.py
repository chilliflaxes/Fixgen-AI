"""Layer 3a — build the code dependency graph.

Nodes are functions/methods, edges are calls and imports. Python is parsed with
the stdlib `ast` (exact); Java with a deliberately small regex pass (approximate
— documented as a limitation rather than hidden).

Graph construction is OFFLINE and CACHED. It runs once per repository via
scripts/build_graph.py, is persisted to dependency_nodes / dependency_edges, and
is only rebuilt when the source changes. Never rebuild it per request.
"""
from __future__ import annotations

import ast
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx

log = logging.getLogger(__name__)

SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", "build", "dist", ".pytest_cache", "tests", "test"}
# Test files are not product code: a fault never "lives" in the test that
# exposes it, so ranking them as suspects would be noise in every result.
SKIP_FILE_PREFIXES = ("test_", "conftest")
SKIP_FILE_SUFFIXES = ("_test.py", "Test.java", "Tests.java")
JAVA_METHOD_RE = re.compile(
    r"(?:public|private|protected|static|\s)+[\w<>\[\]]+\s+(\w+)\s*\([^)]*\)\s*\{"
)
JAVA_CALL_RE = re.compile(r"\b(\w+)\s*\(")


@dataclass
class GraphNode:
    key: str
    file_path: str
    name: str
    lineno: int = 0
    node_type: str = "function"


@dataclass
class CodeGraph:
    graph: nx.DiGraph = field(default_factory=nx.DiGraph)
    nodes: dict[str, GraphNode] = field(default_factory=dict)

    def add_node(self, node: GraphNode) -> None:
        self.nodes[node.key] = node
        self.graph.add_node(
            node.key, file_path=node.file_path, name=node.name,
            lineno=node.lineno, node_type=node.node_type,
        )

    def add_edge(self, src: str, dst: str, edge_type: str = "calls") -> None:
        if src in self.nodes and dst in self.nodes and src != dst:
            self.graph.add_edge(src, dst, edge_type=edge_type)

    @property
    def stats(self) -> dict:
        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "files": len({n.file_path for n in self.nodes.values()}),
        }


def _is_skipped(path) -> bool:
    if any(part in SKIP_DIRS for part in path.parts):
        return True
    name = path.name
    return name.startswith(SKIP_FILE_PREFIXES) or name.endswith(SKIP_FILE_SUFFIXES)


class PythonAnalyzer(ast.NodeVisitor):
    """One pass per file: record every def, and every call inside each def."""

    def __init__(self, module: str, rel_path: str):
        self.module = module
        self.rel_path = rel_path
        self.scope: list[str] = []
        self.definitions: list[GraphNode] = []
        self.calls: list[tuple[str, str]] = []  # (caller_key, callee_name)

    def _key(self, name: str) -> str:
        qualified = ".".join([*self.scope, name]) if self.scope else name
        return f"{self.module}:{qualified}"

    def visit_ClassDef(self, node: ast.ClassDef):
        self.definitions.append(
            GraphNode(self._key(node.name), self.rel_path, node.name, node.lineno, "class")
        )
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    def _visit_function(self, node):
        key = self._key(node.name)
        self.definitions.append(
            GraphNode(key, self.rel_path, node.name, node.lineno, "function")
        )
        self.scope.append(node.name)
        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                callee = _callee_name(child.func)
                if callee:
                    self.calls.append((key, callee))
        self.scope.pop()
        # do not generic_visit: ast.walk above already covered nested bodies

    visit_FunctionDef = _visit_function
    visit_AsyncFunctionDef = _visit_function


def _callee_name(func_node) -> str | None:
    if isinstance(func_node, ast.Name):
        return func_node.id
    if isinstance(func_node, ast.Attribute):
        return func_node.attr
    return None


def build_python_graph(root: Path) -> CodeGraph:
    cg = CodeGraph()
    analyzers: list[PythonAnalyzer] = []

    for path in sorted(root.rglob("*.py")):
        if _is_skipped(path):
            continue
        rel = path.relative_to(root).as_posix()
        module = rel[:-3].replace("/", ".").removesuffix(".__init__")
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
        except SyntaxError as exc:
            log.warning("skipping %s: %s", rel, exc)
            continue
        analyzer = PythonAnalyzer(module, rel)
        analyzer.visit(tree)
        analyzers.append(analyzer)
        for node in analyzer.definitions:
            cg.add_node(node)

    # Resolve calls by short name. Ambiguity (two functions with the same name)
    # is resolved by linking to all candidates — a documented approximation that
    # costs precision but never loses a real edge.
    by_name: dict[str, list[str]] = {}
    for key, node in cg.nodes.items():
        by_name.setdefault(node.name, []).append(key)

    for analyzer in analyzers:
        for caller, callee_name in analyzer.calls:
            for candidate in by_name.get(callee_name, []):
                cg.add_edge(caller, candidate, "calls")
    return cg


def build_java_graph(root: Path) -> CodeGraph:
    """Regex-level Java parsing. Good enough to demonstrate the layer; swap in
    tree-sitter or javalang for production accuracy."""
    cg = CodeGraph()
    file_methods: dict[str, list[tuple[str, int, str]]] = {}

    for path in sorted(root.rglob("*.java")):
        if _is_skipped(path):
            continue
        rel = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8", errors="ignore")
        cls = path.stem
        methods = []
        for m in JAVA_METHOD_RE.finditer(text):
            name = m.group(1)
            if name in {"if", "for", "while", "switch", "catch", "synchronized"}:
                continue
            lineno = text[: m.start()].count("\n") + 1
            key = f"{cls}#{name}"
            cg.add_node(GraphNode(key, rel, name, lineno, "method"))
            methods.append((key, m.end(), name))
        file_methods[rel] = methods

        for i, (key, start, _) in enumerate(methods):
            end = methods[i + 1][1] if i + 1 < len(methods) else len(text)
            for callee in set(JAVA_CALL_RE.findall(text[start:end])):
                for cand in [k for k in cg.nodes if k.endswith(f"#{callee}")]:
                    cg.add_edge(key, cand, "calls")
    return cg


def build_graph(root: Path, language: str = "python") -> CodeGraph:
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"repository path does not exist: {root}")
    cg = build_java_graph(root) if language.lower() == "java" else build_python_graph(root)
    log.info("dependency graph for %s: %s", root, cg.stats)
    return cg
